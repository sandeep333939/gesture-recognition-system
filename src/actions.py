"""Pluggable OS action executors conforming to ActionDriverProtocol.

Provides:
  - DryRunActionDriver: Safe logger for testing gesture pipelines without OS side effects.
  - WindowsActionDriver: Native Windows Core Audio (`pycaw`) and media-key (`pynput`) driver
    with automatic audio endpoint recovery on device disconnect or default-output changes.
"""

from __future__ import annotations

import logging
import sys
import time
from types import TracebackType
from typing import Any

from src.contracts import ActionEvent

logger = logging.getLogger(__name__)


def _clamp_percent(value: float) -> float:
    """Clamp a percentage value strictly into [0.0, 100.0]."""
    return max(0.0, min(100.0, float(value)))


def _format_dry_run_payload(event: ActionEvent) -> str:
    """Format ActionEvent into a concise, human-readable dry-run status string."""
    action = event.action_type
    if action == "set_volume_percent" and event.value is not None:
        return f"[DRY-RUN] {action} -> {_clamp_percent(event.value):.0f}%"
    if action == "volume_step_up":
        delta = abs(float(event.value)) if event.value is not None else 5.0
        return f"[DRY-RUN] {action} -> +{delta:.0f}%"
    if action == "volume_step_down":
        delta = abs(float(event.value)) if event.value is not None else 5.0
        return f"[DRY-RUN] {action} -> -{delta:.0f}%"
    if event.value is not None:
        return f"[DRY-RUN] {action} -> {event.value:g}"
    return f"[DRY-RUN] {action} ({event.gesture})"


class DryRunActionDriver:
    """Non-destructive ActionDriverProtocol implementation for safe validation.

    Logs every received ActionEvent with its timestamp and returns a readable
    confirmation string without touching Windows audio or keyboard APIs.
    """

    def __init__(self, log_level: int = logging.INFO) -> None:
        self._log_level: int = log_level
        self._closed: bool = False
        self._history: list[ActionEvent] = []

    @property
    def history(self) -> list[ActionEvent]:
        """Return a shallow copy of all logged ActionEvents."""
        return list(self._history)

    def execute(self, event: ActionEvent) -> str:
        """Record and log an ActionEvent without modifying OS state."""
        if self._closed:
            raise RuntimeError("Cannot call execute() after DryRunActionDriver is closed.")

        self._history.append(event)
        message = _format_dry_run_payload(event)
        logger.log(
            self._log_level,
            "[ts=%.3fs | gesture=%s] %s",
            event.timestamp_s,
            event.gesture,
            message,
        )
        return message

    def close(self) -> None:
        """Mark the driver closed idempotently."""
        self._closed = True

    def __enter__(self) -> DryRunActionDriver:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class WindowsActionDriver:
    """Windows Core Audio (`pycaw`) and media-key (`pynput`) action executor.

    Conforms structurally to `src.contracts.ActionDriverProtocol`.
    """

    def __init__(self, default_volume_step: float = 5.0) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "WindowsActionDriver requires Windows ('win32') for Core Audio (pycaw)."
            )
        if default_volume_step <= 0.0:
            raise ValueError(
                f"default_volume_step must be positive, got {default_volume_step}"
            )

        import comtypes
        from pycaw.pycaw import AudioUtilities
        from pynput.keyboard import Controller, Key

        self._comtypes = comtypes
        self._audio_utilities = AudioUtilities
        self._com_error_type: type[BaseException] = comtypes.COMError
        self._default_volume_step: float = float(default_volume_step)

        self._com_initialized: bool = False
        self._comtypes.CoInitialize()
        self._com_initialized = True

        self._keyboard = Controller()
        self._media_keys: dict[str, Any] = {
            "media_play_pause": Key.media_play_pause,
            "media_next": Key.media_next,
            "media_previous": Key.media_previous,
        }
        self._media_labels: dict[str, str] = {
            "media_play_pause": "Media: Play/Pause",
            "media_next": "Media: Next Track",
            "media_previous": "Media: Previous Track",
        }

        self._speaker_device: Any = None
        self._closed: bool = False
        self._refresh_audio_endpoint()

    def _refresh_audio_endpoint(self) -> Any:
        """Acquire the current default Windows playback device via pycaw."""
        self._speaker_device = None
        try:
            device = self._audio_utilities.GetSpeakers()
        except (self._com_error_type, OSError, RuntimeError) as exc:
            logger.warning("Failed to query default Windows audio endpoint: %s", exc)
            return None

        if device is None:
            logger.warning("No active Windows audio output device found.")
            return None

        self._speaker_device = device
        return device

    def _run_audio_operation(self, operation_name: str, fn: Any) -> str:
        """Execute a pycaw operation with one automatic endpoint reconnect on COM failure."""
        recoverable = (self._com_error_type, OSError, RuntimeError, AttributeError)

        for attempt in range(2):
            device = self._speaker_device
            if device is None:
                device = self._refresh_audio_endpoint()
            if device is None:
                return "Audio: Unavailable"

            try:
                return str(fn(device))
            except recoverable as exc:
                logger.warning(
                    "Audio endpoint error during '%s' (attempt %d/2): %s",
                    operation_name,
                    attempt + 1,
                    exc,
                )
                self._speaker_device = None

        return "Audio: Disconnected"

    def _set_volume_percent(self, target_pct: float) -> str:
        clamped = _clamp_percent(target_pct)

        def _op(device: Any) -> str:
            device.volume_percent = clamped
            actual = float(device.volume_percent)
            return f"Volume: {actual:.0f}%"

        return self._run_audio_operation("set_volume_percent", _op)

    def _step_volume(self, delta_pct: float) -> str:
        def _op(device: Any) -> str:
            current = float(device.volume_percent)
            target = _clamp_percent(current + delta_pct)
            device.volume_percent = target
            actual = float(device.volume_percent)
            return f"Volume: {actual:.0f}%"

        return self._run_audio_operation("step_volume", _op)

    def _toggle_mute(self) -> str:
        def _op(device: Any) -> str:
            new_state = not bool(device.muted)
            device.muted = new_state
            return f"Muted: {bool(device.muted)}"

        return self._run_audio_operation("volume_mute_toggle", _op)

    def execute(self, event: ActionEvent) -> str:
        """Dispatch an ActionEvent to Windows Core Audio or virtual media keys."""
        if self._closed:
            raise RuntimeError("Cannot call execute() after WindowsActionDriver is closed.")

        action = event.action_type

        if action == "set_volume_percent":
            if event.value is None:
                return "Ignored: missing volume value"
            return self._set_volume_percent(event.value)

        if action == "volume_step_up":
            delta = (
                abs(float(event.value))
                if event.value is not None
                else self._default_volume_step
            )
            return self._step_volume(+delta)

        if action == "volume_step_down":
            delta = (
                abs(float(event.value))
                if event.value is not None
                else self._default_volume_step
            )
            return self._step_volume(-delta)

        if action == "volume_mute_toggle":
            return self._toggle_mute()

        if action in self._media_keys:
            try:
                self._keyboard.tap(self._media_keys[action])
                return self._media_labels[action]
            except Exception as exc:
                logger.warning("Media key '%s' dispatch failed: %s", action, exc)
                return f"Media Error: {action}"

        logger.warning("Unsupported action_type received: '%s'", action)
        return f"Unknown Action: {action}"

    def close(self) -> None:
        """Release cached COM device references and uninitialize COM idempotently."""
        if self._closed:
            return
        self._speaker_device = None
        if self._com_initialized:
            try:
                self._comtypes.CoUninitialize()
            except Exception as exc:
                logger.debug("COM uninitialization warning: %s", exc)
            finally:
                self._com_initialized = False
        self._closed = True

    def __enter__(self) -> WindowsActionDriver:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


if __name__ == "__main__":
    import argparse

    from src.contracts import ActionDriverProtocol

    parser = argparse.ArgumentParser(
        description="Verify DryRunActionDriver (default) or WindowsActionDriver safely."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        dest="live",
        action="store_false",
        help="Run with DryRunActionDriver (default, no OS changes).",
    )
    mode_group.add_argument(
        "--live",
        dest="live",
        action="store_true",
        help="Run a reversible live check on Windows Core Audio / media keys.",
    )
    parser.set_defaults(live=False)
    parser.add_argument(
        "--include-media",
        action="store_true",
        help="In --live mode, also tap media_play_pause once.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    now = time.monotonic()
    if not args.live:
        sample_events = [
            ActionEvent("set_volume_percent", "pinch_volume", 48.0, now),
            ActionEvent("volume_step_up", "thumbs_up", 5.0, now + 0.2),
            ActionEvent("volume_step_down", "thumbs_down", -5.0, now + 0.4),
            ActionEvent("volume_mute_toggle", "fist", None, now + 0.6),
            ActionEvent("media_play_pause", "open_palm", None, now + 0.8),
            ActionEvent("media_next", "peace_sign", None, now + 1.0),
            ActionEvent("media_previous", "peace_sign", None, now + 1.2),
        ]
        driver: DryRunActionDriver | WindowsActionDriver = DryRunActionDriver()
    else:
        # Safe reversible live sequence: +2%, -2%, mute, unmute
        sample_events = [
            ActionEvent("volume_step_up", "thumbs_up", 2.0, now),
            ActionEvent("volume_step_down", "thumbs_down", -2.0, now + 0.5),
            ActionEvent("volume_mute_toggle", "fist", None, now + 1.0),
            ActionEvent("volume_mute_toggle", "fist", None, now + 1.5),
        ]
        if args.include_media:
            sample_events.append(
                ActionEvent("media_play_pause", "open_palm", None, now + 2.0)
            )
        driver = WindowsActionDriver()

    with driver as active_driver:
        assert isinstance(active_driver, ActionDriverProtocol)
        mode_name = "LIVE (WindowsActionDriver)" if args.live else "DRY-RUN (DryRunActionDriver)"
        print(f"Testing {mode_name} ...")
        for ev in sample_events:
            status = active_driver.execute(ev)
            print(f"  {ev.action_type:<20} -> {status}")
            if args.live:
                time.sleep(0.4)