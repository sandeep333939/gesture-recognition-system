"""Pure-Python temporal control engine: hysteresis FSM and One Euro Filter.

Has zero OpenCV and zero OS dependencies so control behavior can be verified
deterministically in unit tests before wiring hardware drivers.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
import math
from typing import Any

from src.contracts import (
    ActionEvent,
    ControlState,
    FeatureBundle,
    GesturePrediction,
)


def _smoothing_factor(dt: float, cutoff_hz: float) -> float:
    """Compute first-order low-pass alpha from sampling period dt and cutoff Hz."""
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


def _exponential_smoothing(alpha: float, current: float, previous: float) -> float:
    """Apply single exponential low-pass smoothing."""
    return alpha * current + (1.0 - alpha) * previous


class OneEuroFilter:
    """Speed-adaptive low-pass filter following Casiez, Roussel, and Vogel (CHI 2012).

    At low speeds, a low cutoff frequency (`min_cutoff`) suppresses jitter.
    As signal speed increases, the cutoff rises linearly with `beta * |dx_hat|`
    to reduce lag.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be > 0.0, got {min_cutoff}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0.0, got {beta}")
        if d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be > 0.0, got {d_cutoff}")

        self._min_cutoff: float = float(min_cutoff)
        self._beta: float = float(beta)
        self._d_cutoff: float = float(d_cutoff)

        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def filter(self, value: float, timestamp_s: float) -> float:
        """Filter one noisy scalar sample at monotonic `timestamp_s` (seconds)."""
        x = float(value)
        t = float(timestamp_s)

        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            # Guard against duplicate or non-monotonic timestamps without dividing by zero
            return self._x_prev

        # 1. Estimate and low-pass filter the signal derivative (speed)
        dx = (x - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self._d_cutoff)
        dx_hat = _exponential_smoothing(alpha_d, dx, self._dx_prev)

        # 2. Adapt cutoff frequency based on filtered speed
        fc = self._min_cutoff + self._beta * abs(dx_hat)
        alpha = _smoothing_factor(dt, fc)
        x_hat = _exponential_smoothing(alpha, x, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat

    def reset(self) -> None:
        """Clear filter history so the next sample initializes cleanly."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class GestureControlEngine:
    """Temporal gesture stabilizer supporting discrete actions and continuous sliders.

    Combines:
      - Sliding-window consensus with asymmetric enter/exit hysteresis.
      - Edge-triggered and cooldown-repeatable discrete action dispatch.
      - One Euro filtered continuous control with deadband suppression.
      - Manual safety pause mode that keeps HUD state live while suppressing actions.
    """

    def __init__(
        self,
        control_config: Mapping[str, Any],
        actions_config: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self._min_confidence: float = float(control_config.get("min_confidence", 0.72))
        self._window_size: int = int(control_config.get("window_size", 8))
        self._enter_consensus: int = int(control_config.get("enter_consensus", 6))
        self._exit_consensus: int = int(control_config.get("exit_consensus", 4))
        self._cooldown_sec: float = float(control_config.get("cooldown_sec", 1.2))
        self._pinch_min_ratio: float = float(control_config.get("pinch_min_ratio", 0.20))
        self._pinch_max_ratio: float = float(control_config.get("pinch_max_ratio", 1.25))
        self._volume_deadband_pct: float = float(
            control_config.get("volume_deadband_pct", 1.5)
        )

        one_euro_min_cutoff = float(control_config.get("one_euro_min_cutoff", 1.0))
        one_euro_beta = float(control_config.get("one_euro_beta", 0.007))
        one_euro_d_cutoff = float(control_config.get("one_euro_d_cutoff", 1.0))

        self._validate_config()

        self._actions_config: dict[str, dict[str, Any]] = {
            str(gesture): dict(spec) for gesture, spec in actions_config.items()
        }

        self._window: deque[str] = deque(maxlen=self._window_size)
        self._stable_label: str = "none"
        self._paused: bool = False

        # Discrete action lock & repeat cooldown state
        self._last_triggered_gesture: str | None = None
        self._last_trigger_time_s: float = -math.inf

        # Continuous mode filter & deadband tracking
        self._pinch_filter = OneEuroFilter(
            min_cutoff=one_euro_min_cutoff,
            beta=one_euro_beta,
            d_cutoff=one_euro_d_cutoff,
        )
        self._in_continuous_mode: bool = False
        self._last_continuous_value: float | None = None
        self._last_emitted_continuous_value: float | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> GestureControlEngine:
        """Construct a GestureControlEngine directly from parsed `actions.yaml`."""
        return cls(
            control_config=config.get("control", {}),
            actions_config=config.get("actions", {}),
        )

    def _validate_config(self) -> None:
        if not (0.0 <= self._min_confidence <= 1.0):
            raise ValueError(
                f"min_confidence must be in [0.0, 1.0], got {self._min_confidence}"
            )
        if self._window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self._window_size}")
        if not (1 <= self._exit_consensus <= self._enter_consensus <= self._window_size):
            raise ValueError(
                "Consensus thresholds must satisfy "
                "1 <= exit_consensus <= enter_consensus <= window_size; "
                f"got exit={self._exit_consensus}, enter={self._enter_consensus}, "
                f"window={self._window_size}"
            )
        if self._cooldown_sec < 0.0:
            raise ValueError(f"cooldown_sec must be >= 0.0, got {self._cooldown_sec}")
        if self._pinch_max_ratio <= self._pinch_min_ratio:
            raise ValueError(
                f"pinch_max_ratio ({self._pinch_max_ratio}) must be greater than "
                f"pinch_min_ratio ({self._pinch_min_ratio})"
            )
        if self._volume_deadband_pct < 0.0:
            raise ValueError(
                f"volume_deadband_pct must be >= 0.0, got {self._volume_deadband_pct}"
            )

    @property
    def paused(self) -> bool:
        """Return whether action dispatch is currently suspended."""
        return self._paused

    def set_paused(self, paused: bool) -> None:
        """Enable or disable safety pause mode (HUD continues updating)."""
        self._paused = bool(paused)

    def _map_pinch_to_percent(self, filtered_ratio: float) -> float:
        """Linearly map filtered pinch ratio into [0.0, 100.0]."""
        span = self._pinch_max_ratio - self._pinch_min_ratio
        normalized = (filtered_ratio - self._pinch_min_ratio) / span
        return max(0.0, min(100.0, normalized * 100.0))

    def _update_stable_label(self, candidate_label: str) -> str:
        """Update sliding window and resolve hysteresis state transition."""
        self._window.append(candidate_label)
        counts = Counter(self._window)

        previous_stable = self._stable_label
        if (
            previous_stable != "none"
            and counts.get(previous_stable, 0) >= self._exit_consensus
        ):
            return previous_stable

        top_label, top_count = max(
            counts.items(),
            key=lambda item: (item[1], item[0] != "none", item[0]),
        )
        if top_count >= self._enter_consensus:
            return top_label
        return "none"

    def _reset_continuous_state(self) -> None:
        """Reset One Euro Filter and cached analog state on continuous mode exit."""
        self._pinch_filter.reset()
        self._in_continuous_mode = False
        self._last_continuous_value = None
        self._last_emitted_continuous_value = None

    def update(
        self,
        pred: GesturePrediction | None,
        features: FeatureBundle | None,
        timestamp_s: float,
    ) -> tuple[ControlState, ActionEvent | None]:
        """Process one frame's prediction and features into ControlState and optional ActionEvent."""
        if pred is None:
            raw_label = "none"
            raw_confidence = 0.0
            candidate_label = "none"
        else:
            raw_label = str(pred.label)
            raw_confidence = float(pred.confidence)
            is_confident = bool(pred.is_confident) and (
                raw_confidence >= self._min_confidence
            )
            candidate_label = raw_label if is_confident else "none"

        self._stable_label = self._update_stable_label(candidate_label)
        action_cfg = self._actions_config.get(self._stable_label)
        is_continuous = (
            action_cfg is not None and action_cfg.get("mode") == "continuous"
        )

        event: ActionEvent | None = None

        if is_continuous:
            assert action_cfg is not None
            self._in_continuous_mode = True
            # Entering continuous mode releases any prior discrete lock
            self._last_triggered_gesture = None

            if features is not None:
                filtered_ratio = self._pinch_filter.filter(
                    features.pinch_ratio, timestamp_s
                )
                continuous_value = self._map_pinch_to_percent(filtered_ratio)
                self._last_continuous_value = continuous_value

                if not self._paused:
                    should_emit = (
                        self._last_emitted_continuous_value is None
                        or abs(continuous_value - self._last_emitted_continuous_value)
                        >= self._volume_deadband_pct
                    )
                    if should_emit:
                        self._last_emitted_continuous_value = continuous_value
                        event = ActionEvent(
                            action_type=str(action_cfg["action_type"]),
                            gesture=self._stable_label,
                            value=continuous_value,
                            timestamp_s=float(timestamp_s),
                        )

            state = ControlState(
                raw_label=raw_label,
                raw_confidence=raw_confidence,
                stable_label=self._stable_label,
                continuous_mode=True,
                continuous_value=self._last_continuous_value,
                paused=self._paused,
            )
            return state, event

        # Not in continuous mode: reset filter immediately upon exit
        if self._in_continuous_mode:
            self._reset_continuous_state()

        if self._stable_label in ("none", "neutral"):
            self._last_triggered_gesture = None
        elif action_cfg is not None and action_cfg.get("mode", "discrete") == "discrete":
            if not self._paused:
                repeatable = bool(action_cfg.get("repeatable", False))
                entering_new_gesture = self._stable_label != self._last_triggered_gesture
                cooldown_elapsed = (
                    timestamp_s - self._last_trigger_time_s
                ) >= self._cooldown_sec

                if entering_new_gesture or (repeatable and cooldown_elapsed):
                    self._last_triggered_gesture = self._stable_label
                    self._last_trigger_time_s = float(timestamp_s)
                    raw_delta = action_cfg.get("delta")
                    payload_value = (
                        float(raw_delta) if raw_delta is not None else None
                    )
                    event = ActionEvent(
                        action_type=str(action_cfg["action_type"]),
                        gesture=self._stable_label,
                        value=payload_value,
                        timestamp_s=float(timestamp_s),
                    )

        state = ControlState(
            raw_label=raw_label,
            raw_confidence=raw_confidence,
            stable_label=self._stable_label,
            continuous_mode=False,
            continuous_value=None,
            paused=self._paused,
        )
        return state, event