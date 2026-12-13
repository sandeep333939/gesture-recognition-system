"""Stateless OpenCV Heads-Up Display (HUD) renderer for hand gesture control.

Draws hand landmarks, continuous pinch-to-volume indicators, semi-transparent
status bars, safety pause badges, and timed action notifications onto a copy
of each BGR frame without mutating upstream pipeline state.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from numpy.typing import NDArray

from src.contracts import ControlState, HandObservation

THUMB_TIP_INDEX: int = 4
INDEX_TIP_INDEX: int = 8
FINGERTIP_INDICES: frozenset[int] = frozenset((4, 8, 12, 16, 20))

# Standard 21-landmark MediaPipe hand skeletal topology
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                # Palm base
)

# BGR color palette
_COLOR_BAR_BG: tuple[int, int, int] = (20, 20, 24)
_COLOR_TOAST_BG: tuple[int, int, int] = (32, 48, 28)
_COLOR_TOAST_BORDER: tuple[int, int, int] = (80, 220, 100)
_COLOR_TEXT_PRIMARY: tuple[int, int, int] = (245, 245, 245)
_COLOR_TEXT_MUTED: tuple[int, int, int] = (205, 205, 210)
_COLOR_BONE: tuple[int, int, int] = (60, 220, 90)
_COLOR_JOINT: tuple[int, int, int] = (0, 165, 255)
_COLOR_FINGERTIP: tuple[int, int, int] = (255, 200, 40)
_COLOR_PINCH_LINE: tuple[int, int, int] = (255, 50, 220)
_COLOR_PINCH_MID: tuple[int, int, int] = (0, 230, 255)
_COLOR_GAUGE_FILL: tuple[int, int, int] = (60, 220, 110)
_COLOR_GAUGE_BORDER: tuple[int, int, int] = (220, 220, 220)
_COLOR_PAUSED_BG: tuple[int, int, int] = (0, 0, 210)
_COLOR_FPS_OK: tuple[int, int, int] = (80, 240, 120)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _blend_rect(
    canvas: NDArray[np.uint8],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a solid rectangle directly into a clipped ROI on `canvas`."""
    height, width = canvas.shape[:2]
    cx1 = max(0, min(x1, width))
    cy1 = max(0, min(y1, height))
    cx2 = max(0, min(x2, width))
    cy2 = max(0, min(y2, height))
    if cx2 <= cx1 or cy2 <= cy1:
        return

    roi = canvas[cy1:cy2, cx1:cx2]
    overlay = np.full_like(roi, color_bgr, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _landmarks_to_pixels(
    landmarks: NDArray[np.float32],
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Project normalized [0, 1] landmark coordinates to clamped pixel positions."""
    max_x = max(width - 1, 0)
    max_y = max(height - 1, 0)
    return [
        (
            min(max(int(round(float(lm[0]) * width)), 0), max_x),
            min(max(int(round(float(lm[1]) * height)), 0), max_y),
        )
        for lm in landmarks
    ]


class HudRenderer:
    """Renders hand landmarks, control telemetry, and timed action notifications.

    Pipeline-stateless: never mutates `bgr_frame`, `observations`, or `state`.
    """

    def __init__(
        self,
        action_display_sec: float = 1.5,
        bar_alpha: float = 0.65,
    ) -> None:
        if action_display_sec < 0.0:
            raise ValueError(
                f"action_display_sec must be >= 0.0, got {action_display_sec}"
            )
        if not (0.0 <= bar_alpha <= 1.0):
            raise ValueError(f"bar_alpha must be in [0.0, 1.0], got {bar_alpha}")

        self._action_display_sec: float = float(action_display_sec)
        self._bar_alpha: float = float(bar_alpha)

        # Ephemeral UI-only toast timer used when caller invokes the 5-arg signature
        self._last_seen_action_text: str | None = None
        self._active_banner_text: str | None = None
        self._banner_expires_at: float = 0.0

    def _resolve_action_banner(
        self,
        last_action_text: str | None,
        action_timestamp_s: float | None,
        now_s: float,
    ) -> str | None:
        """Determine whether an action notification banner should be visible."""
        cleaned = last_action_text.strip() if last_action_text else None

        # Pure stateless path when caller provides explicit action timestamp
        if action_timestamp_s is not None:
            if not cleaned:
                return None
            age_s = now_s - action_timestamp_s
            if 0.0 <= age_s <= self._action_display_sec:
                return cleaned
            return None

        # 5-argument path: supports both edge-passed text (None on idle frames)
        # and latched text (same string passed until the next action fires).
        if cleaned is not None and cleaned != self._last_seen_action_text:
            self._active_banner_text = cleaned
            self._banner_expires_at = now_s + self._action_display_sec

        self._last_seen_action_text = cleaned

        if self._active_banner_text is not None and now_s <= self._banner_expires_at:
            return self._active_banner_text

        self._active_banner_text = None
        return None

    def _draw_hands(
        self,
        canvas: NDArray[np.uint8],
        observations: list[HandObservation],
        top_clearance_y: int,
    ) -> list[list[tuple[int, int]]]:
        """Draw 21 landmarks, skeletal connections, and handedness labels."""
        height, width = canvas.shape[:2]
        all_pixel_hands: list[list[tuple[int, int]]] = []

        for obs in observations:
            points = _landmarks_to_pixels(obs.landmarks, width, height)
            all_pixel_hands.append(points)

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(
                    canvas,
                    points[start_idx],
                    points[end_idx],
                    _COLOR_BONE,
                    2,
                    cv2.LINE_AA,
                )

            for idx, (px, py) in enumerate(points):
                is_tip = idx in FINGERTIP_INDICES
                radius = 5 if is_tip else 3
                color = _COLOR_FINGERTIP if is_tip else _COLOR_JOINT
                cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)

            # Position handedness pill cleanly above the hand bounding box
            min_x = min(pt[0] for pt in points)
            min_y = min(pt[1] for pt in points)
            label = f"{obs.handedness} ({obs.score:.2f})"
            (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, 0.52, 1)

            pad_x, pad_y = 6, 4
            pill_x1 = max(6, min(min_x, width - text_w - 2 * pad_x - 6))
            pill_y2 = max(top_clearance_y + text_h + baseline + 2 * pad_y + 4, min_y - 8)
            pill_y1 = pill_y2 - (text_h + baseline + 2 * pad_y)
            pill_x2 = pill_x1 + text_w + 2 * pad_x

            _blend_rect(canvas, pill_x1, pill_y1, pill_x2, pill_y2, _COLOR_BAR_BG, 0.72)
            cv2.putText(
                canvas,
                label,
                (pill_x1 + pad_x, pill_y1 + pad_y + text_h),
                _FONT,
                0.52,
                _COLOR_TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

        return all_pixel_hands

    def _draw_continuous_pinch_overlay(
        self,
        canvas: NDArray[np.uint8],
        primary_points: list[tuple[int, int]],
        continuous_value: float | None,
        top_bar_h: int,
        bottom_bar_h: int,
    ) -> None:
        """Draw thumb-to-index highlight line and left-edge 0-100% progress gauge."""
        height, width = canvas.shape[:2]

        # 1. Highlighted connector line between thumb tip (4) and index tip (8)
        thumb_pt = primary_points[THUMB_TIP_INDEX]
        index_pt = primary_points[INDEX_TIP_INDEX]
        mid_pt = (
            (thumb_pt[0] + index_pt[0]) // 2,
            (thumb_pt[1] + index_pt[1]) // 2,
        )

        cv2.line(canvas, thumb_pt, index_pt, _COLOR_PINCH_LINE, 3, cv2.LINE_AA)
        cv2.circle(canvas, thumb_pt, 8, _COLOR_PINCH_LINE, -1, cv2.LINE_AA)
        cv2.circle(canvas, index_pt, 8, _COLOR_PINCH_LINE, -1, cv2.LINE_AA)
        cv2.circle(canvas, mid_pt, 6, _COLOR_PINCH_MID, -1, cv2.LINE_AA)

        # 2. Vertical 0-100% progress gauge on the left edge
        gauge_x1, gauge_x2 = 20, 48
        gauge_y1 = top_bar_h + 62
        gauge_y2 = height - bottom_bar_h - 44
        if (gauge_y2 - gauge_y1) < 40 or width < 80:
            return

        pct = (
            max(0.0, min(100.0, float(continuous_value)))
            if continuous_value is not None
            else 0.0
        )

        # Semi-transparent backing track
        _blend_rect(
            canvas,
            gauge_x1 - 6,
            gauge_y1 - 24,
            gauge_x2 + 24,
            gauge_y2 + 30,
            _COLOR_BAR_BG,
            0.60,
        )

        cv2.putText(
            canvas,
            "VOL",
            (gauge_x1 - 2, gauge_y1 - 8),
            _FONT,
            0.48,
            _COLOR_TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        fill_height = int(round((pct / 100.0) * (gauge_y2 - gauge_y1)))
        if fill_height > 0:
            fill_y1 = gauge_y2 - fill_height
            cv2.rectangle(
                canvas,
                (gauge_x1 + 2, fill_y1),
                (gauge_x2 - 2, gauge_y2 - 2),
                _COLOR_GAUGE_FILL,
                -1,
            )

        cv2.rectangle(
            canvas,
            (gauge_x1, gauge_y1),
            (gauge_x2, gauge_y2),
            _COLOR_GAUGE_BORDER,
            2,
            cv2.LINE_AA,
        )

        pct_text = f"{pct:.0f}%"
        cv2.putText(
            canvas,
            pct_text,
            (gauge_x1 - 4, gauge_y2 + 20),
            _FONT,
            0.55,
            _COLOR_TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )

    def _draw_top_status_bar(
        self,
        canvas: NDArray[np.uint8],
        state: ControlState,
        fps: float,
        bar_height: int,
    ) -> None:
        """Render semi-transparent top bar with FPS, Raw/Stable state, and PAUSED badge."""
        _, width = canvas.shape[:2]
        _blend_rect(canvas, 0, 0, width, bar_height, _COLOR_BAR_BG, self._bar_alpha)

        fps_text = f"FPS: {fps:4.1f}"
        telemetry_text = (
            f"Raw: {state.raw_label} ({state.raw_confidence:.2f})  |  "
            f"Stable: {state.stable_label}"
        )

        text_y = max(24, (bar_height + 12) // 2)
        cv2.putText(
            canvas,
            fps_text,
            (12, text_y),
            _FONT,
            0.58,
            _COLOR_FPS_OK,
            2,
            cv2.LINE_AA,
        )

        (fps_w, _), _ = cv2.getTextSize(fps_text, _FONT, 0.58, 2)
        cv2.putText(
            canvas,
            telemetry_text,
            (12 + fps_w + 18, text_y),
            _FONT,
            0.54,
            _COLOR_TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

        if state.paused:
            badge_text = "PAUSED"
            (bw, bh), baseline = cv2.getTextSize(badge_text, _FONT, 0.60, 2)
            pad_x, pad_y = 10, 5
            badge_x2 = width - 12
            badge_x1 = max(12, badge_x2 - (bw + 2 * pad_x))
            badge_h = bh + baseline + 2 * pad_y
            badge_y1 = max(4, (bar_height - badge_h) // 2)
            badge_y2 = min(bar_height - 4, badge_y1 + badge_h)

            cv2.rectangle(
                canvas,
                (badge_x1, badge_y1),
                (badge_x2, badge_y2),
                _COLOR_PAUSED_BG,
                -1,
            )
            cv2.rectangle(
                canvas,
                (badge_x1, badge_y1),
                (badge_x2, badge_y2),
                _COLOR_TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                badge_text,
                (badge_x1 + pad_x, badge_y1 + pad_y + bh),
                _FONT,
                0.60,
                _COLOR_TEXT_PRIMARY,
                2,
                cv2.LINE_AA,
            )

    def _draw_action_banner(
        self,
        canvas: NDArray[np.uint8],
        banner_text: str,
        top_bar_h: int,
    ) -> None:
        """Render temporary notification pill below the top status bar."""
        _, width = canvas.shape[:2]
        (tw, th), baseline = cv2.getTextSize(banner_text, _FONT, 0.58, 2)
        pad_x, pad_y = 12, 6

        box_x1 = 12
        box_y1 = top_bar_h + 8
        box_x2 = min(width - 12, box_x1 + tw + 2 * pad_x)
        box_y2 = box_y1 + th + baseline + 2 * pad_y

        _blend_rect(canvas, box_x1, box_y1, box_x2, box_y2, _COLOR_TOAST_BG, 0.78)
        cv2.rectangle(
            canvas,
            (box_x1, box_y1),
            (box_x2, box_y2),
            _COLOR_TOAST_BORDER,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            banner_text,
            (box_x1 + pad_x, box_y1 + pad_y + th),
            _FONT,
            0.58,
            _COLOR_TEXT_PRIMARY,
            2,
            cv2.LINE_AA,
        )

    def _draw_bottom_hints(
        self,
        canvas: NDArray[np.uint8],
        bar_height: int,
    ) -> None:
        """Render semi-transparent bottom bar with keyboard shortcuts."""
        height, width = canvas.shape[:2]
        y1 = max(0, height - bar_height)
        _blend_rect(canvas, 0, y1, width, height, _COLOR_BAR_BG, self._bar_alpha)

        hint_text = "[P] Pause Actions | [Q] Quit"
        (tw, th), _ = cv2.getTextSize(hint_text, _FONT, 0.52, 1)
        text_x = max(12, (width - tw) // 2)
        text_y = y1 + (bar_height + th) // 2
        cv2.putText(
            canvas,
            hint_text,
            (text_x, text_y),
            _FONT,
            0.52,
            _COLOR_TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        bgr_frame: NDArray[np.uint8],
        observations: list[HandObservation],
        state: ControlState,
        fps: float,
        last_action_text: str | None,
        *,
        action_timestamp_s: float | None = None,
        now_s: float | None = None,
    ) -> NDArray[np.uint8]:
        """Render the complete HUD onto a copy of `bgr_frame` and return it.

        Args:
            bgr_frame: Source BGR frame (never mutated in place).
            observations: Detected hands sorted by confidence descending.
            state: Current temporal ControlState snapshot.
            fps: Smoothed capture frame rate.
            last_action_text: Human-readable action status string, or None.
            action_timestamp_s: Optional monotonic timestamp when the action fired
                for purely functional TTL evaluation.
            now_s: Optional monotonic clock override for deterministic testing.
        """
        if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr_frame.shape}"
            )

        canvas: NDArray[np.uint8] = bgr_frame.copy()
        height = canvas.shape[0]
        top_bar_h = min(46, max(28, height // 10))
        bottom_bar_h = min(32, max(22, height // 14))

        pixel_hands = self._draw_hands(canvas, observations, top_bar_h)

        if state.continuous_mode and pixel_hands:
            self._draw_continuous_pinch_overlay(
                canvas=canvas,
                primary_points=pixel_hands[0],
                continuous_value=state.continuous_value,
                top_bar_h=top_bar_h,
                bottom_bar_h=bottom_bar_h,
            )

        self._draw_top_status_bar(canvas, state, fps, top_bar_h)

        current_time = time.monotonic() if now_s is None else float(now_s)
        banner_text = self._resolve_action_banner(
            last_action_text=last_action_text,
            action_timestamp_s=action_timestamp_s,
            now_s=current_time,
        )
        if banner_text is not None:
            self._draw_action_banner(canvas, banner_text, top_bar_h)

        self._draw_bottom_hints(canvas, bottom_bar_h)
        return canvas


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke test for HudRenderer.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display synthetic HUD preview window (press any key to close).",
    )
    args = parser.parse_args()

    blank = np.full((480, 640, 3), 45, dtype=np.uint8)
    original_copy = blank.copy()

    sample_landmarks = np.array(
        [
            [0.50, 0.80, 0.0],
            [0.44, 0.74, 0.0], [0.39, 0.67, 0.0], [0.35, 0.60, 0.0], [0.32, 0.54, 0.0],
            [0.44, 0.58, 0.0], [0.43, 0.48, 0.0], [0.42, 0.40, 0.0], [0.41, 0.34, 0.0],
            [0.50, 0.56, 0.0], [0.50, 0.45, 0.0], [0.50, 0.36, 0.0], [0.50, 0.28, 0.0],
            [0.56, 0.58, 0.0], [0.57, 0.48, 0.0], [0.58, 0.40, 0.0], [0.59, 0.33, 0.0],
            [0.61, 0.62, 0.0], [0.64, 0.54, 0.0], [0.66, 0.47, 0.0], [0.68, 0.41, 0.0],
        ],
        dtype=np.float32,
    )
    obs = [HandObservation(landmarks=sample_landmarks, handedness="Right", score=0.96)]
    state = ControlState(
        raw_label="pinch_volume",
        raw_confidence=0.94,
        stable_label="pinch_volume",
        continuous_mode=True,
        continuous_value=68.0,
        paused=True,
    )

    hud = HudRenderer(action_display_sec=1.5)
    t0 = 100.0
    frame_active = hud.render(blank, obs, state, 29.8, "Volume: 68%", now_s=t0)
    frame_expired = hud.render(blank, obs, state, 29.8, "Volume: 68%", now_s=t0 + 1.6)

    assert np.array_equal(blank, original_copy), "Input bgr_frame was mutated!"
    assert not np.array_equal(frame_active, frame_expired), "Action banner did not expire!"
    print("HudRenderer smoke test passed (non-mutating + 1.5s banner expiry verified).")

    if args.show:
        cv2.imshow("Block 7 Preview - HudRenderer", frame_active)
        cv2.waitKey(0)
        cv2.destroyAllWindows()