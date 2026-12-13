"""Interactive webcam recorder for session-grouped static hand gesture datasets."""

from __future__ import annotations

import argparse
import csv
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture import WebcamCapture
from src.contracts import HandObservation
from src.features import FEATURE_DIM, FEATURE_VERSION, extract_features
from src.perception import MediaPipeHandDetector

GESTURE_KEY_MAP: dict[int, str] = {
    ord("1"): "open_palm",
    ord("2"): "fist",
    ord("3"): "thumbs_up",
    ord("4"): "thumbs_down",
    ord("5"): "peace_sign",
    ord("6"): "pinch_volume",
    ord("7"): "neutral",
}

METADATA_COLUMNS: list[str] = [
    "session_id",
    "label",
    "handedness",
    "timestamp_ms",
    "feature_version",
]
FEATURE_COLUMNS: list[str] = [f"f_{i}" for i in range(FEATURE_DIM)]
CSV_FIELDNAMES: list[str] = METADATA_COLUMNS + FEATURE_COLUMNS


def append_records_to_csv(records: list[dict[str, Any]], csv_path: Path) -> int:
    """Append recorded feature rows to csv_path, creating headers if needed."""
    if not records:
        return 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_has_content = csv_path.exists() and csv_path.stat().st_size > 0

    if file_has_content:
        with csv_path.open("r", newline="", encoding="utf-8") as existing_file:
            reader = csv.reader(existing_file)
            existing_header = next(reader, None)
        if existing_header != CSV_FIELDNAMES:
            raise ValueError(
                f"Existing CSV header in '{csv_path}' does not match expected schema "
                f"(expected {len(CSV_FIELDNAMES)} columns for '{FEATURE_VERSION}')."
            )

    with csv_path.open("a", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=CSV_FIELDNAMES)
        if not file_has_content:
            writer.writeheader()
        writer.writerows(records)

    return len(records)


def _draw_preview_landmarks(frame: np.ndarray, obs: HandObservation) -> None:
    """Render minimal landmark dots so the user can verify tracking during capture."""
    height, width = frame.shape[:2]
    for lm in obs.landmarks:
        px = min(max(int(lm[0] * width), 0), width - 1)
        py = min(max(int(lm[1] * height), 0), height - 1)
        cv2.circle(frame, (px, py), 3, (0, 220, 255), -1)


def _load_runtime_defaults(config_path: Path) -> tuple[dict[str, Any], str]:
    """Load camera settings and MediaPipe model path from config/actions.yaml."""
    if not config_path.is_file():
        return (
            {"index": 0, "width": 640, "height": 480, "mirror": True},
            "models/hand_landmarker.task",
        )
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cam_cfg = cfg.get("camera", {})
    models_cfg = cfg.get("models", {})
    return (
        {
            "index": int(cam_cfg.get("index", 0)),
            "width": int(cam_cfg.get("width", 640)),
            "height": int(cam_cfg.get("height", 480)),
            "mirror": bool(cam_cfg.get("mirror", True)),
        },
        str(models_cfg.get("hand_landmarker", "models/hand_landmarker.task")),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record session-grouped hand gesture landmarks to CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/actions.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gesture_dataset.csv"),
        help="Output CSV dataset path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cam_cfg, landmarker_path = _load_runtime_defaults(args.config)

    pending_records: list[dict[str, Any]] = []
    saved_count: int = 0
    clip_sample_count: int = 0
    active_label: str | None = None
    active_session_id: str | None = None

    window_name = "Block 4 - Gesture Dataset Recorder"
    key_legend = "1:palm 2:fist 3:up 4:down 5:peace 6:pinch 7:neutral | s:save q:quit"

    try:
        with (
            WebcamCapture(
                camera_index=cam_cfg["index"],
                width=cam_cfg["width"],
                height=cam_cfg["height"],
                mirror=cam_cfg["mirror"],
            ) as cam,
            MediaPipeHandDetector(model_path=landmarker_path, num_hands=1) as detector,
        ):
            print(f"Recorder ready. Output target: {args.output}")
            print(key_legend)

            while True:
                packet = cam.read()
                if packet is None:
                    print("Webcam read failed; stopping recorder.")
                    break

                observations = detector.detect(packet)
                display = packet.bgr.copy()

                if observations:
                    primary = observations[0]
                    _draw_preview_landmarks(display, primary)

                    if active_label is not None and active_session_id is not None:
                        bundle = extract_features(primary)
                        row: dict[str, Any] = {
                            "session_id": active_session_id,
                            "label": active_label,
                            "handedness": primary.handedness,
                            "timestamp_ms": packet.timestamp_ms,
                            "feature_version": FEATURE_VERSION,
                        }
                        for idx, value in enumerate(bundle.vector):
                            row[f"f_{idx}"] = float(value)

                        pending_records.append(row)
                        clip_sample_count += 1

                if active_label is not None and active_session_id is not None:
                    status_text = (
                        f"REC [{active_label}] ({active_session_id}) | "
                        f"Clip: {clip_sample_count}"
                    )
                    status_color = (0, 0, 255)
                else:
                    status_text = "IDLE - Press 1-7 to start a new clip"
                    status_color = (0, 255, 0)

                cv2.putText(
                    display,
                    status_text,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    f"Buffered: {len(pending_records)} | Saved this run: {saved_count} | FPS: {packet.fps:.1f}",
                    (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    key_legend,
                    (12, display.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    if pending_records:
                        print(
                            f"Exiting with {len(pending_records)} unsaved rows in buffer "
                            "(press 's' before 'q' next time to persist)."
                        )
                    break

                if key == ord("s"):
                    written = append_records_to_csv(pending_records, args.output)
                    if written > 0:
                        saved_count += written
                        pending_records.clear()
                        print(f"Appended {written} rows to '{args.output}'.")
                    else:
                        print("No buffered rows to save.")
                    continue

                if key in GESTURE_KEY_MAP:
                    chosen_label = GESTURE_KEY_MAP[key]
                    if active_label == chosen_label:
                        print(
                            f"Stopped clip '{active_session_id}' "
                            f"({clip_sample_count} frames captured)."
                        )
                        active_label = None
                        active_session_id = None
                        clip_sample_count = 0
                    else:
                        active_label = chosen_label
                        active_session_id = f"{chosen_label}_{uuid.uuid4().hex[:8]}"
                        clip_sample_count = 0
                        print(f"Started new clip '{active_session_id}' for '{active_label}'.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()