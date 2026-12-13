"""MediaPipe Tasks HandLandmarker adapter conforming to HandDetectorProtocol."""

from __future__ import annotations

from pathlib import Path
import threading
from types import TracebackType

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from src.contracts import FramePacket, HandObservation

OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class MediaPipeHandDetector:
    """Context-managed MediaPipe HandLandmarker wrapper for sequential video frames.

    Conforms structurally to `src.contracts.HandDetectorProtocol`.
    """

    def __init__(
        self,
        model_path: str,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe HandLandmarker model not found at '{resolved_path}'.\n"
                f"Download the official FP16 task bundle from:\n"
                f"  {OFFICIAL_MODEL_URL}\n"
                f"and save it to '{resolved_path}'."
            )

        if num_hands < 1:
            raise ValueError(f"num_hands must be at least 1, got {num_hands}")

        for name, value in (
            ("min_detection_confidence", min_detection_confidence),
            ("min_presence_confidence", min_presence_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be within [0.0, 1.0], got {value}")

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker: HandLandmarker | None = HandLandmarker.create_from_options(
            options
        )
        self._closed: bool = False

    def detect(self, frame: FramePacket) -> list[HandObservation]:
        """Run synchronous video-mode landmark inference on a single FramePacket.

        Returns detected hands sorted deterministically by confidence descending.
        """
        if self._closed or self._landmarker is None:
            raise RuntimeError(
                "Cannot call detect() after MediaPipeHandDetector is closed."
            )

        rgb_contiguous = np.ascontiguousarray(frame.rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)
        result = self._landmarker.detect_for_video(mp_image, frame.timestamp_ms)

        if not result.hand_landmarks:
            return []

        observations: list[HandObservation] = []
        handedness_list = result.handedness or []

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            if len(hand_landmarks) != 21:
                continue

            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                dtype=np.float32,
            )

            handedness_label = "Unknown"
            confidence_score = 0.0
            if idx < len(handedness_list) and handedness_list[idx]:
                top_category = handedness_list[idx][0]
                handedness_label = (
                    top_category.category_name
                    or top_category.display_name
                    or "Unknown"
                )
                confidence_score = float(top_category.score)

            observations.append(
                HandObservation(
                    landmarks=coords,
                    handedness=handedness_label,
                    score=confidence_score,
                )
            )

        # Deterministic sort: highest confidence first, stable tie-breaking by label and wrist x
        observations.sort(
            key=lambda obs: (-obs.score, obs.handedness, float(obs.landmarks[0, 0]))
        )
        return observations

    def close(self) -> None:
        """Release underlying native MediaPipe resources without deadlocking shutdown."""
        if self._closed:
            return
        self._closed = True

        landmarker = self._landmarker
        self._landmarker = None

        if landmarker is None:
            return

        def _close_native() -> None:
            try:
                landmarker.close()
            except Exception:
                pass

        worker = threading.Thread(
            target=_close_native, name="mediapipe-close", daemon=True
        )
        worker.start()
        worker.join(timeout=1.5)

    def __enter__(self) -> MediaPipeHandDetector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


if __name__ == "__main__":
    import cv2

    from src.capture import WebcamCapture
    from src.contracts import HandDetectorProtocol

    MODEL_PATH = "models/hand_landmarker.task"
    WINDOW_NAME = "Block 2 Smoke Test - MediaPipeHandDetector"

    try:
        with (
            WebcamCapture(camera_index=0, width=640, height=480, mirror=True) as cam,
            MediaPipeHandDetector(model_path=MODEL_PATH, num_hands=1) as detector,
        ):
            assert isinstance(detector, HandDetectorProtocol)
            print("Detector active. Press 'q' in the video window or Ctrl+C to quit.")

            while True:
                packet = cam.read()
                if packet is None:
                    print("Frame read failed; exiting.")
                    break

                hands = detector.detect(packet)
                if hands:
                    primary = hands[0]
                    wx, wy, wz = primary.landmarks[0]
                    print(
                        f"[{packet.timestamp_ms:7d} ms] "
                        f"Hand: {primary.handedness:<7} ({primary.score:.2f}) | "
                        f"Wrist (x, y, z): ({wx:.3f}, {wy:.3f}, {wz:.3f})"
                    )

                cv2.imshow(WINDOW_NAME, packet.bgr)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cv2.destroyAllWindows()