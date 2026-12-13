
"""Webcam frame acquisition, color conversion, monotonic timing, and FPS tracking."""

from __future__ import annotations

import sys
import time
from types import TracebackType

import cv2
import numpy as np

from src.contracts import FramePacket


class WebcamCapture:
    """Context-managed OpenCV webcam reader producing immutable FramePackets.

    On Windows, opens the camera with the DirectShow backend (`cv2.CAP_DSHOW`)
    first and falls back to OpenCV's default backend (`cv2.CAP_ANY`) if needed.
    Note that emitted ``FramePacket.fps`` values reflect effective pipeline
    throughput FPS (measured between successive ``read()`` calls), not raw
    camera driver capture FPS.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = True,
        fps_alpha: float = 0.1,
    ) -> None:
        if camera_index < 0:
            raise ValueError(f"camera_index must be >= 0, got {camera_index}")
        if width <= 0 or height <= 0:
            raise ValueError(
                f"width and height must be > 0, got {width}x{height}"
            )
        if not (0.0 < fps_alpha <= 1.0):
            raise ValueError(f"fps_alpha must be in (0.0, 1.0], got {fps_alpha}")

        self._camera_index = camera_index
        self._mirror = mirror
        self._fps_alpha = fps_alpha

        self._cap = self._open_capture(camera_index)
        try:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))

            self._start_time_s: float = time.monotonic()
            self._last_timestamp_ms: int = -1
            self._prev_frame_time_s: float | None = None
            self._fps: float = 0.0
        except Exception:
            self.release()
            raise

    @staticmethod
    def _open_capture(camera_index: int) -> cv2.VideoCapture:
        """Open the capture device, preferring DirectShow on Windows."""
        if sys.platform == "win32":
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Failed to open webcam at index {camera_index}. "
                "Verify the camera is connected and not held by another application."
            )
        return cap

    @property
    def actual_resolution(self) -> tuple[int, int]:
        """Return the (width, height) negotiated by the camera driver."""
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def read(self, max_read_retries: int = 5) -> FramePacket | None:
        """Read one frame and return an immutable FramePacket, or None on failure.

        Retries up to ``max_read_retries`` times (sleeping 0.005 s between
        transient failed reads) before returning ``None``. Returned ``bgr`` and
        ``rgb`` arrays are marked read-only, and ``FramePacket.fps`` reflects
        effective pipeline throughput FPS measured across consecutive ``read()``
        calls.
        """
        if max_read_retries < 1:
            raise ValueError(
                f"max_read_retries must be >= 1, got {max_read_retries}"
            )
        if not self._cap.isOpened():
            return None

        bgr: np.ndarray | None = None
        for attempt in range(max_read_retries):
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.size > 0:
                bgr = frame
                break
            if attempt < max_read_retries - 1:
                time.sleep(0.005)

        if bgr is None:
            return None

        now_s = time.monotonic()

        if self._mirror:
            bgr = cv2.flip(bgr, 1)

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        bgr.setflags(write=False)
        rgb.setflags(write=False)

        elapsed_ms = int((now_s - self._start_time_s) * 1000.0)
        timestamp_ms = max(elapsed_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        if self._prev_frame_time_s is not None:
            dt = now_s - self._prev_frame_time_s
            if dt > 0.0:
                inst_fps = 1.0 / dt
                if self._fps <= 0.0:
                    self._fps = inst_fps
                else:
                    self._fps = (
                        self._fps_alpha * inst_fps
                        + (1.0 - self._fps_alpha) * self._fps
                    )
        self._prev_frame_time_s = now_s

        return FramePacket(
            bgr=bgr,
            rgb=rgb,
            timestamp_ms=timestamp_ms,
            fps=self._fps,
        )

    def release(self) -> None:
        """Release the underlying OpenCV VideoCapture handle."""
        if self._cap.isOpened():
            self._cap.release()

    def __enter__(self) -> WebcamCapture:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


if __name__ == "__main__":
    WINDOW_NAME = "Block 1 Smoke Test - WebcamCapture"
    try:
        with WebcamCapture(camera_index=0, width=640, height=480, mirror=True) as cam:
            w, h = cam.actual_resolution
            print(f"Camera opened at {w}x{h}. Press 'q' in the video window to exit.")
            while True:
                packet = cam.read()
                if packet is None:
                    print("Frame read failed; exiting.")
                    break

                frame = packet.bgr.copy()
                cv2.putText(
                    frame,
                    f"FPS: {packet.fps:.1f} | ts: {packet.timestamp_ms} ms",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, frame)

                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()