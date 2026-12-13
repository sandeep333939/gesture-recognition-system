"""Main real-time loop orchestrator wiring all pipeline stages via injection."""

from __future__ import annotations

import logging
import time

import cv2

from src.capture import WebcamCapture
from src.contracts import (
    ActionDriverProtocol,
    FeatureBundle,
    GestureClassifierProtocol,
    GesturePrediction,
    HandDetectorProtocol,
)
from src.control_engine import GestureControlEngine
from src.features import extract_features
from src.hud import HudRenderer

logger = logging.getLogger(__name__)


class GestureActionApp:
    """Executes the real-time capture -> perception -> control -> action -> HUD loop.

    All collaborators are injected through the constructor so the orchestrator
    remains decoupled from concrete ML models and OS drivers.
    """

    def __init__(
        self,
        camera: WebcamCapture,
        detector: HandDetectorProtocol,
        classifier: GestureClassifierProtocol,
        control_engine: GestureControlEngine,
        driver: ActionDriverProtocol,
        hud: HudRenderer,
        window_name: str = "Hand Gesture Control",
    ) -> None:
        self._camera = camera
        self._detector = detector
        self._classifier = classifier
        self._control_engine = control_engine
        self._driver = driver
        self._hud = hud
        self._window_name = window_name

    def _cleanup(self) -> None:
        """Release every hardware, model, OS, and UI resource independently."""
        for label, closer in (
            ("camera.release()", self._camera.release),
            ("detector.close()", self._detector.close),
            ("driver.close()", self._driver.close),
            ("cv2.destroyAllWindows()", cv2.destroyAllWindows),
        ):
            try:
                closer()
            except Exception as exc:
                logger.warning("Error during cleanup step '%s': %s", label, exc)

    def run(self) -> None:
        """Run the main real-time frame loop with guaranteed resource teardown."""
        last_action_text: str | None = None
        last_action_ts: float | None = None

        width, height = self._camera.actual_resolution
        logger.info(
            "Starting '%s' at %dx%d. Controls: [P] Pause/Resume Actions | [Q] Quit",
            self._window_name,
            width,
            height,
        )

        try:
            while True:
                # 1. Capture mirrored BGR + contiguous RGB frame with monotonic ms
                frame = self._camera.read()
                if frame is None:
                    logger.warning("Webcam frame read returned None; shutting down.")
                    break

                # 2. Detect 21 3D hand landmarks in VIDEO mode
                observations = self._detector.detect(frame)

                # 3. Extract scale-invariant features and classify primary hand
                bundle: FeatureBundle | None
                pred: GesturePrediction | None
                if observations:
                    bundle = extract_features(observations[0])
                    pred = self._classifier.predict(bundle.vector)
                else:
                    bundle = None
                    pred = None

                # 4. Update temporal hysteresis FSM and continuous One Euro Filter
                now_s = time.monotonic()
                state, event = self._control_engine.update(pred, bundle, now_s)

                # 5. Dispatch debounced OS action (or dry-run log) if emitted
                if event is not None:
                    last_action_text = self._driver.execute(event)
                    last_action_ts = now_s

                # 6. Render stateless visual HUD onto a frame copy
                display = self._hud.render(
                    frame.bgr,
                    observations,
                    state,
                    frame.fps,
                    last_action_text,
                    action_timestamp_s=last_action_ts,
                    now_s=now_s,
                )

                # 7. Display frame and process safety pause / quit hotkeys
                cv2.imshow(self._window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    logger.info("Quit key received; exiting cleanly.")
                    break

                if key in (ord("p"), ord("P")):
                    new_paused = not self._control_engine.paused
                    self._control_engine.set_paused(new_paused)
                    logger.info(
                        "Action execution %s.",
                        "PAUSED" if new_paused else "RESUMED",
                    )
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received; exiting cleanly.")
        finally:
            self._cleanup()