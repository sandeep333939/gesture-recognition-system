"""CLI entrypoint and Composition Root for the hand-gesture control application."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

from src.actions import DryRunActionDriver, WindowsActionDriver
from src.app import GestureActionApp
from src.capture import WebcamCapture
from src.classifier import SklearnGestureClassifier
from src.contracts import ActionDriverProtocol
from src.control_engine import GestureControlEngine
from src.hud import HudRenderer
from src.perception import MediaPipeHandDetector

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate the YAML runtime configuration file."""
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found at '{config_path}'. "
            "Verify the path passed to --config."
        )

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration file '{config_path}' must contain a top-level YAML mapping."
        )

    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for config selection and dry-run/live execution."""
    parser = argparse.ArgumentParser(
        description="Local zero-cost hand gesture recognition and Windows action controller."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/actions.yaml"),
        help="Path to YAML configuration file (default: config/actions.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run with DryRunActionDriver (logs actions without modifying OS volume/media).",
    )
    return parser.parse_args(argv)


def build_app(config: dict[str, Any], dry_run: bool) -> GestureActionApp:
    """Compose all concrete pipeline components from config into GestureActionApp.

    Instantiates non-hardware components first so missing model files fail fast
    before opening the webcam or initializing Windows COM audio endpoints.
    """
    cam_cfg: dict[str, Any] = config.get("camera", {})
    models_cfg: dict[str, Any] = config.get("models", {})
    control_cfg: dict[str, Any] = config.get("control", {})

    min_confidence = float(control_cfg.get("min_confidence", 0.72))
    classifier_path = str(
        models_cfg.get("gesture_classifier", "models/gesture_mlp.joblib")
    )
    landmarker_path = str(
        models_cfg.get("hand_landmarker", "models/hand_landmarker.task")
    )

    # 1. Pure-software / offline artifacts first (fail fast before touching hardware)
    classifier = SklearnGestureClassifier(
        model_path=classifier_path,
        min_confidence=min_confidence,
    )
    control_engine = GestureControlEngine.from_config(config)
    hud = HudRenderer(action_display_sec=1.5)

    # 2. Hardware and native resources with rollback cleanup on partial failure
    detector: MediaPipeHandDetector | None = None
    driver: ActionDriverProtocol | None = None
    camera: WebcamCapture | None = None

    try:
        detector = MediaPipeHandDetector(model_path=landmarker_path, num_hands=1)
        driver = DryRunActionDriver() if dry_run else WindowsActionDriver()
        camera = WebcamCapture(
            camera_index=int(cam_cfg.get("index", 0)),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            mirror=bool(cam_cfg.get("mirror", True)),
        )
    except Exception:
        if camera is not None:
            camera.release()
        if driver is not None:
            driver.close()
        if detector is not None:
            detector.close()
        raise

    window_title = (
        "Hand Gesture Control [DRY-RUN]" if dry_run else "Hand Gesture Control [LIVE]"
    )
    return GestureActionApp(
        camera=camera,
        detector=detector,
        classifier=classifier,
        control_engine=control_engine,
        driver=driver,
        hud=hud,
        window_name=window_title,
    )


def main(argv: list[str] | None = None) -> None:
    """Application entrypoint."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config(args.config)
    mode_label = "DRY-RUN" if args.dry_run else "LIVE (Windows OS Actions)"
    logger.info("Loaded config '%s' | Mode: %s", args.config, mode_label)

    app = build_app(config=config, dry_run=args.dry_run)
    app.run()


if __name__ == "__main__":
    main()