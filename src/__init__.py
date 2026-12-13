"""Core package for the local hand-gesture recognition and action pipeline.

Public API symbols are exposed lazily via PEP 562 ``__getattr__`` so importing
lightweight submodules (such as ``src.contracts`` or ``src.control_engine``)
does not eagerly import OpenCV, MediaPipe, scikit-learn, or Windows COM drivers.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.actions import DryRunActionDriver, WindowsActionDriver
    from src.app import GestureActionApp
    from src.capture import WebcamCapture
    from src.classifier import SklearnGestureClassifier
    from src.contracts import (
        ActionDriverProtocol,
        ActionEvent,
        ControlState,
        FeatureBundle,
        FramePacket,
        GestureClassifierProtocol,
        GesturePrediction,
        HandDetectorProtocol,
        HandObservation,
    )
    from src.control_engine import GestureControlEngine, OneEuroFilter
    from src.features import FEATURE_DIM, FEATURE_VERSION, extract_features
    from src.hud import HudRenderer
    from src.perception import OFFICIAL_MODEL_URL, MediaPipeHandDetector

__version__ = "0.1.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Data contracts & structural protocols
    "ActionDriverProtocol": ("src.contracts", "ActionDriverProtocol"),
    "ActionEvent": ("src.contracts", "ActionEvent"),
    "ControlState": ("src.contracts", "ControlState"),
    "FeatureBundle": ("src.contracts", "FeatureBundle"),
    "FramePacket": ("src.contracts", "FramePacket"),
    "GestureClassifierProtocol": ("src.contracts", "GestureClassifierProtocol"),
    "GesturePrediction": ("src.contracts", "GesturePrediction"),
    "HandDetectorProtocol": ("src.contracts", "HandDetectorProtocol"),
    "HandObservation": ("src.contracts", "HandObservation"),
    # Capture & perception
    "WebcamCapture": ("src.capture", "WebcamCapture"),
    "MediaPipeHandDetector": ("src.perception", "MediaPipeHandDetector"),
    "OFFICIAL_MODEL_URL": ("src.perception", "OFFICIAL_MODEL_URL"),
    # Feature engineering & classification
    "FEATURE_DIM": ("src.features", "FEATURE_DIM"),
    "FEATURE_VERSION": ("src.features", "FEATURE_VERSION"),
    "extract_features": ("src.features", "extract_features"),
    "SklearnGestureClassifier": ("src.classifier", "SklearnGestureClassifier"),
    # Temporal control engine
    "GestureControlEngine": ("src.control_engine", "GestureControlEngine"),
    "OneEuroFilter": ("src.control_engine", "OneEuroFilter"),
    # Action drivers, HUD, and application loop
    "DryRunActionDriver": ("src.actions", "DryRunActionDriver"),
    "WindowsActionDriver": ("src.actions", "WindowsActionDriver"),
    "HudRenderer": ("src.hud", "HudRenderer"),
    "GestureActionApp": ("src.app", "GestureActionApp"),
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    """Lazily resolve and cache top-level package exports on first access."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_path, attr_name = target
    value = getattr(import_module(module_path), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy exports alongside standard module attributes."""
    return sorted(set(globals()) | set(__all__))
