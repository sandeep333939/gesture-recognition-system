"""Immutable data transfer contracts and structural Protocol interfaces.

All downstream pipeline stages (capture, perception, features, classification,
control, OS action dispatch, and HUD rendering) depend solely on the types
defined in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Single captured video frame with synchronized color formats and timing.

    Attributes:
        bgr: Raw or mirrored frame in OpenCV BGR channel order, shape (H, W, 3).
        rgb: Contiguous RGB copy for ML inference, shape (H, W, 3).
        timestamp_ms: Strictly monotonically increasing frame timestamp in ms.
        fps: Exponentially smoothed capture frame rate.
    """

    bgr: NDArray[np.uint8]
    rgb: NDArray[np.uint8]
    timestamp_ms: int
    fps: float


@dataclass(frozen=True, slots=True)
class HandObservation:
    """Single detected hand returned by a landmark perception backend.

    Attributes:
        landmarks: Normalized 3D hand keypoints with shape (21, 3) and dtype float32.
        handedness: Predicted hand label (e.g., 'Left', 'Right', or 'Unknown').
        score: Handedness or detection confidence score in [0.0, 1.0].
    """

    landmarks: NDArray[np.float32]
    handedness: str
    score: float

    def __post_init__(self) -> None:
        if self.landmarks.shape != (21, 3):
            raise ValueError(
                f"HandObservation.landmarks must have shape (21, 3), got {self.landmarks.shape}"
            )


@dataclass(frozen=True, slots=True)
class FeatureBundle:
    """Scale- and translation-invariant feature outputs for one hand observation.

    Attributes:
        vector: 1D float32 feature vector consumed by the static gesture classifier.
        pinch_ratio: Thumb-tip (4) to index-tip (8) distance divided by palm scale.
        hand_scale: Reference palm length (wrist 0 to middle-MCP 9) before normalization.
    """

    vector: NDArray[np.float32]
    pinch_ratio: float
    hand_scale: float


@dataclass(frozen=True, slots=True)
class GesturePrediction:
    """Frame-level output from a gesture classifier before temporal smoothing.

    Attributes:
        label: Top predicted class label, or 'none' when confidence gating fails.
        confidence: Predicted probability for the top class in [0.0, 1.0].
        is_confident: True if confidence meets or exceeds the configured threshold.
    """

    label: str
    confidence: float
    is_confident: bool


@dataclass(frozen=True, slots=True)
class ControlState:
    """Snapshot of the temporal control engine used by the stateless HUD.

    Attributes:
        raw_label: Current frame's raw classifier output.
        raw_confidence: Confidence score for raw_label.
        stable_label: Debounced gesture label after sliding-window hysteresis.
        continuous_mode: True while an analog gesture (e.g., pinch_volume) is active.
        continuous_value: Filtered 0-100 control value when continuous_mode is True.
        paused: True when action execution is manually suspended for safety.
    """

    raw_label: str
    raw_confidence: float
    stable_label: str
    continuous_mode: bool
    continuous_value: float | None
    paused: bool


@dataclass(frozen=True, slots=True)
class ActionEvent:
    """Debounced command emitted by the control engine for an OS action driver.

    Attributes:
        action_type: Semantic command key (e.g., 'set_volume_percent', 'media_next').
        gesture: Gesture label that triggered this event.
        value: Optional numeric payload (e.g., volume delta or 0-100 target level).
        timestamp_s: Monotonic timestamp in seconds when the event was generated.
    """

    action_type: str
    gesture: str
    value: float | None
    timestamp_s: float


@runtime_checkable
class HandDetectorProtocol(Protocol):
    """Interface for hand landmark perception backends."""

    def detect(self, frame: FramePacket) -> list[HandObservation]:
        """Detect hands and extract 21 3D landmarks from a FramePacket."""
        ...

    def close(self) -> None:
        """Release underlying inference models and native resources."""
        ...


@runtime_checkable
class GestureClassifierProtocol(Protocol):
    """Interface for static or sequence gesture classifiers."""

    @property
    def classes(self) -> list[str]:
        """Ordered list of class labels supported by the classifier."""
        ...

    def predict(self, features: NDArray[np.float32]) -> GesturePrediction:
        """Predict a gesture class and confidence score from a feature vector."""
        ...


@runtime_checkable
class ActionDriverProtocol(Protocol):
    """Interface for executing desktop and media actions on the host OS."""

    def execute(self, event: ActionEvent) -> str:
        """Execute an ActionEvent and return a short human-readable status message."""
        ...

    def close(self) -> None:
        """Release OS handles or COM interfaces cleanly."""
        ...
