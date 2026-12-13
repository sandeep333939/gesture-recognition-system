"""Scikit-learn runtime classifier adapter conforming to GestureClassifierProtocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray

from src.contracts import GesturePrediction
from src.features import FEATURE_DIM, FEATURE_VERSION


class SklearnGestureClassifier:
    """Loads a versioned scikit-learn Pipeline bundle for frame-level inference.

    Conforms structurally to `src.contracts.GestureClassifierProtocol`.
    """

    def __init__(
        self,
        model_path: str | Path,
        min_confidence: float = 0.72,
    ) -> None:
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(
                f"min_confidence must be within [0.0, 1.0], got {min_confidence}"
            )

        resolved_path = Path(model_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Trained gesture model bundle not found at '{resolved_path}'.\n"
                "Record a dataset and train the model first:\n"
                "  uv run python scripts/record_data.py\n"
                "  uv run python scripts/train_model.py"
            )

        bundle: Any = joblib.load(resolved_path)
        if not isinstance(bundle, dict):
            raise ValueError(
                f"Expected a dict bundle in '{resolved_path}', got {type(bundle).__name__}."
            )

        required_keys = {"model", "feature_version", "classes"}
        missing_keys = required_keys - set(bundle.keys())
        if missing_keys:
            raise ValueError(
                f"Model bundle '{resolved_path}' is missing required keys: {sorted(missing_keys)}"
            )

        saved_version = str(bundle["feature_version"])
        if saved_version != FEATURE_VERSION:
            raise ValueError(
                f"Model feature_version mismatch: model expects '{saved_version}', "
                f"but runtime extracts '{FEATURE_VERSION}'. Retrain the model."
            )

        self._model = bundle["model"]
        self._classes: list[str] = [str(cls) for cls in bundle["classes"]]
        if not self._classes:
            raise ValueError("Model bundle contains an empty 'classes' list.")

        self._min_confidence: float = float(min_confidence)

    @property
    def classes(self) -> list[str]:
        """Return the ordered list of class labels supported by this model."""
        return list(self._classes)

    def predict(self, features: NDArray[np.float32]) -> GesturePrediction:
        """Predict top gesture class and confidence gate from a 67-dim vector."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != FEATURE_DIM:
            raise ValueError(
                f"Expected 1D feature vector of shape ({FEATURE_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            return GesturePrediction(label="none", confidence=0.0, is_confident=False)

        probs = self._model.predict_proba(arr.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        top_label = self._classes[best_idx]

        is_confident = best_conf >= self._min_confidence
        gated_label = top_label if is_confident else "none"

        return GesturePrediction(
            label=gated_label,
            confidence=best_conf,
            is_confident=is_confident,
        )


if __name__ == "__main__":
    from src.contracts import GestureClassifierProtocol

    clf = SklearnGestureClassifier("models/gesture_mlp.joblib", min_confidence=0.72)
    assert isinstance(clf, GestureClassifierProtocol)
    dummy_pred = clf.predict(np.zeros(FEATURE_DIM, dtype=np.float32))
    print(f"Classifier OK | Classes: {clf.classes} | Zero-vector pred: {dummy_pred}")