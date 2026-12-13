"""Unit tests verifying geometric accuracy, invariance, and edge-case safety."""

from __future__ import annotations

import numpy as np
import pytest

from src.contracts import FeatureBundle, HandObservation
from src.features import FEATURE_DIM, FEATURE_VERSION, extract_features


def _make_sample_hand() -> HandObservation:
    """Create a realistic, non-degenerate 21-landmark synthetic open hand."""
    coords = np.array(
        [
            [0.50, 0.80, 0.00],  # 0  WRIST
            [0.44, 0.74, -0.01],  # 1  THUMB_CMC
            [0.39, 0.67, -0.02],  # 2  THUMB_MCP
            [0.35, 0.60, -0.02],  # 3  THUMB_IP
            [0.31, 0.54, -0.03],  # 4  THUMB_TIP
            [0.44, 0.58, -0.01],  # 5  INDEX_MCP
            [0.42, 0.48, -0.02],  # 6  INDEX_PIP
            [0.41, 0.40, -0.02],  # 7  INDEX_DIP
            [0.40, 0.33, -0.03],  # 8  INDEX_TIP
            [0.50, 0.56, -0.01],  # 9  MIDDLE_MCP
            [0.50, 0.45, -0.02],  # 10 MIDDLE_PIP
            [0.50, 0.36, -0.02],  # 11 MIDDLE_DIP
            [0.50, 0.28, -0.03],  # 12 MIDDLE_TIP
            [0.56, 0.58, -0.01],  # 13 RING_MCP
            [0.57, 0.48, -0.02],  # 14 RING_PIP
            [0.58, 0.40, -0.02],  # 15 RING_DIP
            [0.59, 0.33, -0.03],  # 16 RING_TIP
            [0.61, 0.62, -0.01],  # 17 PINKY_MCP
            [0.64, 0.54, -0.02],  # 18 PINKY_PIP
            [0.66, 0.47, -0.02],  # 19 PINKY_DIP
            [0.68, 0.41, -0.03],  # 20 PINKY_TIP
        ],
        dtype=np.float32,
    )
    return HandObservation(landmarks=coords, handedness="Right", score=0.95)


def test_feature_contract_shape_and_version() -> None:
    obs = _make_sample_hand()
    bundle = extract_features(obs)

    assert FEATURE_VERSION == "v1_2d_geom"
    assert isinstance(bundle, FeatureBundle)
    assert bundle.vector.shape == (FEATURE_DIM,)
    assert bundle.vector.dtype == np.float32
    assert np.all(np.isfinite(bundle.vector))
    assert bundle.hand_scale > 0.0
    assert bundle.pinch_ratio > 0.0


@pytest.mark.parametrize("shift", [(0.35, -0.22), (-1.5, 2.75), (10.0, -4.25)])
def test_translation_invariance(shift: tuple[float, float]) -> None:
    dx, dy = shift
    base_obs = _make_sample_hand()
    shifted_coords = base_obs.landmarks.copy()
    shifted_coords[:, 0] += np.float32(dx)
    shifted_coords[:, 1] += np.float32(dy)
    shifted_obs = HandObservation(
        landmarks=shifted_coords,
        handedness=base_obs.handedness,
        score=base_obs.score,
    )

    base_bundle = extract_features(base_obs)
    shifted_bundle = extract_features(shifted_obs)

    np.testing.assert_allclose(
        shifted_bundle.vector,
        base_bundle.vector,
        rtol=1e-5,
        atol=1e-5,
        strict=True,
    )
    assert shifted_bundle.pinch_ratio == pytest.approx(
        base_bundle.pinch_ratio, rel=1e-5, abs=1e-5
    )
    assert shifted_bundle.hand_scale == pytest.approx(
        base_bundle.hand_scale, rel=1e-5, abs=1e-5
    )


def test_scale_invariance() -> None:
    scale_factor = 2.5
    base_obs = _make_sample_hand()
    scaled_coords = (base_obs.landmarks * np.float32(scale_factor)).astype(np.float32)
    scaled_obs = HandObservation(
        landmarks=scaled_coords,
        handedness=base_obs.handedness,
        score=base_obs.score,
    )

    base_bundle = extract_features(base_obs)
    scaled_bundle = extract_features(scaled_obs)

    np.testing.assert_allclose(
        scaled_bundle.vector,
        base_bundle.vector,
        rtol=1e-5,
        atol=1e-5,
        strict=True,
    )
    assert scaled_bundle.pinch_ratio == pytest.approx(
        base_bundle.pinch_ratio, rel=1e-5, abs=1e-5
    )
    assert scaled_bundle.hand_scale == pytest.approx(
        base_bundle.hand_scale * scale_factor, rel=1e-5, abs=1e-5
    )


def test_combined_translation_scale_and_z_independence() -> None:
    base_obs = _make_sample_hand()
    transformed = base_obs.landmarks.copy()
    transformed[:, :2] = transformed[:, :2] * np.float32(2.5) + np.array(
        [0.42, -0.18], dtype=np.float32
    )
    # Perturb z-depth heavily to verify v1_2d_geom ignores noisy z coordinates
    transformed[:, 2] = np.linspace(-0.5, 0.5, 21, dtype=np.float32)

    transformed_obs = HandObservation(
        landmarks=transformed,
        handedness=base_obs.handedness,
        score=base_obs.score,
    )

    base_bundle = extract_features(base_obs)
    transformed_bundle = extract_features(transformed_obs)

    np.testing.assert_allclose(
        transformed_bundle.vector,
        base_bundle.vector,
        rtol=1e-5,
        atol=1e-5,
        strict=True,
    )
    assert transformed_bundle.pinch_ratio == pytest.approx(
        base_bundle.pinch_ratio, rel=1e-5, abs=1e-5
    )


def test_known_geometry_and_angle_cosines() -> None:
    coords = np.zeros((21, 3), dtype=np.float32)
    coords[0, :2] = [0.0, 0.0]  # Wrist at origin
    coords[9, :2] = [0.0, 1.0]  # Middle MCP -> hand_scale = 1.0
    coords[12, :2] = [0.0, 2.0]  # Straight middle finger -> cos(0 deg) = +1.0

    coords[5, :2] = [1.0, 0.0]  # Index MCP along +x
    coords[8, :2] = [1.0, 1.0]  # Index tip bent 90 deg -> cos(90 deg) = 0.0

    coords[1, :2] = [-1.0, 0.0]  # Thumb CMC along -x
    coords[4, :2] = [0.5, 1.0]  # Thumb tip -> distance to index tip (1.0, 1.0) = 0.5

    obs = HandObservation(landmarks=coords, handedness="Right", score=1.0)
    bundle = extract_features(obs)

    assert bundle.hand_scale == pytest.approx(1.0, abs=1e-6)
    assert bundle.pinch_ratio == pytest.approx(0.5, abs=1e-6)

    cos_angles = bundle.vector[62:67]
    # Order matches FINGERTIP_INDICES: (Thumb=0, Index=1, Middle=2, Ring=3, Pinky=4)
    assert cos_angles[1] == pytest.approx(0.0, abs=1e-6)  # Index bent 90 deg
    assert cos_angles[2] == pytest.approx(1.0, abs=1e-6)  # Middle straight


def test_degenerate_zero_landmarks_are_safe() -> None:
    obs = HandObservation(
        landmarks=np.zeros((21, 3), dtype=np.float32),
        handedness="Unknown",
        score=0.0,
    )
    bundle = extract_features(obs)

    assert bundle.hand_scale == pytest.approx(1e-6)
    assert bundle.pinch_ratio == pytest.approx(0.0)
    assert bundle.vector.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(bundle.vector))