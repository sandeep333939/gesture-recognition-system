"""Scale- and translation-invariant hand landmark feature extraction.

Single source of truth shared between offline dataset recording/training and
real-time webcam inference to prevent training-serving feature skew.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.contracts import FeatureBundle, HandObservation

FEATURE_VERSION: str = "v1_2d_geom"
FEATURE_DIM: int = 67

WRIST_INDEX: int = 0
SCALE_REF_INDEX: int = 9  # MIDDLE_FINGER_MCP
THUMB_TIP_INDEX: int = 4
INDEX_TIP_INDEX: int = 8

# Fingertips: Thumb, Index, Middle, Ring, Pinky
FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
# Base joints paired with each fingertip: Thumb CMC (1) + four finger MCPs (5, 9, 13, 17)
BASE_JOINT_INDICES: tuple[int, ...] = (1, 5, 9, 13, 17)

_MIN_SCALE: float = 1e-6
_NORM_EPS: float = 1e-12
_PAIRWISE_TRIU_I, _PAIRWISE_TRIU_J = np.triu_indices(len(FINGERTIP_INDICES), k=1)


def extract_features(obs: HandObservation) -> FeatureBundle:
    """Extract a 67-dim scale-invariant feature vector and continuous pinch ratio.

    Feature layout (67 float32 values total):
      - [0:42]  Normalized 2D coordinates (x, y) for all 21 landmarks anchored at wrist (0)
                and divided by palm scale ||pts[9] - pts[0]||.
      - [42:47] Fingertip-to-wrist distances for indices [4, 8, 12, 16, 20] (5).
      - [47:52] Fingertip-to-base/MCP distances pairing tips with [1, 5, 9, 13, 17] (5).
      - [52:62] Pairwise Euclidean distances across all 5 fingertips (10).
      - [62:67] Cosines of bend angles between (wrist -> base) and (base -> tip) (5).
    """
    # Perform intermediate geometry in float64 to minimize rounding drift before float32 cast
    pts: NDArray[np.float64] = np.asarray(obs.landmarks[:, :2], dtype=np.float64)

    wrist = pts[WRIST_INDEX]
    rel = pts - wrist

    raw_scale = float(np.linalg.norm(pts[SCALE_REF_INDEX] - wrist))
    hand_scale = max(raw_scale, _MIN_SCALE)

    norm_pts = rel / hand_scale  # shape (21, 2)

    tips = norm_pts[list(FINGERTIP_INDICES)]  # shape (5, 2)
    bases = norm_pts[list(BASE_JOINT_INDICES)]  # shape (5, 2)

    # 1. Fingertip-to-wrist distances (5 features); norm_pts[0] is (0, 0)
    tip_to_wrist = np.linalg.norm(tips, axis=1)

    # 2. Fingertip-to-base/MCP distances (5 features)
    tip_to_mcp = np.linalg.norm(tips - bases, axis=1)

    # 3. Pairwise distances across all 5 fingertips: C(5, 2) = 10 features
    pairwise_diffs = tips[:, None, :] - tips[None, :, :]
    tip_pairwise = np.linalg.norm(
        pairwise_diffs[_PAIRWISE_TRIU_I, _PAIRWISE_TRIU_J],
        axis=1,
    )

    # 4. Cosines of bend angles between (wrist -> base) and (base -> tip) (5 features)
    v_base = bases - norm_pts[WRIST_INDEX]
    v_tip = tips - bases
    dot = np.sum(v_base * v_tip, axis=1)
    denom = np.linalg.norm(v_base, axis=1) * np.linalg.norm(v_tip, axis=1)
    cos_angles = np.divide(
        dot,
        denom,
        out=np.zeros_like(dot),
        where=denom > _NORM_EPS,
    )
    cos_angles = np.clip(cos_angles, -1.0, 1.0)

    vector: NDArray[np.float32] = np.ascontiguousarray(
        np.concatenate(
            [
                norm_pts.reshape(-1),
                tip_to_wrist,
                tip_to_mcp,
                tip_pairwise,
                cos_angles,
            ]
        ),
        dtype=np.float32,
    )

    pinch_ratio = float(
        np.linalg.norm(norm_pts[THUMB_TIP_INDEX] - norm_pts[INDEX_TIP_INDEX])
    )

    return FeatureBundle(
        vector=vector,
        pinch_ratio=pinch_ratio,
        hand_scale=hand_scale,
    )