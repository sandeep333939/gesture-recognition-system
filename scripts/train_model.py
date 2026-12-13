"""Train and evaluate the static hand-gesture MLP classifier without session leakage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import FEATURE_DIM, FEATURE_VERSION


def build_pipeline() -> Pipeline:
    """Create a leak-free StandardScaler + MLPClassifier pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )


def load_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load dataset, verify FEATURE_VERSION, and return (X, y, groups)."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at '{csv_path}'. "
            "Run `uv run python scripts/record_data.py` first."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset at '{csv_path}' contains zero rows.")

    required_meta = {"session_id", "label", "feature_version"}
    missing_meta = required_meta - set(df.columns)
    if missing_meta:
        raise ValueError(f"Missing required metadata columns: {sorted(missing_meta)}")

    found_versions = set(df["feature_version"].dropna().astype(str).unique())
    assert found_versions == {FEATURE_VERSION}, (
        f"Feature version mismatch: expected only '{FEATURE_VERSION}', "
        f"found {sorted(found_versions)}"
    )

    feature_cols = [f"f_{i}" for i in range(FEATURE_DIM)]
    missing_feats = [col for col in feature_cols if col not in df.columns]
    if missing_feats:
        raise ValueError(
            f"Dataset is missing {len(missing_feats)} expected feature columns "
            f"(first missing: {missing_feats[0]})."
        )

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()
    groups = df["session_id"].astype(str).to_numpy()

    if not np.all(np.isfinite(X)):
        raise ValueError("Dataset contains NaN or infinite feature values.")

    if len(np.unique(y)) < 2:
        raise ValueError("At least 2 distinct gesture labels are required to train.")

    if len(np.unique(groups)) < 2:
        raise ValueError(
            "At least 2 distinct session_id clips are required for group splitting."
        )

    return X, y, groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate gesture MLP classifier with session grouping."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/gesture_dataset.csv"),
        help="Path to recorded dataset CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/gesture_mlp.joblib"),
        help="Output path for serialized model bundle.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of session groups reserved for holdout evaluation.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=5,
        help="Maximum number of GroupKFold cross-validation folds.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y, groups = load_dataset(args.data)

    unique_labels = sorted(np.unique(y).tolist())
    unique_groups = np.unique(groups)
    print(
        f"Loaded {len(X)} samples across {len(unique_groups)} sessions "
        f"and {len(unique_labels)} classes ({FEATURE_VERSION})."
    )

    # 1. GroupKFold cross-validation across unseen recording clips
    n_splits = min(args.cv_splits, len(unique_groups))
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        cv_scores = cross_val_score(
            build_pipeline(),
            X,
            y,
            groups=groups,
            cv=gkf,
            scoring="f1_macro",
        )
        print(
            f"\nGroupKFold ({n_splits} folds) Macro F1: "
            f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}"
        )

    # 2. Strict session-grouped holdout split
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    train_sessions = set(groups[train_idx])
    test_sessions = set(groups[test_idx])
    assert train_sessions.isdisjoint(test_sessions), "Session leakage detected!"

    eval_pipeline = build_pipeline()
    eval_pipeline.fit(X[train_idx], y[train_idx])
    y_pred = eval_pipeline.predict(X[test_idx])

    print(
        f"\nHoldout Split: {len(train_idx)} train samples ({len(train_sessions)} sessions) | "
        f"{len(test_idx)} test samples ({len(test_sessions)} sessions)"
    )
    print("\nPer-Class Classification Report (Held-Out Sessions):")
    print(
        classification_report(
            y[test_idx],
            y_pred,
            labels=unique_labels,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y[test_idx], y_pred, labels=unique_labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true:{lbl}" for lbl in unique_labels],
        columns=[f"pred:{lbl}" for lbl in unique_labels],
    )
    print("Confusion Matrix (Held-Out Sessions):")
    print(cm_df.to_string())

    # 3. Fit final production model on all sessions and persist versioned bundle
    final_pipeline = build_pipeline()
    final_pipeline.fit(X, y)

    classes = [str(cls) for cls in final_pipeline.classes_]
    bundle = {
        "model": final_pipeline,
        "feature_version": FEATURE_VERSION,
        "classes": classes,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(
        f"\nSaved versioned model bundle ('{FEATURE_VERSION}', {len(classes)} classes) "
        f"to '{args.output}'."
    )


if __name__ == "__main__":
    main()