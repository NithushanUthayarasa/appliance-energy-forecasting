"""Final modeling scaling and leakage validation utilities.

Operates on the finalized 35-feature physical-unit datasets produced by
feature engineering (``train_features.csv``, ``validation_features.csv``,
``test_features.csv``). Fits separate ``StandardScaler`` instances strictly
on the training split and exports model-ready CSVs without modifying the raw
dataset, earlier preprocessing scalers, or feature-engineering outputs.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TIMESTAMP_COL = "date"
TARGET_COL = "target_Appliances_t_plus_10m"
TARGET_SCALED_COL = "target_Appliances_t_plus_10m_scaled"
CANDIDATE_SEQUENCE_LENGTHS = [36, 72, 144, 288, 1008]


def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_final_feature_datasets(
    processed_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load finalized physical-unit feature splits and feature metadata JSON."""
    train_df = pd.read_csv(processed_dir / "train_features.csv", parse_dates=[TIMESTAMP_COL])
    val_df = pd.read_csv(processed_dir / "validation_features.csv", parse_dates=[TIMESTAMP_COL])
    test_df = pd.read_csv(processed_dir / "test_features.csv", parse_dates=[TIMESTAMP_COL])
    metadata = json.loads((processed_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    return train_df, val_df, test_df, metadata


def get_selected_features(
    train_df: pd.DataFrame,
    feature_metadata: Dict[str, object],
    timestamp_col: str = TIMESTAMP_COL,
    target_col: str = TARGET_COL,
) -> List[str]:
    """Identify and validate the finalized selected input feature list."""
    selected = list(feature_metadata["selected_features"])
    assert timestamp_col not in selected, "Timestamp column must not be in model features."
    assert target_col not in selected, "Target column must not be in model features."
    missing = [c for c in selected if c not in train_df.columns]
    if missing:
        raise ValueError(f"Selected features missing from train_features.csv: {missing}")
    return selected


def fit_final_scalers(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET_COL,
) -> Tuple[StandardScaler, StandardScaler]:
    """Fit separate StandardScaler instances strictly on training data."""
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(train_df[feature_cols])
    target_scaler.fit(train_df[[target_col]])
    return feature_scaler, target_scaler


def transform_split_to_model_ready(
    split_df: pd.DataFrame,
    feature_cols: List[str],
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    timestamp_col: str = TIMESTAMP_COL,
    target_col: str = TARGET_COL,
    target_scaled_col: str = TARGET_SCALED_COL,
) -> pd.DataFrame:
    """Transform a split using training-fitted scalers while preserving timestamp and Wh target."""
    out = pd.DataFrame({timestamp_col: split_df[timestamp_col].values})
    scaled_x = feature_scaler.transform(split_df[feature_cols])
    scaled_df = pd.DataFrame(scaled_x, columns=feature_cols, index=out.index)
    out = pd.concat([out, scaled_df], axis=1)
    out[target_col] = split_df[target_col].to_numpy(dtype=np.float64)
    out[target_scaled_col] = target_scaler.transform(split_df[[target_col]]).ravel()
    return out


def inverse_transform_target(
    scaled_values: np.ndarray,
    target_scaler: StandardScaler,
) -> np.ndarray:
    """Convert standardized target predictions back into original Wh units."""
    arr = np.asarray(scaled_values, dtype=np.float64).reshape(-1, 1)
    return target_scaler.inverse_transform(arr).ravel()


def validate_final_scaling(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    train_ready: pd.DataFrame,
    val_ready: pd.DataFrame,
    test_ready: pd.DataFrame,
    feature_cols: List[str],
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    timestamp_col: str = TIMESTAMP_COL,
    target_col: str = TARGET_COL,
    target_scaled_col: str = TARGET_SCALED_COL,
) -> Dict[str, object]:
    """Verify training-only scaling, zero NaNs/infs, inverse transform, and column hygiene."""
    # Feature count & exclusion of timestamp/target
    assert len(feature_cols) == 35, f"Expected 35 features, got {len(feature_cols)}"
    assert timestamp_col not in feature_cols and target_col not in feature_cols

    # Training-only fit verification
    assert np.isclose(feature_scaler.n_samples_seen_, len(train_raw))
    assert np.isclose(target_scaler.n_samples_seen_, len(train_raw))
    assert np.allclose(feature_scaler.mean_, train_raw[feature_cols].mean().to_numpy(dtype=np.float64), atol=1e-9)
    assert np.isclose(target_scaler.mean_[0], float(train_raw[target_col].mean()), atol=1e-9)

    # Verify train scaled mean ~ 0, std ~ 1
    assert np.allclose(train_ready[feature_cols].mean().to_numpy(), 0.0, atol=1e-7)
    assert np.allclose(train_ready[feature_cols].std(ddof=0).to_numpy(), 1.0, atol=1e-7)

    # Verify validation/test transformed using training scaler (not self-standardized)
    val_expected = feature_scaler.transform(val_raw[feature_cols])
    test_expected = feature_scaler.transform(test_raw[feature_cols])
    assert np.allclose(val_ready[feature_cols].to_numpy(), val_expected, atol=1e-9)
    assert np.allclose(test_ready[feature_cols].to_numpy(), test_expected, atol=1e-9)

    # No NaNs or infinities
    numeric_check = feature_cols + [target_col, target_scaled_col]
    for name, frame in [("train", train_ready), ("validation", val_ready), ("test", test_ready)]:
        arr = frame[numeric_check].to_numpy(dtype=np.float64)
        assert not np.isnan(arr).any(), f"NaNs found in {name}_model_ready!"
        assert not np.isinf(arr).any(), f"Infinite values found in {name}_model_ready!"

    # Inverse target transformation recovery
    for name, raw_f, ready_f in [
        ("train", train_raw, train_ready),
        ("validation", val_raw, val_ready),
        ("test", test_raw, test_ready),
    ]:
        recovered = inverse_transform_target(ready_f[target_scaled_col].to_numpy(), target_scaler)
        assert np.allclose(recovered, raw_f[target_col].to_numpy(dtype=np.float64), atol=1e-9), (
            f"Inverse transform mismatch on {name}!"
        )

    # Strict chronological separation
    assert train_ready[timestamp_col].max() < val_ready[timestamp_col].min()
    assert val_ready[timestamp_col].max() < test_ready[timestamp_col].min()

    return {
        "feature_count_is_35": True,
        "timestamp_preserved_separately": True,
        "feature_scaler_fit_on_training_only": True,
        "target_scaler_fit_on_training_only": True,
        "validation_transformed_with_train_scaler": True,
        "test_transformed_with_train_scaler": True,
        "no_nans": True,
        "no_infinite_values": True,
        "inverse_target_transformation_correct": True,
        "no_train_val_test_overlap": True,
        "overall_status": "PASS",
    }


def save_modeling_artifacts(
    processed_dir: Path,
    train_ready: pd.DataFrame,
    val_ready: pd.DataFrame,
    test_ready: pd.DataFrame,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    metadata: Dict[str, object],
) -> Dict[str, str]:
    """Save final scalers, model-ready CSVs, and modeling preprocessing metadata."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "final_feature_scaler": processed_dir / "final_feature_scaler.joblib",
        "final_target_scaler": processed_dir / "final_target_scaler.joblib",
        "train_model_ready": processed_dir / "train_model_ready.csv",
        "validation_model_ready": processed_dir / "validation_model_ready.csv",
        "test_model_ready": processed_dir / "test_model_ready.csv",
        "metadata_json": processed_dir / "modeling_preprocessing_metadata.json",
    }

    joblib.dump(feature_scaler, paths["final_feature_scaler"])
    joblib.dump(target_scaler, paths["final_target_scaler"])
    train_ready.to_csv(paths["train_model_ready"], index=False)
    val_ready.to_csv(paths["validation_model_ready"], index=False)
    test_ready.to_csv(paths["test_model_ready"], index=False)

    metadata["created_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    paths["metadata_json"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}
