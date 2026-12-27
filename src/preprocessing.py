"""Leakage-safe data preprocessing and chronological splitting utilities.

This module prepares the raw Appliance Energy Prediction time series for
subsequent feature engineering and modeling without modifying the raw CSV.
No engineered features (lags, rolling statistics, calendar transforms, or
interactions) are created here.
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
TARGET_SOURCE_COL = "Appliances"
TARGET_COL = "target_Appliances_t_plus_10m"
EXPECTED_FREQ = pd.Timedelta(minutes=10)
DEFAULT_SPLIT_RATIOS = (0.70, 0.15, 0.15)


def compute_sha256(path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def record_raw_file_info(raw_path: Path) -> Dict[str, object]:
    """Record size and SHA-256 checksum of the read-only raw dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    return {
        "source_filename": raw_path.name,
        "source_size_bytes": int(raw_path.stat().st_size),
        "source_sha256": compute_sha256(raw_path),
    }


def load_raw_dataset(raw_path: Path) -> pd.DataFrame:
    """Load the raw CSV without modifying the file on disk."""
    return pd.read_csv(raw_path)


def parse_and_validate_timestamps(
    df: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
    expected_freq: pd.Timedelta = EXPECTED_FREQ,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Parse timestamps, verify ordering/uniqueness, and check sampling frequency.

    Raises a ValueError if parsing fails, duplicate timestamps exist, or any
    sampling interval differs from ``expected_freq``.
    """
    out = df.copy()
    parsed = pd.to_datetime(out[timestamp_col], errors="coerce")
    unparsed_count = int(parsed.isna().sum())
    if unparsed_count > 0:
        raise ValueError(f"Found {unparsed_count} unparsed timestamp(s) in '{timestamp_col}'.")

    out[timestamp_col] = parsed
    duplicate_ts_count = int(out[timestamp_col].duplicated().sum())
    if duplicate_ts_count > 0:
        raise ValueError(f"Found {duplicate_ts_count} duplicate timestamp(s) in '{timestamp_col}'.")

    is_already_sorted = bool(out[timestamp_col].is_monotonic_increasing)
    if not is_already_sorted:
        out = out.sort_values(timestamp_col).reset_index(drop=True)

    diffs = out[timestamp_col].diff().dropna()
    min_interval = diffs.min()
    max_interval = diffs.max()
    mode_interval = diffs.mode().iloc[0]
    unexpected_gaps = int((diffs != expected_freq).sum())

    expected_grid = pd.date_range(
        start=out[timestamp_col].min(),
        end=out[timestamp_col].max(),
        freq=expected_freq,
    )
    missing_interval_count = int(len(expected_grid) - len(out))

    if unexpected_gaps > 0 or missing_interval_count != 0:
        raise ValueError(
            f"Temporal continuity check failed: {unexpected_gaps} unexpected interval(s), "
            f"{missing_interval_count} missing grid timestamp(s). Resolve explicitly before proceeding."
        )

    summary = {
        "unparsed_count": unparsed_count,
        "duplicate_timestamps": duplicate_ts_count,
        "was_already_sorted": is_already_sorted,
        "start_timestamp": out[timestamp_col].min().isoformat(sep=" "),
        "end_timestamp": out[timestamp_col].max().isoformat(sep=" "),
        "min_interval": str(min_interval),
        "max_interval": str(max_interval),
        "most_common_interval": str(mode_interval),
        "unexpected_intervals": unexpected_gaps,
        "missing_grid_intervals": missing_interval_count,
    }
    return out, summary


def validate_data_quality(
    df: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
    target_source_col: str = TARGET_SOURCE_COL,
) -> Dict[str, object]:
    """Inspect missing values, duplicates, infinities, and target availability."""
    if target_source_col not in df.columns:
        raise ValueError(f"Expected target source column '{target_source_col}' not found.")

    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_by_col.values()))
    duplicate_rows = int(df.duplicated().sum())
    duplicate_timestamps = int(df[timestamp_col].duplicated().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    inf_count = int(np.isinf(df[numeric_cols].to_numpy(dtype=np.float64)).sum())

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values_total": total_missing,
        "missing_values_by_column": missing_by_col,
        "imputation_applied": False,
        "imputation_note": (
            "No missing-value imputation was required because the raw dataset "
            "contains no missing observations."
            if total_missing == 0
            else "Missing values detected; explicit imputation required."
        ),
        "duplicate_rows": duplicate_rows,
        "duplicate_timestamps": duplicate_timestamps,
        "infinite_values_total": inf_count,
        "target_source_missing": int(df[target_source_col].isna().sum()),
    }


def chronological_split(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
    timestamp_col: str = TIMESTAMP_COL,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically sorted DataFrame without shuffling."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")
    if not df[timestamp_col].is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted chronologically before splitting.")

    n = len(df)
    train_end = int(np.floor(n * ratios[0]))
    val_end = train_end + int(np.floor(n * ratios[1]))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def add_one_step_target(
    split_df: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
    target_source_col: str = TARGET_SOURCE_COL,
    target_col: str = TARGET_COL,
    expected_freq: pd.Timedelta = EXPECTED_FREQ,
) -> pd.DataFrame:
    """Create the next-step target (t + 10 min) strictly inside a single split.

    Drops the final row of the split because its next timestamp lies outside
    the split boundary. This prevents train→validation and validation→test
    target leakage.
    """
    out = split_df.copy()
    next_ts = out[timestamp_col].shift(-1)
    step_delta = next_ts - out[timestamp_col]

    # Validate every internal target step equals expected_freq
    valid_deltas = step_delta.iloc[:-1]
    if not (valid_deltas == expected_freq).all():
        raise ValueError("Encountered non-10-minute step while constructing target inside split.")

    out[target_col] = out[target_source_col].shift(-1)
    out = out.iloc[:-1].copy().reset_index(drop=True)
    out[target_col] = out[target_col].astype(np.float64)
    return out


def fit_and_apply_scalers(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET_COL,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    StandardScaler,
    StandardScaler,
]:
    """Fit StandardScaler instances on training data only and transform all splits.

    Returns scaled DataFrames (retaining original timestamp column) along with
    the fitted feature scaler and target scaler so downstream models can choose
    scaled or original Wh targets and inverse-transform predictions.
    """
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    feature_scaler.fit(train_df[feature_cols])
    target_scaler.fit(train_df[[target_col]])

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        scaled = df.copy()
        scaled[feature_cols] = feature_scaler.transform(df[feature_cols])
        scaled[target_col] = target_scaler.transform(df[[target_col]]).ravel()
        return scaled

    return _transform(train_df), _transform(val_df), _transform(test_df), feature_scaler, target_scaler


def validate_splits_and_leakage(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    raw_test: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_scaled: pd.DataFrame,
    val_scaled: pd.DataFrame,
    test_scaled: pd.DataFrame,
    feature_cols: List[str],
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    timestamp_col: str = TIMESTAMP_COL,
    target_source_col: str = TARGET_SOURCE_COL,
    target_col: str = TARGET_COL,
    expected_freq: pd.Timedelta = EXPECTED_FREQ,
) -> Dict[str, object]:
    """Verify chronological order, non-overlap, target boundary safety, and scaling."""
    # 1. Strict chronological separation (before and after target drop)
    assert raw_train[timestamp_col].max() < raw_val[timestamp_col].min(), "Raw train/val overlap!"
    assert raw_val[timestamp_col].max() < raw_test[timestamp_col].min(), "Raw val/test overlap!"
    assert train_df[timestamp_col].max() < val_df[timestamp_col].min(), "Train/val overlap!"
    assert val_df[timestamp_col].max() < test_df[timestamp_col].min(), "Val/test overlap!"

    # 2. Target boundary safety: each split's last target equals its own raw final row
    #    and never uses the first row of the subsequent split.
    assert np.isclose(
        train_df[target_col].iloc[-1],
        raw_train[target_source_col].iloc[-1],
    ), "Train boundary target mismatch!"
    assert train_df[timestamp_col].iloc[-1] + expected_freq == raw_train[timestamp_col].iloc[-1]
    assert train_df[timestamp_col].iloc[-1] + expected_freq < raw_val[timestamp_col].iloc[0]

    assert np.isclose(
        val_df[target_col].iloc[-1],
        raw_val[target_source_col].iloc[-1],
    ), "Validation boundary target mismatch!"
    assert val_df[timestamp_col].iloc[-1] + expected_freq == raw_val[timestamp_col].iloc[-1]
    assert val_df[timestamp_col].iloc[-1] + expected_freq < raw_test[timestamp_col].iloc[0]

    assert np.isclose(
        test_df[target_col].iloc[-1],
        raw_test[target_source_col].iloc[-1],
    ), "Test boundary target mismatch!"

    # 3. Verify no NaNs introduced in unscaled or scaled splits
    for name, frame in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df),
        ("train_scaled", train_scaled),
        ("validation_scaled", val_scaled),
        ("test_scaled", test_scaled),
    ]:
        assert int(frame.isna().sum().sum()) == 0, f"Unexpected NaNs found in {name}!"

    # 4. Verify training-only scaler fit matches training split statistics
    train_means = train_df[feature_cols].mean().to_numpy(dtype=np.float64)
    train_target_mean = float(train_df[target_col].mean())
    assert np.allclose(feature_scaler.mean_, train_means, atol=1e-9), "Feature scaler not fit on train only!"
    assert np.isclose(feature_scaler.n_samples_seen_, len(train_df)), "Unexpected feature scaler sample count!"
    assert np.isclose(target_scaler.mean_[0], train_target_mean, atol=1e-9), "Target scaler not fit on train only!"
    assert np.isclose(target_scaler.n_samples_seen_, len(train_df)), "Unexpected target scaler sample count!"

    # 5. Verify inverse transform recovers exact original target values
    recovered_val = target_scaler.inverse_transform(val_scaled[[target_col]]).ravel()
    assert np.allclose(recovered_val, val_df[target_col].to_numpy(), atol=1e-9), "Target inverse transform mismatch!"

    return {
        "chronological_no_overlap": True,
        "target_boundary_leakage_free": True,
        "zero_unexpected_nans": True,
        "scaler_fit_on_training_only": True,
        "target_inverse_transform_verified": True,
        "overall_status": "PASS",
    }


def save_processed_artifacts(
    processed_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    metadata: Dict[str, object],
) -> Dict[str, str]:
    """Save unscaled split CSVs, fitted scalers, and JSON metadata."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train_csv": processed_dir / "train_preprocessed.csv",
        "validation_csv": processed_dir / "validation_preprocessed.csv",
        "test_csv": processed_dir / "test_preprocessed.csv",
        "feature_scaler": processed_dir / "feature_scaler.joblib",
        "target_scaler": processed_dir / "target_scaler.joblib",
        "metadata_json": processed_dir / "preprocessing_metadata.json",
    }

    train_df.to_csv(paths["train_csv"], index=False)
    val_df.to_csv(paths["validation_csv"], index=False)
    test_df.to_csv(paths["test_csv"], index=False)
    joblib.dump(feature_scaler, paths["feature_scaler"])
    joblib.dump(target_scaler, paths["target_scaler"])

    metadata["processed_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    paths["metadata_json"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {k: str(v) for k, v in paths.items()}
