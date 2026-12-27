"""Leakage-safe feature engineering and feature-selection utilities.

Generates time-based, cyclical, lagged target, shifted rolling, temperature-
humidity interaction, and indoor-outdoor domain features on the physical-unit
preprocessed datasets without modifying the raw CSV or existing scalers.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

TIMESTAMP_COL = "date"
TARGET_SOURCE_COL = "Appliances"
TARGET_COL = "target_Appliances_t_plus_10m"
LAG_STEPS = [1, 3, 6, 12, 18, 36, 72, 144, 1008]
ROLLING_WINDOWS = [6, 18]
RANDOM_STATE = 42


def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_preprocessed_data(
    processed_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the unscaled chronological preprocessed train, validation, and test splits."""
    train_df = pd.read_csv(processed_dir / "train_preprocessed.csv", parse_dates=[TIMESTAMP_COL])
    val_df = pd.read_csv(processed_dir / "validation_preprocessed.csv", parse_dates=[TIMESTAMP_COL])
    test_df = pd.read_csv(processed_dir / "test_preprocessed.csv", parse_dates=[TIMESTAMP_COL])
    return train_df, val_df, test_df


def create_time_features(
    df: pd.DataFrame,
    timestamp_col: str = TIMESTAMP_COL,
) -> Tuple[pd.DataFrame, List[str]]:
    """Derive calendar and cyclical time encodings from the timestamp column."""
    out = df.copy()
    ts = out[timestamp_col]

    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["day_of_week"] = ts.dt.day_of_week  # 0=Monday .. 6=Sunday
    out["day_of_month"] = ts.dt.day
    out["month"] = ts.dt.month
    out["week_of_year"] = ts.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["seconds_since_midnight"] = (
        ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second
    )

    # Cyclical encodings preserve periodic adjacency (e.g., 23:50 close to 00:00)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["seconds_since_midnight"] / 86400.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["seconds_since_midnight"] / 86400.0)
    out["day_of_week_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["day_of_week_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)

    created = [
        "hour",
        "minute",
        "day_of_week",
        "day_of_month",
        "month",
        "week_of_year",
        "is_weekend",
        "seconds_since_midnight",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
    ]
    return out, created


def create_lag_features(
    history_series: pd.Series,
    lags: List[int] = LAG_STEPS,
    prefix: str = TARGET_SOURCE_COL,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly historical target lag features on a continuous datetime-indexed Series."""
    lag_df = pd.DataFrame(index=history_series.index)
    created: List[str] = []
    for lag in lags:
        if lag < 1:
            raise ValueError(f"Lag must be >= 1 to prevent leakage; got {lag}.")
        col_name = f"{prefix}_lag_{lag}"
        lag_df[col_name] = history_series.shift(lag)
        created.append(col_name)
    return lag_df, created


def create_rolling_features(
    history_series: pd.Series,
    windows: List[int] = ROLLING_WINDOWS,
    prefix: str = TARGET_SOURCE_COL,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly historical shifted rolling mean and std features.

    Uses ``shift(1)`` before rolling so the observation at timestamp ``t``
    is excluded from its own rolling summary.
    """
    shifted = history_series.shift(1)
    roll_df = pd.DataFrame(index=history_series.index)
    created: List[str] = []
    for window in windows:
        if window < 2:
            raise ValueError(f"Rolling window must be >= 2; got {window}.")
        mean_col = f"{prefix}_rolling_mean_{window}"
        std_col = f"{prefix}_rolling_std_{window}"
        roll_df[mean_col] = shifted.rolling(window=window, min_periods=window).mean()
        roll_df[std_col] = shifted.rolling(window=window, min_periods=window).std()
        created.extend([mean_col, std_col])
    return roll_df, created


def create_interaction_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create temperature x relative-humidity interaction features."""
    out = df.copy()
    created: List[str] = []
    for i in range(1, 10):
        t_col = f"T{i}"
        rh_col = f"RH_{i}"
        inter_col = f"T{i}_x_RH{i}"
        out[inter_col] = out[t_col] * out[rh_col]
        created.append(inter_col)

    out["T_out_x_RH_out"] = out["T_out"] * out["RH_out"]
    created.append("T_out_x_RH_out")
    return out, created


def create_domain_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create physically meaningful indoor-minus-outdoor temperature differences."""
    out = df.copy()
    created: List[str] = []
    for i in range(1, 10):
        diff_col = f"T{i}_minus_T_out"
        out[diff_col] = out[f"T{i}"] - out["T_out"]
        created.append(diff_col)
    return out, created


def build_candidate_feature_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    raw_history_path: Path,
    timestamp_col: str = TIMESTAMP_COL,
    target_source_col: str = TARGET_SOURCE_COL,
    lags: List[int] = LAG_STEPS,
    windows: List[int] = ROLLING_WINDOWS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    """Construct all candidate features safely across chronological splits.

    Target lags and shifted rolling statistics are computed on the continuous
    read-only 10-minute ``Appliances`` history (strictly values <= t - 10 min)
    and aligned to each split by exact timestamp. This preserves exact lag
    spacing at validation/test boundaries without leaking any future values or
    altering the independently constructed split targets.
    """
    raw_hist = pd.read_csv(raw_history_path, usecols=[timestamp_col, target_source_col])
    raw_hist[timestamp_col] = pd.to_datetime(raw_hist[timestamp_col])
    raw_hist = raw_hist.sort_values(timestamp_col).drop_duplicates(subset=[timestamp_col])
    appliances_series = raw_hist.set_index(timestamp_col)[target_source_col].astype(np.float64)

    lag_df, lag_cols = create_lag_features(appliances_series, lags=lags, prefix=target_source_col)
    roll_df, roll_cols = create_rolling_features(appliances_series, windows=windows, prefix=target_source_col)
    hist_features = pd.concat([lag_df, roll_df], axis=1).reset_index()

    base_cols = [c for c in train_df.columns if c not in (timestamp_col, TARGET_COL)]

    def _enrich(split_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
        out, time_cols = create_time_features(split_df, timestamp_col=timestamp_col)
        out = out.merge(hist_features, on=timestamp_col, how="left", validate="one_to_one")
        out, inter_cols = create_interaction_features(out)
        out, domain_cols = create_domain_features(out)
        return out, time_cols, inter_cols, domain_cols

    train_fe, time_cols, inter_cols, domain_cols = _enrich(train_df)
    val_fe, _, _, _ = _enrich(val_df)
    test_fe, _, _, _ = _enrich(test_df)

    feature_groups = {
        "base": base_cols,
        "time": time_cols,
        "lag": lag_cols,
        "rolling": roll_cols,
        "interaction": inter_cols,
        "domain": domain_cols,
    }
    return train_fe, val_fe, test_fe, feature_groups


def compute_training_correlations(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Compute Pearson correlations with the target using training data only."""
    corrs = train_df[feature_cols].corrwith(train_df[target_col])
    result = pd.DataFrame({"feature": corrs.index, "pearson_r": corrs.values})
    result["abs_pearson_r"] = result["pearson_r"].abs()
    return result.sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)


def compute_rf_feature_importance(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET_COL,
    n_estimators: int = 200,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Fit a controlled RandomForestRegressor on training data only to rank features."""
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(train_df[feature_cols], train_df[target_col])
    result = pd.DataFrame({
        "feature": feature_cols,
        "rf_importance": rf.feature_importances_,
    })
    return result.sort_values("rf_importance", ascending=False).reset_index(drop=True)


def evaluate_feature_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ablation_sets: Dict[str, List[str]],
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Evaluate feature groups on validation data using Ridge-free LinearRegression.

    Scalers are fitted strictly on ``train_df`` for each feature subset.
    """
    rows = []
    y_train = train_df[target_col].to_numpy(dtype=np.float64)
    y_val = val_df[target_col].to_numpy(dtype=np.float64)

    for group_name, cols in ablation_sets.items():
        scaler = StandardScaler()
        x_train = scaler.fit_transform(train_df[cols])
        x_val = scaler.transform(val_df[cols])

        model = LinearRegression()
        model.fit(x_train, y_train)
        preds = model.predict(x_val)

        mae = float(mean_absolute_error(y_val, preds))
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        r2 = float(r2_score(y_val, preds))

        rows.append({
            "feature_group": group_name,
            "num_features": len(cols),
            "validation_MAE": round(mae, 4),
            "validation_RMSE": round(rmse, 4),
            "validation_R2": round(r2, 4),
        })
    return pd.DataFrame(rows)


def validate_feature_leakage(
    train_fe: pd.DataFrame,
    val_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    selected_features: List[str],
    raw_history_path: Path,
    timestamp_col: str = TIMESTAMP_COL,
    target_source_col: str = TARGET_SOURCE_COL,
    target_col: str = TARGET_COL,
    check_lags: Tuple[int, ...] = (1, 6, 144, 1008),
) -> Dict[str, object]:
    """Validate temporal safety, split separation, lag accuracy, rolling safety, and NaNs."""
    assert train_fe[timestamp_col].max() < val_fe[timestamp_col].min(), "Train/val overlap!"
    assert val_fe[timestamp_col].max() < test_fe[timestamp_col].min(), "Val/test overlap!"
    assert TARGET_COL not in selected_features, "Target column leaked into selected features!"

    for name, frame in [("train", train_fe), ("validation", val_fe), ("test", test_fe)]:
        assert frame[timestamp_col].is_monotonic_increasing, f"{name} not sorted chronologically!"
        assert frame[timestamp_col].is_unique, f"{name} has duplicate timestamps!"
        assert int(frame[selected_features + [target_col]].isna().sum().sum()) == 0, f"NaNs in {name}!"

    # Verify exact historical lag values & shifted rolling mean against raw read-only timeline
    raw_hist = pd.read_csv(raw_history_path, usecols=[timestamp_col, target_source_col])
    raw_hist[timestamp_col] = pd.to_datetime(raw_hist[timestamp_col])
    raw_series = raw_hist.set_index(timestamp_col)[target_source_col].astype(np.float64)

    for lag in check_lags:
        col = f"{target_source_col}_lag_{lag}"
        if col in train_fe.columns:
            expected_ts = val_fe[timestamp_col] - pd.Timedelta(minutes=10 * lag)
            expected_vals = raw_series.loc[expected_ts].to_numpy()
            assert np.allclose(val_fe[col].to_numpy(), expected_vals, atol=1e-9), f"{col} mismatch!"

    # Verify 6-step rolling mean excludes t and uses [t-60m .. t-10m]
    if "Appliances_rolling_mean_6" in val_fe.columns:
        sample_ts = val_fe[timestamp_col].iloc[0]
        window_vals = [
            raw_series.loc[sample_ts - pd.Timedelta(minutes=10 * k)]
            for k in range(1, 7)
        ]
        assert np.isclose(val_fe["Appliances_rolling_mean_6"].iloc[0], np.mean(window_vals), atol=1e-9), (
            "Rolling mean 6 does not match shifted historical window!"
        )

    return {
        "chronological_order_preserved": True,
        "timestamps_unique": True,
        "no_split_overlap": True,
        "no_future_target_leakage": True,
        "no_future_rolling_leakage": True,
        "exact_lag_alignment_verified": True,
        "zero_nans_in_selected_features": True,
        "overall_status": "PASS",
    }


def save_feature_artifacts(
    processed_dir: Path,
    train_fe: pd.DataFrame,
    val_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    selected_features: List[str],
    ablation_df: pd.DataFrame,
    experiments_dir: Path,
    metadata: Dict[str, object],
    timestamp_col: str = TIMESTAMP_COL,
    target_col: str = TARGET_COL,
) -> Dict[str, str]:
    """Save final feature CSVs, ablation results CSV, and feature metadata JSON."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [timestamp_col] + selected_features + [target_col]
    paths = {
        "train_features_csv": processed_dir / "train_features.csv",
        "validation_features_csv": processed_dir / "validation_features.csv",
        "test_features_csv": processed_dir / "test_features.csv",
        "feature_ablation_csv": experiments_dir / "feature_ablation_results.csv",
        "feature_metadata_json": processed_dir / "feature_metadata.json",
    }

    train_fe[keep_cols].to_csv(paths["train_features_csv"], index=False)
    val_fe[keep_cols].to_csv(paths["validation_features_csv"], index=False)
    test_fe[keep_cols].to_csv(paths["test_features_csv"], index=False)
    ablation_df.to_csv(paths["feature_ablation_csv"], index=False)

    metadata["created_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    paths["feature_metadata_json"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {k: str(v) for k, v in paths.items()}
