"""Reusable non-deep-learning baseline models for Appliance Energy Prediction.

Trains LinearRegression and RandomForestRegressor strictly on the standardized
35-feature training split, evaluates strictly on the validation split after
inverse-transforming predictions back to Wh, and keeps the test set completely
isolated for final locked evaluation.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

TIMESTAMP_COL = "date"
TARGET_COL = "target_Appliances_t_plus_10m"
TARGET_SCALED_COL = "target_Appliances_t_plus_10m_scaled"
RANDOM_STATE = 42


def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_baseline_data(
    processed_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, Dict[str, object]]:
    """Load training and validation model-ready splits, target scaler, and metadata.

    Intentionally excludes ``test_model_ready.csv`` so baseline development and
    selection cannot touch the reserved test set.
    """
    train_df = pd.read_csv(processed_dir / "train_model_ready.csv", parse_dates=[TIMESTAMP_COL])
    val_df = pd.read_csv(processed_dir / "validation_model_ready.csv", parse_dates=[TIMESTAMP_COL])
    target_scaler = joblib.load(processed_dir / "final_target_scaler.joblib")
    metadata = json.loads((processed_dir / "modeling_preprocessing_metadata.json").read_text(encoding="utf-8"))
    return train_df, val_df, target_scaler, metadata


def prepare_xy(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET_COL,
    target_scaled_col: str = TARGET_SCALED_COL,
    timestamp_col: str = TIMESTAMP_COL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Extract 2D standardized X, 1D scaled y, 1D Wh y, and timestamps."""
    assert len(feature_cols) == 35, f"Expected 35 selected features, got {len(feature_cols)}."
    for forbidden in (timestamp_col, target_col, target_scaled_col):
        assert forbidden not in feature_cols, f"Forbidden column '{forbidden}' in input features!"

    x = df[feature_cols].to_numpy(dtype=np.float64)
    y_scaled = df[target_scaled_col].to_numpy(dtype=np.float64)
    y_wh = df[target_col].to_numpy(dtype=np.float64)
    dates = df[timestamp_col].copy()

    assert not np.isnan(x).any() and not np.isinf(x).any(), "NaN/inf found in X."
    assert not np.isnan(y_scaled).any() and not np.isinf(y_scaled).any(), "NaN/inf found in y_scaled."
    assert not np.isnan(y_wh).any() and not np.isinf(y_wh).any(), "NaN/inf found in y_wh."
    return x, y_scaled, y_wh, dates


def train_linear_regression(
    x_train: np.ndarray,
    y_train_scaled: np.ndarray,
) -> Tuple[LinearRegression, float]:
    """Fit LinearRegression on training data only and return model with elapsed seconds."""
    model = LinearRegression()
    t0 = time.perf_counter()
    model.fit(x_train, y_train_scaled)
    elapsed = time.perf_counter() - t0
    return model, float(elapsed)


def train_random_forest(
    x_train: np.ndarray,
    y_train_scaled: np.ndarray,
    n_estimators: int = 300,
    random_state: int = RANDOM_STATE,
) -> Tuple[RandomForestRegressor, float]:
    """Fit RandomForestRegressor on training data only and return model with elapsed seconds."""
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    model.fit(x_train, y_train_scaled)
    elapsed = time.perf_counter() - t0
    return model, float(elapsed)


def predict_in_wh(
    model: object,
    x: np.ndarray,
    target_scaler: StandardScaler,
) -> np.ndarray:
    """Predict in scaled target space and inverse-transform back into Wh."""
    pred_scaled = model.predict(x)
    pred_wh = target_scaler.inverse_transform(np.asarray(pred_scaled, dtype=np.float64).reshape(-1, 1)).ravel()
    assert not np.isnan(pred_wh).any() and not np.isinf(pred_wh).any(), "NaN/inf in predictions."
    return pred_wh


def calculate_regression_metrics(
    y_true_wh: np.ndarray,
    y_pred_wh: np.ndarray,
) -> Dict[str, float]:
    """Calculate MAE, RMSE, R2, and safe MAPE (Wh units) on non-zero targets."""
    assert len(y_true_wh) == len(y_pred_wh), "Prediction and target length mismatch."
    mae = float(mean_absolute_error(y_true_wh, y_pred_wh))
    rmse = float(np.sqrt(mean_squared_error(y_true_wh, y_pred_wh)))
    r2 = float(r2_score(y_true_wh, y_pred_wh))

    nonzero = y_true_wh != 0
    mape = float(np.mean(np.abs((y_true_wh[nonzero] - y_pred_wh[nonzero]) / y_true_wh[nonzero])) * 100.0)

    assert all(np.isfinite(v) for v in (mae, rmse, r2, mape)), "Non-finite metric detected!"
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 4),
    }


def get_rf_feature_importance(
    rf_model: RandomForestRegressor,
    feature_cols: List[str],
) -> pd.DataFrame:
    """Return ranked feature importance DataFrame from a fitted RandomForestRegressor."""
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": rf_model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    return imp_df[["rank", "feature", "importance"]]


def save_baseline_model(model: object, path: Path) -> Path:
    """Persist a trained model artifact with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def save_baseline_results(
    results_df: pd.DataFrame,
    experiments_dir: Path,
    metadata: Dict[str, object],
    processed_dir: Path,
) -> Dict[str, str]:
    """Save baseline validation results CSV and reproducibility metadata JSON."""
    experiments_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    results_path = experiments_dir / "baseline_results.csv"
    metadata_path = processed_dir / "baseline_model_metadata.json"

    results_df.to_csv(results_path, index=False)
    metadata["executed_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "baseline_results_csv": str(results_path),
        "baseline_metadata_json": str(metadata_path),
    }
