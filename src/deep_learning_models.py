"""Reusable deep-learning sequence models for Appliance Energy Prediction.

Provides deterministic seeding, LSTM model construction, chronological training
with EarlyStopping and ReduceLROnPlateau callbacks, and physical-unit (Wh)
evaluation helpers. Designed for extension to GRU and hybrid architectures
without duplicating training or evaluation logic.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

TIMESTAMP_COL = "date"
TARGET_COL = "target_Appliances_t_plus_10m"
TARGET_SCALED_COL = "target_Appliances_t_plus_10m_scaled"
SEED = 42


def compute_sha256(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def set_reproducible_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_training_and_validation_data(
    processed_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, StandardScaler, Dict[str, object]]:
    """Load training and validation model-ready splits, scalers, and metadata.

    Intentionally excludes ``test_model_ready.csv`` so deep-learning
    development and sequence-length selection never touch the test set.
    """
    train_df = pd.read_csv(processed_dir / "train_model_ready.csv", parse_dates=[TIMESTAMP_COL])
    val_df = pd.read_csv(processed_dir / "validation_model_ready.csv", parse_dates=[TIMESTAMP_COL])
    feature_scaler = joblib.load(processed_dir / "final_feature_scaler.joblib")
    target_scaler = joblib.load(processed_dir / "final_target_scaler.joblib")
    metadata = json.loads((processed_dir / "modeling_preprocessing_metadata.json").read_text(encoding="utf-8"))
    return train_df, val_df, feature_scaler, target_scaler, metadata


def build_lstm_model(
    sequence_length: int,
    n_features: int,
    lstm_units: int = 64,
    dropout_rate: float = 0.20,
    dense_units: int = 32,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build the baseline LSTM forecasting model."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(sequence_length, n_features)),
            keras.layers.LSTM(lstm_units),
            keras.layers.Dropout(dropout_rate),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1),
        ],
        name=f"lstm_L{sequence_length}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    return model


def build_gru_model(
    sequence_length: int,
    n_features: int,
    gru_units: int = 64,
    dropout_rate: float = 0.20,
    dense_units: int = 32,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build the baseline GRU forecasting model matching LSTM capacity."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(sequence_length, n_features)),
            keras.layers.GRU(gru_units),
            keras.layers.Dropout(dropout_rate),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1),
        ],
        name=f"gru_L{sequence_length}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    return model


def build_cnn_lstm_model(
    sequence_length: int,
    n_features: int,
    filters: int = 32,
    kernel_size: int = 3,
    pool_size: int = 2,
    lstm_units: int = 64,
    dropout_rate: float = 0.20,
    dense_units: int = 32,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build the hybrid CNN-LSTM forecasting model."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(sequence_length, n_features)),
            keras.layers.Conv1D(
                filters=filters,
                kernel_size=kernel_size,
                activation="relu",
                padding="same",
            ),
            keras.layers.MaxPooling1D(pool_size=pool_size),
            keras.layers.LSTM(lstm_units),
            keras.layers.Dropout(dropout_rate),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(1),
        ],
        name=f"cnn_lstm_L{sequence_length}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    return model


def train_sequence_model(
    model: keras.Model,
    x_train: np.ndarray,
    y_train_scaled: np.ndarray,
    x_val: np.ndarray,
    y_val_scaled: np.ndarray,
    batch_size: int = 64,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    lr_patience: int = 5,
    lr_factor: float = 0.5,
    min_lr: float = 1e-6,
    verbose: int = 0,
) -> Tuple[keras.callbacks.History, float, int]:
    """Train a sequence model chronologically (``shuffle=False``)."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        x_train,
        y_train_scaled,
        validation_data=(x_val, y_val_scaled),
        epochs=max_epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed = time.perf_counter() - t0
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return history, float(elapsed), best_epoch


def predict_in_wh(
    model: keras.Model,
    x_seq: np.ndarray,
    target_scaler: StandardScaler,
    batch_size: int = 128,
) -> np.ndarray:
    """Generate standardized predictions and inverse-transform back into Wh."""
    pred_scaled = model.predict(x_seq, batch_size=batch_size, verbose=0).ravel()
    pred_wh = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    assert not np.isnan(pred_wh).any() and not np.isinf(pred_wh).any(), "NaN/inf in predictions!"
    return pred_wh


def calculate_metrics_wh(
    y_true_wh: np.ndarray,
    y_pred_wh: np.ndarray,
) -> Dict[str, float]:
    """Calculate MAE, RMSE, R2, and safe MAPE (Wh units)."""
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


def save_dl_metadata(metadata: Dict[str, object], path: Path) -> Path:
    """Write reproducibility metadata JSON with UTC timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata["executed_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path
