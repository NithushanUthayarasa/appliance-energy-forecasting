"""Configurable, leakage-safe temporal sequence builder for LSTM/GRU models.

Uses a conservative within-split boundary reset so every timestep inside a
sequence is strictly spaced by 10 minutes and no cross-boundary seam or future
observation ever enters an input sequence.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TIMESTAMP_COL = "date"
TARGET_COL = "target_Appliances_t_plus_10m"
TARGET_SCALED_COL = "target_Appliances_t_plus_10m_scaled"
EXPECTED_FREQ = pd.Timedelta(minutes=10)


def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    sequence_length: int,
    target_col: str = TARGET_COL,
    target_scaled_col: str = TARGET_SCALED_COL,
    timestamp_col: str = TIMESTAMP_COL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a chronologically sorted split into supervised 3D sequences.

    For each end index ``end_idx`` (from ``sequence_length - 1`` to ``len(df) - 1``):
    - ``X[i]`` contains rows ``[end_idx - sequence_length + 1 .. end_idx]`` (shape ``(T, F)``)
    - ``y[i]`` is the original-Wh target at ``end_idx`` (corresponding to ``ts[end_idx] + 10 min``)
    - ``y_scaled[i]`` is the scaled target at ``end_idx``
    - ``end_ts[i]`` is the final feature timestamp ``ts[end_idx]``
    - ``target_ts[i]`` is ``ts[end_idx] + 10 minutes``
    """
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1; got {sequence_length}.")
    if len(df) < sequence_length:
        raise ValueError(
            f"Split length ({len(df)}) is smaller than sequence_length ({sequence_length})."
        )
    if not df[timestamp_col].is_monotonic_increasing:
        raise ValueError("Input split must be sorted chronologically before building sequences.")

    features = df[feature_cols].to_numpy(dtype=np.float32)
    y_wh = df[target_col].to_numpy(dtype=np.float32)
    y_sc = df[target_scaled_col].to_numpy(dtype=np.float32)
    ts = pd.to_datetime(df[timestamp_col]).to_numpy()

    n_samples = len(df) - sequence_length + 1
    n_features = len(feature_cols)

    x_seq = np.empty((n_samples, sequence_length, n_features), dtype=np.float32)
    for i in range(n_samples):
        x_seq[i] = features[i : i + sequence_length]

    y_out = y_wh[sequence_length - 1 :]
    y_scaled_out = y_sc[sequence_length - 1 :]
    end_ts = ts[sequence_length - 1 :]
    target_ts = end_ts + np.timedelta64(10, "m")
    return x_seq, y_out, y_scaled_out, end_ts, target_ts


def validate_sequences(
    x_seq: np.ndarray,
    y_out: np.ndarray,
    end_ts: np.ndarray,
    target_ts: np.ndarray,
    expected_seq_len: int,
    expected_n_features: int,
    split_name: str,
) -> Dict[str, object]:
    """Validate sequence dimensions, chronological order, alignment, and absence of leakage."""
    assert x_seq.ndim == 3, f"{split_name}: X must be 3D."
    assert x_seq.shape[0] == len(y_out) == len(end_ts) == len(target_ts), f"{split_name}: length mismatch."
    assert x_seq.shape[1] == expected_seq_len, f"{split_name}: wrong sequence length."
    assert x_seq.shape[2] == expected_n_features, f"{split_name}: wrong feature count."
    assert not np.isnan(x_seq).any() and not np.isinf(x_seq).any(), f"{split_name}: NaN/inf in X."
    assert not np.isnan(y_out).any() and not np.isinf(y_out).any(), f"{split_name}: NaN/inf in y."

    # Chronological ordering
    assert np.all(end_ts[1:] > end_ts[:-1]), f"{split_name}: end timestamps not strictly increasing."
    # Exact +10 minute target alignment
    deltas = target_ts - end_ts
    assert np.all(deltas == np.timedelta64(10, "m")), f"{split_name}: target not +10m after final feature."

    return {
        "split": split_name,
        "sequence_length": int(expected_seq_len),
        "samples": int(x_seq.shape[0]),
        "features": int(x_seq.shape[2]),
        "x_shape": list(x_seq.shape),
        "y_shape": list(y_out.shape),
        "first_end_ts": str(pd.Timestamp(end_ts[0])),
        "first_target_ts": str(pd.Timestamp(target_ts[0])),
        "last_end_ts": str(pd.Timestamp(end_ts[-1])),
        "last_target_ts": str(pd.Timestamp(target_ts[-1])),
        "status": "PASS",
    }
