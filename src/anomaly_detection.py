"""Unified anomaly scoring, thresholding, and clinical-review alert flagging."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.lstm_autoencoder import (
    compute_reconstruction_errors,
    select_anomaly_threshold,
)


def score_sequences_with_threshold(
    X_true: np.ndarray,
    X_pred: np.ndarray,
    threshold: float,
    metric: str = "mae",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute reconstruction-error anomaly scores and binary alert flags."""
    scores = compute_reconstruction_errors(X_true, X_pred, metric=metric)
    flags = (scores >= float(threshold)).astype(np.int64)
    return scores, flags


def calibrate_threshold_from_validation(
    X_val: np.ndarray,
    X_val_pred: np.ndarray,
    y_val: np.ndarray | None = None,
    metric: str = "mae",
    method: str = "f1_optimal",
    percentile: float = 95.0,
) -> Tuple[float, Dict[str, Any], np.ndarray]:
    """Compute validation reconstruction errors and calibrate the anomaly threshold."""
    val_errors = compute_reconstruction_errors(X_val, X_val_pred, metric=metric)
    threshold, thr_meta = select_anomaly_threshold(
        val_errors=val_errors,
        y_val=y_val,
        method=method,
        percentile=percentile,
    )
    return threshold, thr_meta, val_errors


def build_alert_table(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    y_true: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach anomaly scores, threshold, and clinical-review flags to sequence metadata."""
    out = meta_df.copy().reset_index(drop=True)
    out["anomaly_score"] = np.round(np.asarray(scores, dtype=np.float64), 6)
    out["threshold"] = float(threshold)
    out["predicted_anomaly"] = (out["anomaly_score"] >= float(threshold)).astype(np.int64)
    out["clinical_note"] = np.where(
        out["predicted_anomaly"] == 1,
        "Flagged for human clinical review (not a diagnosis)",
        "Within learned baseline",
    )
    if y_true is not None:
        out["true_anomaly"] = np.asarray(y_true, dtype=np.int64)
    return out
