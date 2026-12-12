"""Batch and patient-level inference utilities using exported model artifacts."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import VITAL_FEATURES
from src.lstm_autoencoder import compute_reconstruction_errors
from src.preprocessing import clean_ehr_dataframe, create_patient_sequences


def run_lstm_inference(
    df: pd.DataFrame,
    model: Any,
    scaler: Any,
    train_medians: Dict[str, float],
    threshold: float,
    window_size: int = 24,
    step_size: int = 1,
    feature_cols: List[str] | None = None,
    error_metric: str = "mae",
) -> pd.DataFrame:
    """Run inference on an EHR DataFrame without retraining or refitting."""
    features = feature_cols or VITAL_FEATURES
    cleaned, _ = clean_ehr_dataframe(df, features)

    for col, med in train_medians.items():
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(med)

    cleaned[features] = scaler.transform(cleaned[features].to_numpy(dtype=np.float64))

    X_seq, y_seq, meta_df = create_patient_sequences(
        cleaned,
        feature_cols=features,
        window_size=window_size,
        step_size=step_size,
    )
    if len(X_seq) == 0:
        return meta_df.assign(
            anomaly_score=pd.Series(dtype=float),
            threshold=pd.Series(dtype=float),
            predicted_anomaly=pd.Series(dtype=int),
        )

    X_pred = model.predict(X_seq, verbose=0)
    errors = compute_reconstruction_errors(X_seq, X_pred, metric=error_metric)

    results = meta_df.copy()
    results["anomaly_score"] = np.round(errors, 6)
    results["threshold"] = float(threshold)
    results["predicted_anomaly"] = (errors >= threshold).astype(np.int64)
    if "is_anomaly" in df.columns:
        results["true_anomaly"] = y_seq
    return results


def summarize_patient_alerts(seq_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate window-level anomaly predictions into a per-patient summary."""
    if seq_results.empty:
        return pd.DataFrame(
            columns=[
                "patient_id",
                "total_windows",
                "flagged_windows",
                "anomaly_pct",
                "max_score",
                "mean_score",
                "review_status",
            ]
        )

    summary = (
        seq_results.groupby("patient_id", as_index=False)
        .agg(
            total_windows=("predicted_anomaly", "count"),
            flagged_windows=("predicted_anomaly", "sum"),
            max_score=("anomaly_score", "max"),
            mean_score=("anomaly_score", "mean"),
        )
    )
    summary["anomaly_pct"] = (
        100.0 * summary["flagged_windows"] / summary["total_windows"]
    ).round(2)
    summary["review_status"] = np.where(
        summary["flagged_windows"] > 0, "Requires Clinical Review", "Normal"
    )
    return summary.sort_values(
        ["flagged_windows", "max_score"], ascending=[False, False]
    ).reset_index(drop=True)
