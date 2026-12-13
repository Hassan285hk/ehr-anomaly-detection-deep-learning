"""Automated tests for unified anomaly scoring, thresholding, and alert tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (
    build_alert_table,
    calibrate_threshold_from_validation,
    score_sequences_with_threshold,
)


def test_scoring_calibration_and_alert_table() -> None:
    rng = np.random.default_rng(11)
    X_val_true = np.zeros((30, 8, 6), dtype=np.float32)
    X_val_pred = np.zeros((30, 8, 6), dtype=np.float32)
    # First 20 normal (small error), last 10 anomalous (large error)
    X_val_pred[:20] = rng.normal(0.0, 0.05, size=(20, 8, 6)).astype(np.float32)
    X_val_pred[20:] = rng.normal(0.8, 0.05, size=(10, 8, 6)).astype(np.float32)
    y_val = np.concatenate([np.zeros(20, dtype=int), np.ones(10, dtype=int)])

    thr, meta, val_errors = calibrate_threshold_from_validation(
        X_val_true, X_val_pred, y_val, metric="mae", method="f1_optimal"
    )
    assert meta["method"] == "f1_optimal"
    assert len(val_errors) == 30

    scores, flags = score_sequences_with_threshold(X_val_true, X_val_pred, thr)
    assert np.array_equal(flags, y_val)

    meta_df = pd.DataFrame(
        {
            "patient_id": [f"SYN_P{i:04d}" for i in range(30)],
            "start_timestamp": pd.date_range("2026-01-01", periods=30, freq="h"),
            "end_timestamp": pd.date_range("2026-01-01 07:00", periods=30, freq="h"),
            "anomaly_type": ["normal"] * 20 + ["tachycardia_hypoxia"] * 10,
        }
    )
    alerts = build_alert_table(meta_df, scores, thr, y_true=y_val)
    assert "clinical_note" in alerts.columns
    assert int(alerts["predicted_anomaly"].sum()) == 10
