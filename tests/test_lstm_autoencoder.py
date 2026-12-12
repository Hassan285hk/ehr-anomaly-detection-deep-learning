"""Lightweight unit tests for reconstruction error and threshold selection.

Note: Does NOT run deep learning training locally (per hardware policy).
"""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lstm_autoencoder import (
    compute_reconstruction_errors,
    select_anomaly_threshold,
)


def test_reconstruction_error_metrics() -> None:
    x_true = np.zeros((4, 10, 6), dtype=np.float32)
    x_pred = np.ones((4, 10, 6), dtype=np.float32) * 2.0

    mae = compute_reconstruction_errors(x_true, x_pred, metric="mae")
    mse = compute_reconstruction_errors(x_true, x_pred, metric="mse")

    assert mae.shape == (4,)
    assert np.allclose(mae, 2.0)
    assert np.allclose(mse, 4.0)


def test_threshold_selection_f1_and_percentile() -> None:
    normal_err = np.linspace(0.05, 0.25, 40)
    anom_err = np.linspace(0.60, 1.20, 20)
    errors = np.concatenate([normal_err, anom_err])
    labels = np.concatenate([np.zeros(40, dtype=int), np.ones(20, dtype=int)])

    thr_f1, meta_f1 = select_anomaly_threshold(errors, labels, method="f1_optimal")
    assert 0.25 <= thr_f1 <= 0.65
    assert meta_f1["method"] == "f1_optimal"
    assert meta_f1["val_f1"] > 0.95

    thr_pct, meta_pct = select_anomaly_threshold(
        errors, labels, method="percentile", percentile=95.0
    )
    assert 0.20 <= thr_pct <= 0.26
    assert meta_pct["method"] == "percentile"
