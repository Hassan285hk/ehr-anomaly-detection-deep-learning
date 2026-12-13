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
    LSTMAutoencoderConfig,
    build_lstm_autoencoder,
    compute_reconstruction_errors,
    load_lstm_artifacts,
    save_lstm_artifacts,
    select_anomaly_threshold,
)


def test_model_architecture_shapes_and_serialization(tmp_path: Path) -> None:
    cfg = LSTMAutoencoderConfig(
        window_size=12,
        n_features=6,
        encoder_units=16,
        latent_dim=8,
        epochs=1,
    )
    model = build_lstm_autoencoder(cfg)
    dummy_x = np.zeros((2, 12, 6), dtype=np.float32)
    out = model(dummy_x, training=False).numpy()
    assert out.shape == (2, 12, 6)

    saved_dir = save_lstm_artifacts(
        model=model,
        threshold=0.25,
        threshold_meta={"method": "unit_test"},
        config=cfg,
        output_dir=tmp_path / "lstm_model",
    )
    loaded_model, loaded_meta = load_lstm_artifacts(saved_dir)
    out2 = loaded_model(dummy_x, training=False).numpy()
    assert out2.shape == (2, 12, 6)
    assert np.allclose(out, out2, atol=1e-5)
    assert loaded_meta["threshold"] == 0.25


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
