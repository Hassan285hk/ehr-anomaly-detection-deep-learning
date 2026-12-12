"""Lightweight unit tests for the Isolation Forest baseline."""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import IsolationForestBaseline, IsolationForestConfig


def test_isolation_forest_fit_predict_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 0.5, size=(60, 12, 6)).astype(np.float32)
    X_val_norm = rng.normal(0.0, 0.5, size=(20, 12, 6)).astype(np.float32)
    X_val_anom = rng.normal(4.0, 0.8, size=(10, 12, 6)).astype(np.float32)

    X_val = np.concatenate([X_val_norm, X_val_anom], axis=0)
    y_val = np.concatenate([np.zeros(20, dtype=int), np.ones(10, dtype=int)])

    cfg = IsolationForestConfig(n_estimators=50, random_seed=42)
    baseline = IsolationForestBaseline(cfg).fit(X_train, X_val, y_val)
    preds, scores = baseline.predict(X_val)

    assert preds.shape == (30,)
    assert scores.shape == (30,)
    assert np.mean(preds[20:]) > np.mean(preds[:20])

    saved = baseline.save(tmp_path / "iforest.joblib")
    loaded = IsolationForestBaseline.load(saved)
    preds2, scores2 = loaded.predict(X_val)
    assert np.array_equal(preds, preds2)
    assert np.allclose(scores, scores2)
