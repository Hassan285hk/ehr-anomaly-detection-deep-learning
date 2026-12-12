"""Isolation Forest baseline for multivariate EHR sequence anomaly detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src.lstm_autoencoder import select_anomaly_threshold


@dataclass(frozen=True)
class IsolationForestConfig:
    """Configuration for the Isolation Forest baseline."""

    n_estimators: int = 200
    contamination: str | float = "auto"
    max_samples: str | int = "auto"
    random_seed: int = 42
    threshold_method: str = "f1_optimal"
    normal_percentile: float = 95.0


def extract_sequence_summary_features(X: np.ndarray) -> np.ndarray:
    """Convert (N, T, F) sequences into tabular summary features per sequence.

    Extracts mean, std, min, max, and net change (last - first) for each vital sign.
    """
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, F), got shape {X.shape}")
    mean_f = np.mean(X, axis=1)
    std_f = np.std(X, axis=1)
    min_f = np.min(X, axis=1)
    max_f = np.max(X, axis=1)
    delta_f = X[:, -1, :] - X[:, 0, :]
    return np.hstack([mean_f, std_f, min_f, max_f, delta_f])


class IsolationForestBaseline:
    """Wrapper around scikit-learn IsolationForest with consistent thresholding."""

    def __init__(self, config: Optional[IsolationForestConfig] = None) -> None:
        self.config = config or IsolationForestConfig()
        self.model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            random_state=self.config.random_seed,
            n_jobs=-1,
        )
        self.threshold: Optional[float] = None
        self.threshold_meta: Dict[str, Any] = {}

    def fit(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "IsolationForestBaseline":
        """Fit Isolation Forest on normal training sequences and tune threshold."""
        train_feats = extract_sequence_summary_features(X_train)
        self.model.fit(train_feats)

        if X_val is not None:
            val_scores = self.score_samples(X_val)
            self.threshold, self.threshold_meta = select_anomaly_threshold(
                val_errors=val_scores,
                y_val=y_val,
                method=self.config.threshold_method,
                percentile=self.config.normal_percentile,
            )
        else:
            train_scores = self.score_samples(X_train)
            self.threshold = float(
                np.percentile(train_scores, self.config.normal_percentile)
            )
            self.threshold_meta = {
                "method": "percentile",
                "percentile": float(self.config.normal_percentile),
            }
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return continuous anomaly scores (higher = more anomalous)."""
        feats = extract_sequence_summary_features(X)
        return -self.model.decision_function(feats)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return binary predictions (0/1) and continuous anomaly scores."""
        if self.threshold is None:
            raise RuntimeError("Model threshold is not set. Call fit() first.")
        scores = self.score_samples(X)
        preds = (scores >= self.threshold).astype(np.int64)
        return preds, scores

    def save(self, output_path: Path) -> Path:
        """Persist fitted baseline model and threshold."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "threshold": self.threshold,
                "threshold_meta": self.threshold_meta,
                "config": asdict(self.config),
            },
            out,
        )
        return out

    @classmethod
    def load(cls, model_path: Path) -> "IsolationForestBaseline":
        """Load saved Isolation Forest baseline."""
        bundle = joblib.load(model_path)
        cfg = IsolationForestConfig(**bundle["config"])
        obj = cls(cfg)
        obj.model = bundle["model"]
        obj.threshold = bundle["threshold"]
        obj.threshold_meta = bundle["threshold_meta"]
        return obj
