"""Unit tests for evaluation metrics, plots, and inference summarization."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    compute_classification_metrics,
    plot_confusion_matrix_heatmap,
    plot_reconstruction_error_distribution,
    plot_roc_and_pr_curves,
    save_metrics_report,
)
from src.inference import summarize_patient_alerts


def test_metrics_and_plots(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_scores = np.array([0.1, 0.15, 0.2, 0.45, 0.55, 0.7, 0.85, 0.95])
    y_pred = (y_scores >= 0.5).astype(int)

    metrics = compute_classification_metrics(y_true, y_pred, y_scores)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0

    p1 = plot_reconstruction_error_distribution(
        y_scores, y_true, 0.5, tmp_path / "err_dist.png"
    )
    p2 = plot_roc_and_pr_curves(
        {"LSTM_AE": y_scores, "IForest": y_scores * 0.9},
        y_true,
        tmp_path / "roc_pr.png",
    )
    p3 = plot_confusion_matrix_heatmap(
        metrics["confusion_matrix"], tmp_path / "cm.png"
    )
    p4 = save_metrics_report({"LSTM_AE": metrics}, tmp_path / "metrics.json")

    assert p1.exists() and p2.exists() and p3.exists() and p4.exists()


def test_patient_alert_summary() -> None:
    seq_df = pd.DataFrame(
        {
            "patient_id": ["P1", "P1", "P2", "P2"],
            "anomaly_score": [0.1, 0.8, 0.12, 0.14],
            "predicted_anomaly": [0, 1, 0, 0],
        }
    )
    summary = summarize_patient_alerts(seq_df)
    assert len(summary) == 2
    assert summary.iloc[0]["patient_id"] == "P1"
    assert summary.iloc[0]["review_status"] == "Requires Clinical Review"
    assert summary.iloc[1]["review_status"] == "Normal"
