"""Evaluation metrics and diagnostic visualizations for EHR anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute standard anomaly detection metrics from ground-truth labels."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    unique_classes = np.unique(y_true)
    has_both_classes = len(unique_classes) == 2

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if y_scores is not None and has_both_classes:
        roc_auc = float(roc_auc_score(y_true, y_scores))
        pr_auc = float(average_precision_score(y_true, y_scores))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "total_samples": int(len(y_true)),
        "positive_samples": int(np.sum(y_true == 1)),
        "negative_samples": int(np.sum(y_true == 0)),
    }


def plot_reconstruction_error_distribution(
    errors: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    output_path: Path,
    title: str = "Reconstruction Error Distribution",
) -> Path:
    """Plot normal vs. anomalous reconstruction error distribution with threshold."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    norm_err = errors[y_true == 0]
    anom_err = errors[y_true == 1]

    if len(norm_err) > 0:
        sns.histplot(
            norm_err, bins=40, kde=True, stat="density",
            color="#2b8cbe", alpha=0.55, label="Normal", ax=ax
        )
    if len(anom_err) > 0:
        sns.histplot(
            anom_err, bins=40, kde=True, stat="density",
            color="#e34a33", alpha=0.55, label="Anomaly", ax=ax
        )

    ax.axvline(
        threshold, color="#111111", linestyle="--", linewidth=2,
        label=f"Threshold = {threshold:.4f}"
    )
    ax.set_title(title)
    ax.set_xlabel("Anomaly Score / Reconstruction Error")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_roc_and_pr_curves(
    model_scores: Dict[str, np.ndarray],
    y_true: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot side-by-side ROC and Precision-Recall curves for model comparison."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_roc, ax_pr = axes

    for name, scores in model_scores.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_val = roc_auc_score(y_true, scores)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_val = average_precision_score(y_true, scores)
        ax_pr.plot(rec, prec, linewidth=2, label=f"{name} (AP = {pr_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title("ROC Curve Comparison")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)

    ax_pr.set_title("Precision-Recall Curve Comparison")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrix_heatmap(
    cm_dict: Dict[str, int],
    output_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a 2x2 confusion matrix heatmap."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mat = np.array(
        [[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]],
        dtype=np.int64,
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Normal", "Pred Anomaly"],
        yticklabels=["True Normal", "True Anomaly"],
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_metrics_report(
    metrics_by_model: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save structured evaluation metrics to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics_by_model, indent=2), encoding="utf-8")
    return out
