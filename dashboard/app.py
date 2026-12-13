"""Streamlit Healthcare EHR Anomaly Detection Dashboard.

Loads exported Colab artifacts (model, scaler, threshold, metrics, or pre-scored
inference CSVs). Never trains deep learning models inside the dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import VITAL_FEATURES
from src.inference import run_lstm_inference, summarize_patient_alerts


st.set_page_config(
    page_title="EHR Anomaly Detection Dashboard",
    page_icon="🩺",
    layout="wide",
)

st.title("EHR Time-Series Anomaly Detection Dashboard")
st.warning(
    "**Research Prototype Disclaimer:** Inspired by Bhanja et al. (2026), "
    "*Intelligence-Based Medicine* (DOI: `10.1016/j.ibmed.2026.100349`). "
    "Anomaly alerts require human clinical review and are **not** medical diagnoses."
)


@st.cache_resource
def load_exported_model_bundle(bundle_dir_str: str):
    """Load exported Keras model, metadata, and preprocessing bundle."""
    from src.lstm_autoencoder import load_lstm_artifacts

    b_dir = Path(bundle_dir_str)
    model, meta = load_lstm_artifacts(b_dir)
    prep = joblib.load(b_dir / "preprocessing_bundle.joblib")
    metrics_path = b_dir / "metrics_summary.json"
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else None
    )
    return model, meta, prep, metrics


with st.sidebar:
    st.header("Artifact Configuration")
    bundle_dir_input = st.text_input(
        "Exported Bundle Directory",
        value=str(PROJECT_ROOT / "outputs" / "exported_bundle"),
        help="Folder downloaded/unzipped from Google Drive (Notebook 05).",
    )
    bundle_path = Path(bundle_dir_input)
    uploaded_vitals = st.file_uploader(
        "Upload Patient Vitals CSV (optional)", type=["csv"]
    )
    uploaded_results = st.file_uploader(
        "Or Upload Pre-scored Inference CSV", type=["csv"]
    )

seq_results: pd.DataFrame | None = None
vitals_df: pd.DataFrame | None = None
metrics_data: dict | None = None
active_threshold: float = 0.0

if uploaded_results is not None:
    seq_results = pd.read_csv(uploaded_results)
    active_threshold = float(seq_results["threshold"].iloc[0]) if "threshold" in seq_results.columns else 0.5
elif (bundle_path / "lstm_autoencoder.keras").exists():
    try:
        model, lstm_meta, prep_bundle, metrics_data = load_exported_model_bundle(
            str(bundle_path)
        )
        active_threshold = float(lstm_meta["threshold"])
        if uploaded_vitals is not None:
            vitals_df = pd.read_csv(uploaded_vitals)
        elif (bundle_path / "test_patient_vitals.csv").exists():
            vitals_df = pd.read_csv(bundle_path / "test_patient_vitals.csv")

        if vitals_df is not None:
            seq_results = run_lstm_inference(
                df=vitals_df,
                model=model,
                scaler=prep_bundle["scaler"],
                train_medians=prep_bundle["train_medians"],
                threshold=active_threshold,
                window_size=int(prep_bundle["config"]["window_size"]),
                step_size=int(prep_bundle["config"]["step_size"]),
                feature_cols=prep_bundle["feature_cols"],
                error_metric=lstm_meta["config"].get("error_metric", "mae"),
            )
        elif (bundle_path / "test_inference_results.csv").exists():
            seq_results = pd.read_csv(bundle_path / "test_inference_results.csv")
    except Exception as exc:
        st.error(f"Failed to load exported bundle: {exc}")
elif (bundle_path / "test_inference_results.csv").exists():
    seq_results = pd.read_csv(bundle_path / "test_inference_results.csv")
    active_threshold = float(seq_results["threshold"].iloc[0])
    if (bundle_path / "test_patient_vitals.csv").exists():
        vitals_df = pd.read_csv(bundle_path / "test_patient_vitals.csv")
    if (bundle_path / "metrics_summary.json").exists():
        metrics_data = json.loads(
            (bundle_path / "metrics_summary.json").read_text(encoding="utf-8")
        )

if seq_results is None or seq_results.empty:
    st.info(
        "No exported Colab bundle or inference CSV found yet. "
        "Run Notebooks `01`–`05` in Google Colab, download `ehr_dashboard_bundle.zip` "
        "from Google Drive, extract it to `outputs/exported_bundle/`, or upload a CSV in the sidebar."
    )
    st.stop()

# Interactive threshold adjustment for clinical exploration
with st.sidebar:
    st.divider()
    max_score = float(seq_results["anomaly_score"].max())
    threshold_override = st.slider(
        "Inspection Threshold",
        min_value=0.0,
        max_value=max(1.0, round(max_score * 1.1, 3)),
        value=min(active_threshold, max(1.0, round(max_score * 1.1, 3))),
        step=0.005,
        format="%.4f",
    )

view_df = seq_results.copy()
view_df["predicted_anomaly"] = (
    view_df["anomaly_score"] >= threshold_override
).astype(int)

# KPI Row
total_records = len(view_df)
flagged_anomalies = int(view_df["predicted_anomaly"].sum())
normal_records = total_records - flagged_anomalies
anomaly_pct = (100.0 * flagged_anomalies / total_records) if total_records > 0 else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Sequence Windows", f"{total_records:,}")
col2.metric("Normal Windows", f"{normal_records:,}")
col3.metric("Flagged Anomalies", f"{flagged_anomalies:,}")
col4.metric("Anomaly Percentage", f"{anomaly_pct:.2f}%")

# Patient-wise Summary & CSV Export
st.subheader("Patient-Wise Anomaly Summary")
patient_summary = summarize_patient_alerts(view_df)
st.dataframe(patient_summary, use_container_width=True)

flagged_only = view_df[view_df["predicted_anomaly"] == 1]
exp_col1, exp_col2 = st.columns(2)
exp_col1.download_button(
    "Download Flagged Anomaly Alerts (CSV)",
    data=flagged_only.to_csv(index=False).encode("utf-8"),
    file_name="flagged_ehr_anomalies.csv",
    mime="text/csv",
)
exp_col2.download_button(
    "Download Patient Summary (CSV)",
    data=patient_summary.to_csv(index=False).encode("utf-8"),
    file_name="patient_anomaly_summary.csv",
    mime="text/csv",
)

# Interactive Patient Trajectory & Score Charts
st.subheader("Patient Trajectory & Anomaly Score Inspection")
selected_patient = st.selectbox(
    "Select Patient ID", options=patient_summary["patient_id"].tolist()
)
p_scores = view_df[view_df["patient_id"] == selected_patient].sort_values("end_timestamp")

fig_score = go.Figure()
fig_score.add_trace(
    go.Scatter(
        x=p_scores["end_timestamp"],
        y=p_scores["anomaly_score"],
        mode="lines+markers",
        name="Reconstruction Error",
        line=dict(color="#1f77b4"),
    )
)
fig_score.add_hline(
    y=threshold_override,
    line_dash="dash",
    line_color="#d62728",
    annotation_text=f"Threshold ({threshold_override:.4f})",
)
fig_score.update_layout(
    title=f"Anomaly Score Over Time — {selected_patient}",
    xaxis_title="Window End Timestamp",
    yaxis_title="Anomaly Score (MAE)",
    height=360,
)
st.plotly_chart(fig_score, use_container_width=True)

if vitals_df is not None:
    p_vitals = vitals_df[vitals_df["patient_id"] == selected_patient].sort_values("timestamp")
    selected_vital = st.selectbox("Select Vital Sign", options=VITAL_FEATURES)
    fig_vital = px.line(
        p_vitals,
        x="timestamp",
        y=selected_vital,
        title=f"{selected_vital.replace('_', ' ').title()} — {selected_patient}",
    )
    st.plotly_chart(fig_vital, use_container_width=True)

# Score Distribution
st.subheader("Anomaly Score Distribution")
fig_hist = px.histogram(
    view_df,
    x="anomaly_score",
    color="predicted_anomaly",
    nbins=45,
    color_discrete_map={0: "#2b8cbe", 1: "#e34a33"},
    labels={"predicted_anomaly": "Flagged (1=Yes)"},
)
fig_hist.add_vline(x=threshold_override, line_dash="dash", line_color="#111111")
st.plotly_chart(fig_hist, use_container_width=True)

# Evaluation Metrics (only shown if real metrics_summary.json exists)
st.subheader("Model Evaluation Metrics (Held-Out Test Set)")
if metrics_data:
    rows = []
    for model_name, m in metrics_data.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": m.get("accuracy"),
                "Precision": m.get("precision"),
                "Recall": m.get("recall"),
                "F1-Score": m.get("f1_score"),
                "ROC-AUC": m.get("roc_auc"),
                "PR-AUC": m.get("pr_auc"),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info(
        "No `metrics_summary.json` found in the bundle directory. "
        "Run Notebook `04_evaluation_and_baseline.ipynb` in Colab to generate verified test metrics."
    )
