"""Automated tests for dashboard syntax and exported bundle loading."""

import json
import py_compile
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import summarize_patient_alerts


def test_dashboard_compiles_and_bundle_schema(tmp_path: Path) -> None:
    app_path = PROJECT_ROOT / "dashboard" / "app.py"
    py_compile.compile(str(app_path), doraise=True)

    # Simulate an exported inference CSV & metrics JSON
    inf_df = pd.DataFrame(
        {
            "patient_id": ["SYN_P0001", "SYN_P0001", "SYN_P0002"],
            "start_timestamp": ["2026-01-01 00:00:00", "2026-01-01 01:00:00", "2026-01-01 00:00:00"],
            "end_timestamp": ["2026-01-01 23:00:00", "2026-01-02 00:00:00", "2026-01-01 23:00:00"],
            "anomaly_score": [0.12, 0.78, 0.09],
            "threshold": [0.40, 0.40, 0.40],
            "predicted_anomaly": [0, 1, 0],
        }
    )
    csv_path = tmp_path / "test_inference_results.csv"
    inf_df.to_csv(csv_path, index=False)

    loaded = pd.read_csv(csv_path)
    summary = summarize_patient_alerts(loaded)
    assert len(summary) == 2
    assert summary.iloc[0]["flagged_windows"] == 1

    metrics_path = tmp_path / "metrics_summary.json"
    metrics_path.write_text(
        json.dumps({"LSTM_Autoencoder": {"accuracy": 0.95, "f1_score": 0.90}}),
        encoding="utf-8",
    )
    parsed = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert parsed["LSTM_Autoencoder"]["accuracy"] == 0.95
