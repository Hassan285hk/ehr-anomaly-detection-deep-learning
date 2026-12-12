"""Lightweight unit tests for the synthetic EHR data generator."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SyntheticDataConfig, VITAL_FEATURES
from src.data_generator import generate_synthetic_ehr_dataset, save_synthetic_dataset


def test_schema_and_synthetic_labeling() -> None:
    cfg = SyntheticDataConfig(
        n_patients=10,
        timesteps_per_patient=48,
        anomalous_patient_ratio=0.3,
        missing_rate=0.0,
        duplicate_rate=0.0,
        random_seed=123,
    )
    df = generate_synthetic_ehr_dataset(cfg)

    expected_cols = {
        "patient_id",
        "timestamp",
        "heart_rate",
        "systolic_bp",
        "diastolic_bp",
        "glucose",
        "temperature",
        "oxygen_saturation",
        "is_anomaly",
        "anomaly_type",
        "is_synthetic",
    }
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == 10 * 48
    assert df["is_synthetic"].all()
    assert df["patient_id"].nunique() == 10
    assert df["is_anomaly"].isin([0, 1]).all()
    assert df["is_anomaly"].sum() > 0


def test_chronological_order_per_patient() -> None:
    cfg = SyntheticDataConfig(
        n_patients=5,
        timesteps_per_patient=36,
        missing_rate=0.0,
        duplicate_rate=0.0,
        random_seed=7,
    )
    df = generate_synthetic_ehr_dataset(cfg)
    for _, grp in df.groupby("patient_id"):
        ts = pd.to_datetime(grp["timestamp"])
        assert ts.is_monotonic_increasing


def test_reproducibility_and_save(tmp_path: Path) -> None:
    cfg = SyntheticDataConfig(
        n_patients=6,
        timesteps_per_patient=30,
        missing_rate=0.02,
        duplicate_rate=0.01,
        random_seed=99,
    )
    df1 = generate_synthetic_ehr_dataset(cfg)
    df2 = generate_synthetic_ehr_dataset(cfg)
    pd.testing.assert_frame_equal(df1, df2)

    out_csv = tmp_path / "synthetic_test.csv"
    save_synthetic_dataset(df1, out_csv, cfg)
    assert out_csv.exists()
    assert out_csv.with_suffix(".metadata.json").exists()
    for col in VITAL_FEATURES:
        assert col in df1.columns
