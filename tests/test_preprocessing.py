"""Unit tests for leakage-safe EHR preprocessing."""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SyntheticDataConfig, VITAL_FEATURES
from src.data_generator import generate_synthetic_ehr_dataset
from src.preprocessing import (
    PreprocessingConfig,
    run_preprocessing_pipeline,
    save_preprocessed_artifacts,
)


def test_leakage_safe_patient_splits_and_shapes(tmp_path: Path) -> None:
    data_cfg = SyntheticDataConfig(
        n_patients=25,
        timesteps_per_patient=60,
        anomalous_patient_ratio=0.32,
        missing_rate=0.03,
        duplicate_rate=0.02,
        random_seed=42,
    )
    df = generate_synthetic_ehr_dataset(data_cfg)

    prep_cfg = PreprocessingConfig(window_size=12, step_size=2, random_seed=42)
    res = run_preprocessing_pipeline(df, prep_cfg)

    train_p = set(res["split_ids"]["train_patients"])
    val_p = set(res["split_ids"]["val_patients"])
    test_p = set(res["split_ids"]["test_patients"])

    # Disjoint patient splits
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    # Training split has only normal sequences
    assert int(res["y_train"].sum()) == 0
    assert res["X_train"].ndim == 3
    assert res["X_train"].shape[1:] == (12, len(VITAL_FEATURES))
    assert not np.isnan(res["X_train"]).any()
    assert not np.isnan(res["X_val"]).any()
    assert not np.isnan(res["X_test"]).any()

    saved_dir = save_preprocessed_artifacts(res, tmp_path / "prep")
    assert (saved_dir / "sequences.npz").exists()
    assert (saved_dir / "preprocessing_bundle.joblib").exists()
    assert (saved_dir / "meta_test.csv").exists()
