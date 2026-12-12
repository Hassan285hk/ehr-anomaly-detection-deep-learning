"""Leakage-safe preprocessing pipeline for multivariate EHR time-series."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import VITAL_FEATURES


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for EHR data cleaning, splitting, and windowing."""

    window_size: int = 24
    step_size: int = 1
    val_ratio: float = 0.20
    test_ratio: float = 0.25
    scaler_type: str = "standard"  # "standard" or "minmax"
    random_seed: int = 42


def clean_ehr_dataframe(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Sort chronologically, deduplicate, and impute patient-wise missing values."""
    features = feature_cols or VITAL_FEATURES
    cleaned = df.copy()
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"])

    initial_rows = len(cleaned)
    cleaned = cleaned.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    cleaned = cleaned.drop_duplicates(
        subset=["patient_id", "timestamp"], keep="first"
    ).reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    missing_before = int(cleaned[features].isna().sum().sum())
    cleaned[features] = cleaned.groupby("patient_id", sort=False)[features].ffill()
    cleaned[features] = cleaned.groupby("patient_id", sort=False)[features].bfill()
    missing_after_patient_fill = int(cleaned[features].isna().sum().sum())

    stats = {
        "initial_rows": initial_rows,
        "rows_after_dedup": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "missing_after_patient_fill": missing_after_patient_fill,
    }
    return cleaned, stats


def split_patients_leakage_safe(
    df: pd.DataFrame,
    val_ratio: float = 0.20,
    test_ratio: float = 0.25,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    """Split patients into train (normal-only), val, and test without leakage.

    Training contains exclusively normal patients so the LSTM Autoencoder learns
    healthy physiological dynamics. Validation and test sets each receive a
    disjoint mix of normal and anomalous patients.
    """
    rng = np.random.default_rng(random_seed)
    patient_has_anom = df.groupby("patient_id")["is_anomaly"].max()

    normal_pids = patient_has_anom[patient_has_anom == 0].index.to_numpy()
    anom_pids = patient_has_anom[patient_has_anom == 1].index.to_numpy()

    rng.shuffle(normal_pids)
    rng.shuffle(anom_pids)

    n_norm = len(normal_pids)
    n_norm_test = max(1, int(round(n_norm * test_ratio))) if n_norm >= 3 else 0
    n_norm_val = max(1, int(round(n_norm * val_ratio))) if n_norm >= 3 else 0
    n_norm_train = n_norm - n_norm_val - n_norm_test
    if n_norm_train < 1:
        raise ValueError("Not enough normal patients to form a training split.")

    train_pids = normal_pids[:n_norm_train].tolist()
    val_norm_pids = normal_pids[n_norm_train : n_norm_train + n_norm_val].tolist()
    test_norm_pids = normal_pids[n_norm_train + n_norm_val :].tolist()

    # Distribute anomalous patients across validation and test sets
    val_frac_of_eval = val_ratio / max(1e-6, (val_ratio + test_ratio))
    n_anom_val = int(round(len(anom_pids) * val_frac_of_eval)) if len(anom_pids) > 1 else 0
    val_anom_pids = anom_pids[:n_anom_val].tolist()
    test_anom_pids = anom_pids[n_anom_val:].tolist()

    val_pids = val_norm_pids + val_anom_pids
    test_pids = test_norm_pids + test_anom_pids

    train_df = df[df["patient_id"].isin(train_pids)].copy()
    val_df = df[df["patient_id"].isin(val_pids)].copy()
    test_df = df[df["patient_id"].isin(test_pids)].copy()

    split_ids = {
        "train_patients": sorted(train_pids),
        "val_patients": sorted(val_pids),
        "test_patients": sorted(test_pids),
    }
    return train_df, val_df, test_df, split_ids


def fit_transform_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    scaler_type: str = "standard",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object, Dict[str, float]]:
    """Impute residual NaNs with training medians and fit scaler on train only."""
    features = feature_cols or VITAL_FEATURES
    train_medians = {col: float(train_df[col].median()) for col in features}

    out_dfs = []
    for part in (train_df, val_df, test_df):
        copy_df = part.copy()
        for col, med in train_medians.items():
            copy_df[col] = copy_df[col].fillna(med)
        out_dfs.append(copy_df)

    train_clean, val_clean, test_clean = out_dfs

    if scaler_type == "minmax":
        scaler = MinMaxScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type}")

    scaler.fit(train_clean[features].to_numpy(dtype=np.float64))
    for part in (train_clean, val_clean, test_clean):
        part[features] = scaler.transform(part[features].to_numpy(dtype=np.float64))

    return train_clean, val_clean, test_clean, scaler, train_medians


def create_patient_sequences(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    window_size: int = 24,
    step_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build chronological sliding-window sequences per patient."""
    features = feature_cols or VITAL_FEATURES
    sequences: List[np.ndarray] = []
    labels: List[int] = []
    meta_rows: List[Dict[str, object]] = []

    has_label = "is_anomaly" in df.columns
    has_type = "anomaly_type" in df.columns

    for pid, grp in df.groupby("patient_id", sort=True):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        values = grp[features].to_numpy(dtype=np.float32)
        timestamps = grp["timestamp"].to_numpy()
        anom_flags = (
            grp["is_anomaly"].to_numpy(dtype=np.int64)
            if has_label
            else np.zeros(len(grp), dtype=np.int64)
        )
        anom_types = (
            grp["anomaly_type"].astype(str).tolist()
            if has_type
            else ["unknown"] * len(grp)
        )

        if len(grp) < window_size:
            continue

        for start in range(0, len(grp) - window_size + 1, step_size):
            end = start + window_size
            sequences.append(values[start:end])
            window_flags = anom_flags[start:end]
            seq_label = int(np.any(window_flags == 1))
            labels.append(seq_label)

            if seq_label == 1 and has_type:
                non_normal = [t for t in anom_types[start:end] if t != "normal"]
                seq_type = non_normal[0] if non_normal else "anomaly"
            else:
                seq_type = "normal" if has_type else "unknown"

            meta_rows.append(
                {
                    "patient_id": pid,
                    "start_timestamp": pd.Timestamp(timestamps[start]),
                    "end_timestamp": pd.Timestamp(timestamps[end - 1]),
                    "anomaly_type": seq_type,
                }
            )

    if not sequences:
        empty_x = np.empty((0, window_size, len(features)), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.int64)
        return empty_x, empty_y, pd.DataFrame(
            columns=["patient_id", "start_timestamp", "end_timestamp", "anomaly_type"]
        )

    return (
        np.stack(sequences, axis=0),
        np.asarray(labels, dtype=np.int64),
        pd.DataFrame(meta_rows),
    )


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    config: Optional[PreprocessingConfig] = None,
    feature_cols: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Execute full leakage-safe preprocessing and return sequence splits."""
    cfg = config or PreprocessingConfig()
    features = feature_cols or VITAL_FEATURES

    cleaned, clean_stats = clean_ehr_dataframe(df, features)
    train_df, val_df, test_df, split_ids = split_patients_leakage_safe(
        cleaned,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_seed=cfg.random_seed,
    )
    train_scaled, val_scaled, test_scaled, scaler, train_medians = fit_transform_splits(
        train_df,
        val_df,
        test_df,
        feature_cols=features,
        scaler_type=cfg.scaler_type,
    )

    X_train, y_train, meta_train = create_patient_sequences(
        train_scaled, features, cfg.window_size, cfg.step_size
    )
    X_val, y_val, meta_val = create_patient_sequences(
        val_scaled, features, cfg.window_size, cfg.step_size
    )
    X_test, y_test, meta_test = create_patient_sequences(
        test_scaled, features, cfg.window_size, cfg.step_size
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "meta_train": meta_train,
        "X_val": X_val,
        "y_val": y_val,
        "meta_val": meta_val,
        "X_test": X_test,
        "y_test": y_test,
        "meta_test": meta_test,
        "scaler": scaler,
        "train_medians": train_medians,
        "feature_cols": features,
        "clean_stats": clean_stats,
        "split_ids": split_ids,
        "config": asdict(cfg),
    }


def save_preprocessed_artifacts(artifacts: Dict[str, object], output_dir: Path) -> Path:
    """Persist preprocessed arrays, metadata, and fitted scaler to disk/Drive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out / "sequences.npz",
        X_train=artifacts["X_train"],
        y_train=artifacts["y_train"],
        X_val=artifacts["X_val"],
        y_val=artifacts["y_val"],
        X_test=artifacts["X_test"],
        y_test=artifacts["y_test"],
    )
    joblib.dump(
        {
            "scaler": artifacts["scaler"],
            "train_medians": artifacts["train_medians"],
            "feature_cols": artifacts["feature_cols"],
            "config": artifacts["config"],
            "clean_stats": artifacts["clean_stats"],
            "split_ids": artifacts["split_ids"],
        },
        out / "preprocessing_bundle.joblib",
    )
    artifacts["meta_train"].to_csv(out / "meta_train.csv", index=False)
    artifacts["meta_val"].to_csv(out / "meta_val.csv", index=False)
    artifacts["meta_test"].to_csv(out / "meta_test.csv", index=False)
    return out
