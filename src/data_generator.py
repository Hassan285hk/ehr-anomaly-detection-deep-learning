"""Synthetic Electronic Health Record (EHR) time-series generator.

Generates realistic multivariate vital-sign trajectories with patient-specific
baselines, circadian rhythms, physiological correlations, and controlled
clinical anomaly episodes. All records are explicitly tagged with
`is_synthetic=True` so they are never confused with real patient data.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import SyntheticDataConfig, VITAL_FEATURES

ANOMALY_TYPES: Tuple[str, ...] = (
    "tachycardia_hypoxia",
    "hypertensive_crisis",
    "hypoglycemia_spike",
    "sepsis_like_drift",
    "sensor_artifact",
)


def _ar1_noise(rng: np.random.Generator, length: int, phi: float, scale: float) -> np.ndarray:
    """Generate zero-mean AR(1) autocorrelated noise."""
    noise = np.zeros(length, dtype=np.float64)
    innovation_std = scale * np.sqrt(max(1e-6, 1.0 - phi**2))
    noise[0] = rng.normal(0.0, scale)
    for t in range(1, length):
        noise[t] = phi * noise[t - 1] + rng.normal(0.0, innovation_std)
    return noise


def _generate_normal_patient_vitals(
    rng: np.random.Generator,
    n_steps: int,
    hours_from_start: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Simulate normal baseline vital signs with circadian variation."""
    circadian = np.sin(2.0 * np.pi * (hours_from_start - 6.0) / 24.0)

    hr_base = rng.uniform(66.0, 86.0)
    sbp_base = rng.uniform(108.0, 126.0)
    pulse_pressure_base = rng.uniform(38.0, 48.0)
    glu_base = rng.uniform(85.0, 112.0)
    temp_base = rng.uniform(36.5, 37.0)
    spo2_base = rng.uniform(96.8, 99.0)

    heart_rate = hr_base + 4.5 * circadian + _ar1_noise(rng, n_steps, 0.75, 3.2)
    systolic_bp = sbp_base + 5.0 * circadian + _ar1_noise(rng, n_steps, 0.70, 4.0)
    diastolic_bp = (
        systolic_bp - pulse_pressure_base + _ar1_noise(rng, n_steps, 0.65, 2.2)
    )
    # Post-meal glucose bumps roughly every 6 hours + smooth drift
    meal_wave = 14.0 * np.maximum(0.0, np.sin(2.0 * np.pi * hours_from_start / 6.0))
    glucose = glu_base + meal_wave + _ar1_noise(rng, n_steps, 0.70, 5.5)
    temperature = temp_base + 0.25 * circadian + _ar1_noise(rng, n_steps, 0.85, 0.12)
    oxygen_saturation = spo2_base + _ar1_noise(rng, n_steps, 0.70, 0.55)

    return {
        "heart_rate": np.clip(heart_rate, 48.0, 110.0),
        "systolic_bp": np.clip(systolic_bp, 90.0, 145.0),
        "diastolic_bp": np.clip(diastolic_bp, 55.0, 95.0),
        "glucose": np.clip(glucose, 65.0, 165.0),
        "temperature": np.clip(temperature, 35.8, 37.7),
        "oxygen_saturation": np.clip(oxygen_saturation, 94.0, 100.0),
    }


def _inject_anomaly_episode(
    vitals: Dict[str, np.ndarray],
    labels: np.ndarray,
    anomaly_names: List[str],
    start_idx: int,
    duration: int,
    anomaly_type: str,
    rng: np.random.Generator,
) -> None:
    """Inject a controlled anomaly episode into a patient's vital-sign arrays."""
    end_idx = min(len(labels), start_idx + duration)
    span = end_idx - start_idx
    if span <= 0:
        return

    ramp = np.sin(np.linspace(0.15 * np.pi, 0.85 * np.pi, span))
    sl = slice(start_idx, end_idx)

    if anomaly_type == "tachycardia_hypoxia":
        vitals["heart_rate"][sl] += rng.uniform(35.0, 55.0) * ramp
        vitals["oxygen_saturation"][sl] -= rng.uniform(7.0, 13.0) * ramp
    elif anomaly_type == "hypertensive_crisis":
        vitals["systolic_bp"][sl] += rng.uniform(45.0, 68.0) * ramp
        vitals["diastolic_bp"][sl] += rng.uniform(25.0, 40.0) * ramp
        vitals["heart_rate"][sl] += rng.uniform(12.0, 25.0) * ramp
    elif anomaly_type == "hypoglycemia_spike":
        vitals["glucose"][sl] -= rng.uniform(38.0, 52.0) * ramp
        vitals["heart_rate"][sl] += rng.uniform(18.0, 30.0) * ramp
    elif anomaly_type == "sepsis_like_drift":
        drift = np.linspace(0.2, 1.0, span)
        vitals["temperature"][sl] += rng.uniform(1.6, 2.5) * drift
        vitals["heart_rate"][sl] += rng.uniform(25.0, 42.0) * drift
        vitals["systolic_bp"][sl] -= rng.uniform(18.0, 32.0) * drift
        vitals["oxygen_saturation"][sl] -= rng.uniform(3.0, 7.0) * drift
    elif anomaly_type == "sensor_artifact":
        # Sudden implausible drop/spike in a subset of sensors
        vitals["oxygen_saturation"][sl] = rng.uniform(62.0, 78.0, size=span)
        vitals["heart_rate"][sl] += rng.choice([-35.0, 65.0], size=span)

    # Keep physically plausible hard bounds after injection
    vitals["heart_rate"][sl] = np.clip(vitals["heart_rate"][sl], 25.0, 200.0)
    vitals["systolic_bp"][sl] = np.clip(vitals["systolic_bp"][sl], 60.0, 230.0)
    vitals["diastolic_bp"][sl] = np.clip(vitals["diastolic_bp"][sl], 35.0, 140.0)
    vitals["glucose"][sl] = np.clip(vitals["glucose"][sl], 25.0, 400.0)
    vitals["temperature"][sl] = np.clip(vitals["temperature"][sl], 34.0, 41.5)
    vitals["oxygen_saturation"][sl] = np.clip(vitals["oxygen_saturation"][sl], 55.0, 100.0)

    labels[sl] = 1
    for i in range(start_idx, end_idx):
        anomaly_names[i] = anomaly_type


def generate_synthetic_ehr_dataset(
    config: SyntheticDataConfig | None = None,
) -> pd.DataFrame:
    """Generate a synthetic multivariate EHR time-series DataFrame.

    Args:
        config: Optional SyntheticDataConfig controlling cohort size,
            sequence length, anomaly ratio, missingness, and random seed.

    Returns:
        DataFrame with columns: patient_id, timestamp, vital signs,
        is_anomaly, anomaly_type, and is_synthetic.
    """
    cfg = config or SyntheticDataConfig()
    rng = np.random.default_rng(cfg.random_seed)

    n_anomalous_patients = int(round(cfg.n_patients * cfg.anomalous_patient_ratio))
    anomalous_indices = set(
        rng.choice(cfg.n_patients, size=n_anomalous_patients, replace=False).tolist()
    )

    base_ts = pd.Timestamp(cfg.start_date)
    hours_from_start = (
        np.arange(cfg.timesteps_per_patient, dtype=np.float64) * cfg.freq_minutes / 60.0
    )

    patient_frames: List[pd.DataFrame] = []

    for idx in range(cfg.n_patients):
        patient_id = f"SYN_P{idx + 1:04d}"
        # Stagger admission timestamps slightly per patient
        offset_hours = int(rng.integers(0, 72))
        timestamps = pd.date_range(
            start=base_ts + pd.Timedelta(hours=offset_hours),
            periods=cfg.timesteps_per_patient,
            freq=f"{cfg.freq_minutes}min",
        )

        vitals = _generate_normal_patient_vitals(rng, cfg.timesteps_per_patient, hours_from_start)
        labels = np.zeros(cfg.timesteps_per_patient, dtype=np.int64)
        anomaly_names = ["normal"] * cfg.timesteps_per_patient

        if idx in anomalous_indices and cfg.timesteps_per_patient >= 24:
            n_episodes = int(rng.integers(1, 3))
            margin = max(6, cfg.timesteps_per_patient // 12)
            for _ in range(n_episodes):
                duration = int(rng.integers(4, min(14, max(5, cfg.timesteps_per_patient // 6))))
                max_start = cfg.timesteps_per_patient - duration - margin
                if max_start <= margin:
                    continue
                start_idx = int(rng.integers(margin, max_start))
                anomaly_type = str(rng.choice(ANOMALY_TYPES))
                _inject_anomaly_episode(
                    vitals=vitals,
                    labels=labels,
                    anomaly_names=anomaly_names,
                    start_idx=start_idx,
                    duration=duration,
                    anomaly_type=anomaly_type,
                    rng=rng,
                )

        df_p = pd.DataFrame(
            {
                "patient_id": patient_id,
                "timestamp": timestamps,
                "heart_rate": np.round(vitals["heart_rate"], 2),
                "systolic_bp": np.round(vitals["systolic_bp"], 2),
                "diastolic_bp": np.round(vitals["diastolic_bp"], 2),
                "glucose": np.round(vitals["glucose"], 2),
                "temperature": np.round(vitals["temperature"], 2),
                "oxygen_saturation": np.round(vitals["oxygen_saturation"], 2),
                "is_anomaly": labels,
                "anomaly_type": anomaly_names,
                "is_synthetic": True,
            }
        )
        patient_frames.append(df_p)

    df = pd.concat(patient_frames, ignore_index=True)

    # Inject controlled missing values in vital signs only
    if cfg.missing_rate > 0.0:
        for col in VITAL_FEATURES:
            mask = rng.random(len(df)) < cfg.missing_rate
            df.loc[mask, col] = np.nan

    # Inject controlled duplicate rows (for preprocessing deduplication testing)
    if cfg.duplicate_rate > 0.0:
        n_dups = max(1, int(round(len(df) * cfg.duplicate_rate)))
        dup_rows = df.sample(n=n_dups, random_state=cfg.random_seed)
        df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def save_synthetic_dataset(
    df: pd.DataFrame,
    output_csv: Path,
    config: SyntheticDataConfig,
) -> Path:
    """Save generated synthetic EHR dataset and metadata sidecar JSON."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    meta = {
        "is_synthetic": True,
        "disclaimer": (
            "Synthetic EHR data for research prototyping only. "
            "Not real patient data and not for clinical diagnosis."
        ),
        "config": asdict(config),
        "n_rows": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "anomaly_records": int(df["is_anomaly"].sum()),
        "anomaly_rate": float(df["is_anomaly"].mean()),
        "anomaly_type_counts": {
            str(k): int(v) for k, v in df["anomaly_type"].value_counts().items()
        },
    }
    meta_path = output_csv.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_csv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic EHR time-series dataset for anomaly detection."
    )
    parser.add_argument("--n-patients", type=int, default=120)
    parser.add_argument("--timesteps", type=int, default=168)
    parser.add_argument("--anomaly-ratio", type=float, default=0.30)
    parser.add_argument("--missing-rate", type=float, default=0.01)
    parser.add_argument("--duplicate-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_ehr_vitals.csv"),
        help="Destination CSV path (use Google Drive path in Colab).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = SyntheticDataConfig(
        n_patients=args.n_patients,
        timesteps_per_patient=args.timesteps,
        anomalous_patient_ratio=args.anomaly_ratio,
        missing_rate=args.missing_rate,
        duplicate_rate=args.duplicate_rate,
        random_seed=args.seed,
    )
    dataset = generate_synthetic_ehr_dataset(cfg)
    saved_path = save_synthetic_dataset(dataset, args.output, cfg)
    print(
        f"Saved synthetic dataset to {saved_path} | "
        f"rows={len(dataset)} | patients={dataset['patient_id'].nunique()} | "
        f"anomalies={int(dataset['is_anomaly'].sum())} ({dataset['is_anomaly'].mean():.2%})"
    )
