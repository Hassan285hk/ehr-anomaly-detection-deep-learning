"""Central configuration for EHR Anomaly Detection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent

VITAL_FEATURES: List[str] = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "glucose",
    "temperature",
    "oxygen_saturation",
]

# Physiological normal reference ranges (used for synthetic generation & sanity checks)
VITAL_RANGES: Dict[str, Tuple[float, float]] = {
    "heart_rate": (60.0, 100.0),
    "systolic_bp": (100.0, 130.0),
    "diastolic_bp": (65.0, 85.0),
    "glucose": (75.0, 130.0),
    "temperature": (36.3, 37.3),
    "oxygen_saturation": (95.0, 100.0),
}


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Configuration for generating synthetic EHR time-series data."""

    n_patients: int = 120
    timesteps_per_patient: int = 168  # 7 days at 1-hour intervals
    freq_minutes: int = 60
    anomalous_patient_ratio: float = 0.30
    missing_rate: float = 0.01
    duplicate_rate: float = 0.005
    random_seed: int = 42
    start_date: str = "2026-01-01 00:00:00"


@dataclass(frozen=True)
class DrivePaths:
    """Google Drive directory layout used inside Google Colab."""

    repo_dir: Path = field(
        default_factory=lambda: Path(
            "/content/drive/MyDrive/ehr-anomaly-detection-deep-learning"
        )
    )
    base_dir: Path = field(
        default_factory=lambda: Path("/content/drive/MyDrive/ehr-anomaly-detection")
    )

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"

    @property
    def checkpoints_dir(self) -> Path:
        return self.base_dir / "checkpoints"

    @property
    def outputs_dir(self) -> Path:
        return self.base_dir / "outputs"
