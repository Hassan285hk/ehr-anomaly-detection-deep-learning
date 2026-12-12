# Dataset Documentation

## 1. Synthetic EHR Dataset (`src/data_generator.py`)
All synthetic records are explicitly tagged with `is_synthetic=True`.

### Schema
| Column | Type | Description |
| :--- | :--- | :--- |
| `patient_id` | string | Synthetic patient identifier (`SYN_P0001`, ...) |
| `timestamp` | datetime | Chronological observation timestamp |
| `heart_rate` | float | Heart rate (bpm) |
| `systolic_bp` | float | Systolic blood pressure (mmHg) |
| `diastolic_bp` | float | Diastolic blood pressure (mmHg) |
| `glucose` | float | Blood glucose (mg/dL) |
| `temperature` | float | Body temperature (°C) |
| `oxygen_saturation` | float | Peripheral oxygen saturation (`SpO2`, %) |
| `is_anomaly` | int | Ground-truth label (`0` = normal, `1` = anomaly) |
| `anomaly_type` | string | `normal`, `tachycardia_hypoxia`, `hypertensive_crisis`, `hypoglycemia_spike`, `sepsis_like_drift`, or `sensor_artifact` |
| `is_synthetic` | bool | Always `True` for generated data |

## 2. Real-World Benchmark: MIMIC-IV (Credentialed Access)
For real-world validation, **MIMIC-IV** via PhysioNet is preferred:
1. Complete CITI training and PhysioNet credentialing.
2. Access MIMIC-IV directly inside Google Colab or store de-identified extracts in a private Google Drive folder.
3. **Never** download patient data to the local repository or commit `.csv`/`.parquet` files to GitHub.
