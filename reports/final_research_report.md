# Deep Learning-Based Anomaly Detection in Electronic Health Records Using LSTM Autoencoders

**Research Prototype Report**  
*Inspired by Bhanja et al. (2026), Intelligence-Based Medicine, Article 100349 (DOI: 10.1016/j.ibmed.2026.100349)*

---

## 1. Abstract
Electronic Health Records (EHRs) contain rich, multivariate longitudinal vital-sign streams where early detection of physiological deterioration or sensor artifacts can support timely clinical review. Inspired by the survey by Bhanja et al. (2026), this project implements a practical, cloud-first research prototype for multivariate EHR time-series anomaly detection using a Long Short-Term Memory (LSTM) Autoencoder, paired with an Isolation Forest baseline and a Streamlit clinical-review dashboard. All intensive training and evaluation are offloaded to Google Colab (T4 GPU with CPU fallback) and Google Drive persistence to accommodate resource-constrained local hardware. Experimental metrics are populated strictly from verified Colab execution outputs (`metrics_summary.json`) and are never fabricated.

## 2. Introduction
Continuous and periodic vital-sign monitoring generates multivariate time-series (heart rate, systolic/diastolic blood pressure, blood glucose, body temperature, and oxygen saturation). Traditional rule-based thresholds treat each vital sign in isolation and fail to capture temporal dependencies across correlated physiological channels. Deep sequence autoencoders learn normal multivariate trajectories and flag deviations via elevated reconstruction error.

## 3. Problem Statement
Clinical anomalies in EHR time-series are rare, heterogeneous, and frequently unlabeled in routine care. Supervised binary classifiers struggle under severe class imbalance and novel anomaly types, while naive record-level splits leak patient baselines between training and evaluation sets.

## 4. Research Objectives
1. Design a leakage-safe, patient-wise preprocessing and sliding-window pipeline for multivariate EHR vital signs.
2. Implement a TensorFlow/Keras LSTM Autoencoder trained on normal patient sequences with Google Drive checkpoint/resume support.
3. Calibrate an interpretable reconstruction-error threshold on validation data.
4. Benchmark the LSTM Autoencoder against an Isolation Forest baseline on identical patient-wise splits.
5. Deliver an interactive Streamlit dashboard for human-in-the-loop anomaly review (non-diagnostic).

## 5. Literature Review
Bhanja et al. (2026) (*Emerging Anomaly Detection Techniques for Electronic Health Records: A Survey*, *Intelligence-Based Medicine*, Article 100349) synthesize statistical, classical machine learning, and deep learning approaches for EHR anomaly detection. Key published takeaways from the survey include:
- Deep reconstruction-based models (such as LSTM Autoencoders) effectively model temporal dependencies in multivariate physiological streams without requiring exhaustive anomaly labels during training.
- Data leakage, missingness, and class imbalance remain major methodological pitfalls in clinical anomaly detection studies.
- Decision-support systems must emphasize interpretability and human clinical oversight rather than autonomous diagnosis.

*Distinction:* The survey findings above are attributed to Bhanja et al. (2026). All code, synthetic data generation, architecture choices, and experimental evaluations in this repository are an independent practical implementation and do not claim to reproduce the survey's cited experiments.

## 6. Proposed Methodology
The system adopts semi-supervised normality modeling:
1. Train exclusively on normal patient sequences (`y_train == 0`) so the LSTM Autoencoder learns healthy circadian and cross-vital dynamics.
2. Score validation and test sequences using Mean Absolute Error (MAE) reconstruction error.
3. Select the anomaly threshold on validation data (F1-optimal sweep when labeled validation anomalies are present, or normal-percentile fallback).
4. Flag sequences exceeding the threshold for human clinical review.

## 7. System Architecture
- **Local Workstation (Lightweight):** Modular Python source (`src/`), unit tests (`tests/`), Streamlit inference dashboard (`dashboard/app.py`), and Git/GitHub version control.
- **Google Colab (Compute):** GPU-accelerated execution (`notebooks/00_complete_pipeline_colab.ipynb` and `01`–`05`) with automatic CPU fallback.
- **Google Drive (Persistence):** Stores datasets, preprocessed `.npz` bundles, per-epoch checkpoints (`latest.weights.h5`, `training_state.json`), trained models, and evaluation outputs.

## 8. Dataset Description
- **Primary Benchmark (Credentialed):** MIMIC-IV via PhysioNet (requires CITI training and PhysioNet credentialed access; accessed only inside Colab/Drive, never stored locally or in GitHub).
- **Synthetic Development Dataset (`src/data_generator.py`):** Generates patient-wise chronological vital signs (`heart_rate`, `systolic_bp`, `diastolic_bp`, `glucose`, `temperature`, `oxygen_saturation`) with circadian rhythms, AR(1) noise, controlled missingness/duplicates, and five controlled anomaly types (`tachycardia_hypoxia`, `hypertensive_crisis`, `hypoglycemia_spike`, `sepsis_like_drift`, `sensor_artifact`). Every synthetic record is explicitly labeled `is_synthetic=True`.

## 9. Data Preprocessing
Implemented in `src/preprocessing.py`:
1. Chronological sorting by `["patient_id", "timestamp"]`.
2. Deduplication on `("patient_id", "timestamp")`.
3. Patient-wise forward-fill and backward-fill imputation, followed by training-median fallback.
4. Leakage-safe patient-wise splitting (`train` = normal patients only; `val` and `test` = disjoint normal + anomalous patients).
5. `StandardScaler` fit strictly on training data.
6. Sliding-window sequence construction (`window_size=24`, `step_size=1`).

## 10. LSTM Autoencoder Architecture
Implemented in `src/lstm_autoencoder.py`:
- Input: `(24, 6)` standardized vital-sign sequence.
- Encoder: `LSTM(64, return_sequences=True)` → `Dropout(0.1)` → `LSTM(32, return_sequences=False)`.
- Bridge: `RepeatVector(24)`.
- Decoder: `LSTM(32, return_sequences=True)` → `Dropout(0.1)` → `LSTM(64, return_sequences=True)` → `TimeDistributed(Dense(6))`.

## 11. Model Training
- Loss: MAE reconstruction loss; Optimizer: Adam (`lr=1e-3`).
- Callbacks: `ModelCheckpoint` (best validation loss), `EarlyStopping`, `ReduceLROnPlateau`, and custom per-epoch Drive checkpointing (`latest.weights.h5` + `training_state.json`) for seamless resume after Colab disconnects.

## 12. Experimental Setup
- Reproducible `random_seed=42`.
- Hardware: Google Colab T4 GPU (with automatic CPU-compatible fallback).
- Baseline: `IsolationForestBaseline` (`n_estimators=200`) trained on summary temporal features (`mean`, `std`, `min`, `max`, `delta`) from identical patient-wise splits.

## 13. Evaluation Metrics
When ground-truth labels exist (`src/evaluation.py`): Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix, reconstruction error distribution, and ROC/PR curve comparisons.

## 14. Results and Discussion
Executed on **Google Colab NVIDIA T4 GPU** (`/physical_device:GPU:0`) using the **synthetic EHR dataset** (`25,326` records across `150` patients; `8,410` normal training windows, `5,945` validation windows, and `7,395` held-out test windows containing `1,069` anomalous and `6,326` normal sequences). The validation F1-optimal threshold was calibrated at `0.494384` (`val_f1 = 0.9623`).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LSTM Autoencoder | `0.9890` | `1.0000` | `0.9242` | `0.9606` | `0.9896` | `0.9801` |
| Isolation Forest | `0.9654` | `0.8774` | `0.8840` | `0.8807` | `0.9886` | `0.9598` |

- **LSTM Autoencoder Confusion Matrix:** `TN = 6,326`, `FP = 0`, `FN = 81`, `TP = 988`
- **Isolation Forest Confusion Matrix:** `TN = 6,194`, `FP = 132`, `FN = 124`, `TP = 945`

## 15. Comparison with Baseline
On identical patient-wise splits of the synthetic EHR dataset, the **LSTM Autoencoder** outperformed the **Isolation Forest** baseline across all evaluated metrics: **+0.0799 F1-score** (`0.9606` vs. `0.8807`), **+12.26% Precision** (`1.0000` vs. `0.8774`, eliminating all 132 false positives), and **+4.02% Recall** (`0.9242` vs. `0.8840`), while achieving higher ROC-AUC (`0.9896` vs. `0.9886`) and PR-AUC (`0.9801` vs. `0.9598`). These results demonstrate the advantage of explicit sequence-to-sequence temporal modeling over summary-feature isolation on synthetic vital-sign trajectories. *Note: These findings apply to controlled synthetic data and do not represent real-world clinical performance.*

## 16. Limitations
- Synthetic physiological trajectories cannot capture full clinical complexity, comorbidities, or medication effects.
- Fixed 24-hour sliding windows may miss ultra-long-range clinical drift.
- Validation-calibrated thresholds may require recalibration across different hospital wards or patient populations.

## 17. Ethical Considerations
- **Non-Diagnostic Disclaimer:** All anomaly flags are decision-support signals requiring qualified human clinical review.
- **Data Privacy:** Real clinical datasets (e.g., MIMIC-IV) must remain de-identified and credential-protected in Google Drive, never committed to GitHub.

## 18. Future Work
1. Evaluate on credentialed MIMIC-IV ICU cohorts.
2. Explore Attention/Transformer Autoencoders and uncertainty-aware reconstruction scoring.
3. Incorporate clinician feedback loops for adaptive threshold calibration.

## 19. Conclusion
This project delivers a complete, modular, leakage-safe, and cloud-first EHR anomaly detection research prototype—spanning synthetic data generation, preprocessing, LSTM Autoencoder training with Drive checkpoint/resume, Isolation Forest benchmarking, automated testing, and a Streamlit clinical-review dashboard.

## 20. References
1. Bhanja, S. N., Niu, H., Chen, Y., Omitaomu, O. A., Laurio, A., Trickey, A., ... & Nebeker, J. R. (2026). Emerging Anomaly Detection Techniques for Electronic Health Records: A Survey. *Intelligence-Based Medicine*, Article 100349. DOI: `10.1016/j.ibmed.2026.100349`.
2. Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). MIMIC-IV (PhysioNet).
