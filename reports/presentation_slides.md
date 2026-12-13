# EHR Anomaly Detection Using LSTM Autoencoders
**Presentation Slides**

---

## Slide 1 — Title & Research Foundation
- **Title:** Deep Learning-Based Anomaly Detection in Electronic Health Records Using LSTM Autoencoders
- **Foundation Survey:** Bhanja et al. (2026), *Intelligence-Based Medicine*, Article 100349 (`10.1016/j.ibmed.2026.100349`)
- **Scope:** Original practical research prototype (not a medical diagnostic tool; alerts require human review)

---

## Slide 2 — Problem & Motivation
- EHR vital signs form correlated multivariate time-series (`HR`, `SBP`, `DBP`, `Glucose`, `Temp`, `SpO2`)
- Clinical anomalies are rare, diverse, and often unlabeled
- Random row-level splitting causes **patient baseline leakage**
- Goal: Learn normal temporal dynamics and flag deviations via reconstruction error

---

## Slide 3 — Cloud-First System Architecture
- **Local Laptop:** Lightweight `src/`, `tests/`, `dashboard/app.py`, Git/GitHub
- **Google Colab (T4 GPU / CPU Fallback):** Notebooks `00`–`05`
- **Google Drive:** Persistent storage for datasets, checkpoints, trained models, and outputs (`/content/drive/MyDrive/ehr-anomaly-detection-deep-learning` & `.../ehr-anomaly-detection`)

---

## Slide 4 — Dataset & Leakage-Safe Preprocessing
- **Synthetic EHR Generator (`is_synthetic=True`):** Circadian rhythms, AR(1) noise, 5 controlled anomaly types
- **MIMIC-IV Pathway:** Supported via credentialed PhysioNet access in Colab/Drive
- **Leakage-Safe Pipeline:**
  - Chronological sort + `(patient_id, timestamp)` deduplication
  - Patient-wise `ffill`/`bfill` + training-median fallback
  - Disjoint patient splits (`train` = normal patients only)
  - `StandardScaler` fit on training split only → 24-hour sliding windows

---

## Slide 5 — LSTM Autoencoder & Baseline
- **LSTM Autoencoder:** `Input(24, 6)` → `LSTM(64)` → `LSTM(32)` → `RepeatVector(24)` → `LSTM(32)` → `LSTM(64)` → `TimeDistributed(Dense(6))`
- **Training:** MAE loss, Adam, `EarlyStopping`, `ReduceLROnPlateau`, per-epoch Drive checkpoint/resume
- **Thresholding:** F1-optimal sweep on validation reconstruction errors
- **Baseline:** `IsolationForest` on summary temporal features (`mean`, `std`, `min`, `max`, `delta`)

---

## Slide 6 — Observed Evaluation Results (Synthetic EHR, T4 GPU)
- **Dataset Split:** `8,410` normal train | `5,945` val | `7,395` test (`1,069` anomaly, `6,326` normal)
- **Calibrated Threshold:** `0.4944` (`f1_optimal`, `val_f1 = 0.9623`)
- **LSTM Autoencoder:** Acc `0.9890` | Prec `1.0000` | Rec `0.9242` | F1 `0.9606` | ROC-AUC `0.9896` | PR-AUC `0.9801` (`TP=988, TN=6326, FP=0, FN=81`)
- **Isolation Forest:** Acc `0.9654` | Prec `0.8774` | Rec `0.8840` | F1 `0.8807` | ROC-AUC `0.9886` | PR-AUC `0.9598` (`TP=945, TN=6194, FP=132, FN=124`)
- **Streamlit Dashboard (`dashboard/app.py`):** Loads exported bundle (`ehr_dashboard_bundle.zip`), displays KPIs, patient timelines, threshold slider, and CSV export

---

## Slide 7 — Limitations & Future Work
- **Limitations:** Synthetic data simplifications; fixed 24h window; threshold sensitivity
- **Future Work:** Credentialed MIMIC-IV validation, Transformer/Attention Autoencoders, clinician-in-the-loop calibration
