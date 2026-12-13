# Model Architecture, Evaluation & Results Template

## LSTM Autoencoder Architecture (`src/lstm_autoencoder.py`)
- **Input:** `(window_size=24, n_features=6)` standardized vital-sign sequence
- **Encoder:** `LSTM(64, return_sequences=True)` → `Dropout(0.1)` → `LSTM(32, return_sequences=False)`
- **Bridge:** `RepeatVector(24)`
- **Decoder:** `LSTM(32, return_sequences=True)` → `Dropout(0.1)` → `LSTM(64, return_sequences=True)` → `TimeDistributed(Dense(6))`
- **Loss & Optimizer:** MAE reconstruction loss with Adam (`lr=1e-3`), `EarlyStopping`, `ReduceLROnPlateau`, and per-epoch Drive checkpointing.
- **Thresholding:** F1-optimal threshold selected on validation reconstruction errors (with normal-percentile fallback).

## Baseline Model (`src/baseline.py`)
- **Isolation Forest** (`n_estimators=200`) trained on sequence summary features (`mean`, `std`, `min`, `max`, `delta`) from the exact same normal training sequences.

## Observed Results (Synthetic EHR Dataset — Colab T4 GPU Run)

> **Dataset Notice:** These metrics were obtained on the **synthetic EHR dataset** (`25,326` rows across `150` patients; `8,410` normal training windows, `5,945` validation windows, `7,395` held-out test windows with `1,069` anomalous and `6,326` normal windows). They are **not** real-world clinical results.  
> **Hardware:** Google Colab NVIDIA T4 GPU (`/physical_device:GPU:0`), `40` epochs, calibrated validation threshold `0.494384` (`f1_optimal`, `val_f1=0.9623`).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LSTM Autoencoder | `0.9890` | `1.0000` | `0.9242` | `0.9606` | `0.9896` | `0.9801` |
| Isolation Forest | `0.9654` | `0.8774` | `0.8840` | `0.8807` | `0.9886` | `0.9598` |

### Confusion Matrices (Held-Out Test Set, `N = 7,395`)
- **LSTM Autoencoder:** `TN = 6,326`, `FP = 0`, `FN = 81`, `TP = 988`
- **Isolation Forest:** `TN = 6,194`, `FP = 132`, `FN = 124`, `TP = 945`
