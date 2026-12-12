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

## Results Template (Populate After Running Notebook 04 in Google Colab)

> Do not fabricate metrics. Record only observed outputs from `outputs/metrics_summary.json`.

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LSTM Autoencoder | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* |
| Isolation Forest | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* | *TBD (Colab)* |
