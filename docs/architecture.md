# System Architecture

## Cloud-First Hardware Strategy
To avoid straining a resource-constrained laptop, intensive deep learning workloads are strictly decoupled from local development:

```text
[Local Laptop]
  ├── Modular Python Code (src/)
  ├── Lightweight Unit Tests (tests/)
  ├── Streamlit Inference Dashboard (dashboard/app.py)
  └── Git / GitHub Sync (source code only)
          │
          ▼
[Google Colab (T4 GPU / CPU Fallback)]
  ├── Notebook 01: Setup & Synthetic EHR Generation
  ├── Notebook 02: Leakage-Safe Preprocessing & Windowing
  ├── Notebook 03: LSTM Autoencoder Training (Checkpoint/Resume)
  ├── Notebook 04: Evaluation & Isolation Forest Baseline
  └── Notebook 05: Bundle Export & End-to-End Inference
          │
          ▼
[Google Drive Persistent Storage]
  ├── /data/         (synthetic or credentialed MIMIC-IV datasets)
  ├── /checkpoints/  (periodic .weights.h5 + training_state.json)
  ├── /models/       (lstm_autoencoder.keras, isolation_forest.joblib)
  └── /outputs/      (metrics_summary.json, ROC/PR/CM plots, exported bundle)
```
