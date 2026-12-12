# Research Methodology

## Foundation Paper
This implementation is inspired by:
> Bhanja, S. N., Niu, H., Chen, Y., Omitaomu, O. A., Laurio, A., Trickey, A., ... & Nebeker, J. R. (2026). *Emerging Anomaly Detection Techniques for Electronic Health Records: A Survey*. Intelligence-Based Medicine, Article 100349. DOI: `10.1016/j.ibmed.2026.100349`.

This project does **not** claim to reproduce the original paper's experiments; instead, it translates the survey's core insights into an original, end-to-end multivariate time-series anomaly detection prototype.

## Core Design Principles
1. **Semi-Supervised Normality Modeling:** Clinical anomalies in EHRs are rare, heterogeneous, and often unlabeled. An LSTM Autoencoder trained exclusively on normal patient trajectories learns healthy temporal dynamics and flags deviations via elevated reconstruction error.
2. **Leakage-Safe Patient-Wise Splitting:** Splitting records randomly across time leaks a patient's personal baseline between train and test sets. All splits (`train`, `val`, `test`) are strictly disjoint by `patient_id`.
3. **Consistent Baseline Comparison:** An Isolation Forest baseline is trained on the exact same normal training patients and evaluated on the exact same validation/test sequences using summary temporal features.
4. **Human-in-the-Loop Clinical Framing:** Flagged windows are surfaced as decision-support alerts requiring human clinical review, never as autonomous diagnoses.
