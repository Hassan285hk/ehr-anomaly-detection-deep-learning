# Final Research Report Outline

1. **Title & Abstract**
   - Deep Learning-Based Anomaly Detection in Electronic Health Records Using LSTM Autoencoders
2. **Introduction & Motivation**
   - Challenges in EHR monitoring (multivariate temporal dependencies, class imbalance, noise)
   - Summary of Bhanja et al. (2026) survey findings
3. **System Architecture & Cloud-First Workflow**
   - Google Colab GPU training + Drive checkpointing + Streamlit inference dashboard
4. **Dataset & Leakage-Safe Preprocessing**
   - Synthetic EHR generator design (`is_synthetic=True`) and MIMIC-IV credentialed pathway
   - Deduplication, patient-wise imputation, training-only scaling, chronological windowing
5. **Methodology**
   - LSTM Autoencoder architecture & reconstruction-error thresholding
   - Isolation Forest baseline on identical splits
6. **Experimental Evaluation**
   - Precision, Recall, F1-score, ROC-AUC, PR-AUC, Confusion Matrix
   - Reconstruction error distribution & ROC/PR curve analysis
7. **Limitations**
   - Synthetic data cannot capture full clinical complexity or comorbidities
   - Fixed-width sliding windows may miss ultra-long-range clinical drift
   - Threshold sensitivity across diverse patient populations
8. **Future Work**
   - Validation on credentialed MIMIC-IV cohorts
   - Attention-based / Transformer Autoencoders and uncertainty quantification
   - Integration with clinician feedback loops
