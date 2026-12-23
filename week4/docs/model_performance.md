# Model Performance Report — Week 4 Day 3

## Primary Metric Choice & Rationale
- **Problem Type:** Binary medical diagnostic classification (`0` = malignant, `1` = benign) with moderate class imbalance (`37.3%` malignant / `62.7%` benign).
- **Metric We Optimise For:** **Malignant Recall (Sensitivity to class `0`)** and **ROC-AUC** (secondary: **F1-score**).
- **Why:** Missing a malignant tumor (false negative for class `0` / predicting `1` when truly `0`) carries much higher clinical cost than a false positive requiring a follow-up biopsy. Accuracy alone hides asymmetric error costs.

## Unbiased Test-Set Metrics (`n=114`, 80/20 stratified split)
> Evaluated using an identical clone of `models/tuned_model.pkl` fit strictly on `X_train` (`n=455`) to avoid data leakage.

| Metric | Score | Interpretation |
|---|---:|---|
| **Accuracy** | `0.9649` | Overall percentage of correctly classified tumors |
| **ROC-AUC** | `0.9974` | Threshold-independent ranking separation between malignant & benign |
| **Precision (Benign=1)** | `0.9857` | Share of predicted benign cases that are truly benign |
| **Recall (Benign=1)** | `0.9583` | Share of actual benign cases caught |
| **F1-Score (Benign=1)** | `0.9718` | Harmonic mean of precision and recall |
| **Precision (Malignant=0)** | `0.9318` | Share of malignant alerts that are genuinely malignant |
| **Recall (Malignant=0)** | `0.9762` | **Critical metric:** share of actual malignant cases caught |

## Confusion Matrix Breakdown
- **True Malignant (`TN`, true=0, pred=0):** `41`
- **False Benign (`FP`, true=0, pred=1 — missed malignancy risk):** `1`
- **False Malignant (`FN`, true=1, pred=0 — follow-up biopsy):** `3`
- **True Benign (`TP`, true=1, pred=1):** `69`

![Confusion Matrix](../models/confusion_matrix.png)
