"""Week 4 Day 3: Choose the Right Metrics, Confusion Matrix & docs/model_performance.md."""

from pathlib import Path
import sys
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

WEEK4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK4_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK4_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK4_DIR / "models"
TUNED_MODEL_PATH = MODELS_DIR / "tuned_model.pkl"
CM_PNG = MODELS_DIR / "confusion_matrix.png"
PERF_MD = WEEK4_DIR / "docs" / "model_performance.md"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    eng_df = engineer_features(df)
    X = eng_df.drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore").select_dtypes(include=[np.number])
    y = eng_df["target"]

    # Holdout split (note: tuned_model.pkl was retrained on full data on Day 2; evaluate & also disclose clearly)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit a fresh clone on X_train ONLY for unbiased holdout test evaluation
    from sklearn.base import clone
    full_tuned = joblib.load(TUNED_MODEL_PATH)
    eval_model = clone(full_tuned)
    eval_model.fit(X_train, y_train)

    y_pred = eval_model.predict(X_test)
    y_proba = eval_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec_benign = precision_score(y_test, y_pred, pos_label=1)
    rec_benign = recall_score(y_test, y_pred, pos_label=1)
    prec_malig = precision_score(y_test, y_pred, pos_label=0)
    rec_malig = recall_score(y_test, y_pred, pos_label=0)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    auc = roc_auc_score(y_test, y_proba)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Plot Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Malignant (0)", "Pred Benign (1)"],
        yticklabels=["True Malignant (0)", "True Benign (1)"],
        ax=ax,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title("Week 4 Day 3 — Confusion Matrix (Unbiased Test Split, n=114)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(CM_PNG, dpi=150)
    plt.close(fig)

    md = f"""# Model Performance Report — Week 4 Day 3

## Primary Metric Choice & Rationale
- **Problem Type:** Binary medical diagnostic classification (`0` = malignant, `1` = benign) with moderate class imbalance (`37.3%` malignant / `62.7%` benign).
- **Metric We Optimise For:** **Malignant Recall (Sensitivity to class `0`)** and **ROC-AUC** (secondary: **F1-score**).
- **Why:** Missing a malignant tumor (false negative for class `0` / predicting `1` when truly `0`) carries much higher clinical cost than a false positive requiring a follow-up biopsy. Accuracy alone hides asymmetric error costs.

## Unbiased Test-Set Metrics (`n={len(y_test)}`, 80/20 stratified split)
> Evaluated using an identical clone of `models/tuned_model.pkl` fit strictly on `X_train` (`n={len(X_train)}`) to avoid data leakage.

| Metric | Score | Interpretation |
|---|---:|---|
| **Accuracy** | `{acc:.4f}` | Overall percentage of correctly classified tumors |
| **ROC-AUC** | `{auc:.4f}` | Threshold-independent ranking separation between malignant & benign |
| **Precision (Benign=1)** | `{prec_benign:.4f}` | Share of predicted benign cases that are truly benign |
| **Recall (Benign=1)** | `{rec_benign:.4f}` | Share of actual benign cases caught |
| **F1-Score (Benign=1)** | `{f1:.4f}` | Harmonic mean of precision and recall |
| **Precision (Malignant=0)** | `{prec_malig:.4f}` | Share of malignant alerts that are genuinely malignant |
| **Recall (Malignant=0)** | `{rec_malig:.4f}` | **Critical metric:** share of actual malignant cases caught |

## Confusion Matrix Breakdown
- **True Malignant (`TN`, true=0, pred=0):** `{tn}`
- **False Benign (`FP`, true=0, pred=1 — missed malignancy risk):** `{fp}`
- **False Malignant (`FN`, true=1, pred=0 — follow-up biopsy):** `{fn}`
- **True Benign (`TP`, true=1, pred=1):** `{tp}`

![Confusion Matrix](../models/confusion_matrix.png)
"""
    PERF_MD.parent.mkdir(parents=True, exist_ok=True)
    PERF_MD.write_text(md, encoding="utf-8")

    print("=== Week 4 Day 3: Metrics & Confusion Matrix Complete ===")
    print(f"Accuracy={acc:.4f} | ROC-AUC={auc:.4f} | F1={f1:.4f} | Malignant Recall={rec_malig:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Saved: {CM_PNG}")
    print(f"Saved: {PERF_MD}")


if __name__ == "__main__":
    main()
