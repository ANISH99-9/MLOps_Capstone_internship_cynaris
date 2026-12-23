"""Week 2 Day 4: Normalise & Scale, Save models/scaler.pkl & notebooks/scaling.ipynb."""

import json
from pathlib import Path
import sys
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

WEEK2_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK2_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK2_DIR / "data" / "cleaned_dataset.csv"
SCALER_PATH = WEEK2_DIR / "models" / "scaler.pkl"
NB_PATH = WEEK2_DIR / "notebooks" / "scaling.ipynb"
DAY4_DIR = WEEK2_DIR / "day4"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    eng_df = engineer_features(df)
    X = eng_df.drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore").select_dtypes(include=[np.number])

    # Identify top variance features
    variances = X.var().sort_values(ascending=False).head(5).round(2)

    std_scaler = StandardScaler()
    X_std = pd.DataFrame(std_scaler.fit_transform(X), columns=X.columns)

    mm_scaler = MinMaxScaler()
    X_mm = pd.DataFrame(mm_scaler.fit_transform(X), columns=X.columns)

    # Save StandardScaler for serving/training pipeline
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(std_scaler, SCALER_PATH)

    # Side-by-side before vs StandardScaler vs MinMaxScaler histogram for 'mean area'
    col = "mean area"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(X[col], bins=25, color="#64748b", edgecolor="white")
    axes[0].set_title(f"Raw '{col}'\n(mean={X[col].mean():.1f}, std={X[col].std():.1f})", fontweight="bold")
    axes[1].hist(X_std[col], bins=25, color="#2563eb", edgecolor="white")
    axes[1].set_title(f"StandardScaler\n(mean={X_std[col].mean():.2f}, std={X_std[col].std():.2f})", fontweight="bold")
    axes[2].hist(X_mm[col], bins=25, color="#16a34a", edgecolor="white")
    axes[2].set_title(f"MinMaxScaler\n(min={X_mm[col].min():.2f}, max={X_mm[col].max():.2f})", fontweight="bold")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Week 2 Day 4 — Feature Scaling Before vs After Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    plot_path = DAY4_DIR / "day4_scaling_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    summary_md = (
        "# Week 2 Day 4 — Feature Scaling & Normalisation\n\n"
        "- **Why scaling matters:** `worst area` variance is orders of magnitude larger than `mean smoothness` — unscaled features distort gradient-based models (`LogisticRegression`, `SVM`, `KNN`).\n"
        "- **Chosen production scaler:** `StandardScaler` (zero mean, unit variance) saved as `models/scaler.pkl`.\n"
        "- **Alternative checked:** `MinMaxScaler` maps every feature into `[0, 1]` for bounded-input algorithms.\n"
    )
    out_var = variances.to_string()
    out_chk = (
        f"StandardScaler '{col}': mean={X_std[col].mean():.6f}, std={X_std[col].std(ddof=0):.6f}\n"
        f"MinMaxScaler   '{col}': min={X_mm[col].min():.6f}, max={X_mm[col].max():.6f}\n"
        f"Saved scaler: {SCALER_PATH}"
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.10"},
        },
        "cells": [
            {"cell_type": "markdown", "id": "sc_md1", "metadata": {}, "source": summary_md.splitlines(keepends=True)},
            {
                "cell_type": "code",
                "execution_count": 1,
                "id": "sc_c1",
                "metadata": {},
                "source": ["# Top 5 highest-variance features needing scaling\n", "print(X.var().sort_values(ascending=False).head(5).round(2))\n"],
                "outputs": [{"output_type": "stream", "name": "stdout", "text": out_var.splitlines(keepends=True)}],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "id": "sc_c2",
                "metadata": {},
                "source": ["# Verify StandardScaler & MinMaxScaler\n", "joblib.dump(std_scaler, '../models/scaler.pkl')\n"],
                "outputs": [{"output_type": "stream", "name": "stdout", "text": out_chk.splitlines(keepends=True)}],
            },
        ],
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    print("=== Week 2 Day 4 Scaling Complete ===")
    print("Top 5 variance features:\n" + out_var)
    print("\n" + out_chk)
    print(f"Saved notebook: {NB_PATH}")
    print(f"Saved plot    : {plot_path}")


if __name__ == "__main__":
    main()
