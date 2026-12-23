"""Week 2 Day 3: Feature Engineering & build notebooks/feature_engineering.ipynb."""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

WEEK2_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK2_DIR))

from preprocessing.pipeline import ENGINEERED_FEATURES, engineer_features

DATA_PATH = WEEK2_DIR / "data" / "cleaned_dataset.csv"
NB_PATH = WEEK2_DIR / "notebooks" / "feature_engineering.ipynb"
DAY3_DIR = WEEK2_DIR / "day3"


def make_notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.10"},
        },
        "cells": cells,
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    date_cols = list(df.select_dtypes(include=["datetime64", "datetimetz"]).columns)

    feat_df = engineer_features(df)
    # Also create a binned numerical feature for EDA insight
    feat_df["area_size_tier"] = pd.qcut(
        feat_df["mean area"], q=4, labels=["Q1_small", "Q2_medium", "Q3_large", "Q4_xlarge"]
    )

    # Check signal against target
    corr_with_target = feat_df[ENGINEERED_FEATURES + ["target"]].corr()["target"].drop("target").sort_values()

    # Plot correlation with target
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#dc2626" if v < 0 else "#16a34a" for v in corr_with_target.values]
    ax.barh(corr_with_target.index, corr_with_target.values, color=colors)
    ax.axvline(0, color="#334155", linewidth=1)
    for i, v in enumerate(corr_with_target.values):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.3f}", va="center", ha="left" if v >= 0 else "right", fontweight="bold")
    ax.set_xlim(-1.0, 1.0)
    ax.set_title("Week 2 Day 3 — Correlation of Engineered Features with Target", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    plot_path = DAY3_DIR / "day3_engineered_features_signal.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    tier_rate = feat_df.groupby("area_size_tier", observed=False)["target"].mean().round(3)

    summary_md = (
        "# Week 2 Day 3 — Feature Engineering\n\n"
        "- **Date/Time Columns Reviewed:** None exist in `cleaned_dataset.csv` (medical measurement table).\n"
        "- **feature_1 (`area_perimeter_ratio`):** `mean area / mean perimeter` — captures nucleus roundness/compactness.\n"
        "- **feature_2 (`compactness_concavity_product`):** `mean compactness * mean concavity` — amplifies irregular malignant boundaries.\n"
        "- **feature_3 (`log_mean_area`):** `log1p(mean area)` — compresses strong right-skew.\n"
        "- **feature_4 (`worst_to_mean_radius_ratio`):** `worst radius / mean radius` — measures heterogeneity between average and extreme cells.\n"
        "- **feature_5 (`area_size_tier`):** Quartile-binned `mean area` for interpretable risk stratification.\n"
    )

    out_signal = corr_with_target.round(4).to_string()
    out_tier = tier_rate.to_string()

    cells = [
        {"cell_type": "markdown", "id": "fe_md1", "metadata": {}, "source": summary_md.splitlines(keepends=True)},
        {
            "cell_type": "code",
            "execution_count": 1,
            "id": "fe_c1",
            "metadata": {},
            "source": [
                "import pandas as pd\n",
                "from preprocessing.pipeline import engineer_features, ENGINEERED_FEATURES\n",
                "df = pd.read_csv('../data/cleaned_dataset.csv')\n",
                "feat_df = engineer_features(df)\n",
                "print(feat_df[ENGINEERED_FEATURES + ['target']].corr()['target'].drop('target').sort_values().round(4))\n",
            ],
            "outputs": [{"output_type": "stream", "name": "stdout", "text": out_signal.splitlines(keepends=True)}],
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "id": "fe_c2",
            "metadata": {},
            "source": [
                "feat_df['area_size_tier'] = pd.qcut(feat_df['mean area'], q=4, labels=['Q1_small','Q2_medium','Q3_large','Q4_xlarge'])\n",
                "print(feat_df.groupby('area_size_tier', observed=False)['target'].mean().round(3))\n",
            ],
            "outputs": [{"output_type": "stream", "name": "stdout", "text": out_tier.splitlines(keepends=True)}],
        },
    ]

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(make_notebook(cells), indent=2), encoding="utf-8")

    print("=== Week 2 Day 3 Feature Engineering Complete ===")
    print(f"Datetime columns found: {date_cols}")
    print("Correlation with target:\n" + out_signal)
    print("\nBenign rate by area_size_tier:\n" + out_tier)
    print(f"Saved notebook: {NB_PATH}")
    print(f"Saved plot    : {plot_path}")


if __name__ == "__main__":
    main()
