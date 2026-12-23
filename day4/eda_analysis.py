"""W1D4 Practical Tasks: Exploratory Data Analysis (EDA).

Tasks covered:
1. Run df.describe(), df.info(), df.isnull().sum() on data/sample_dataset.csv.
2. Plot:
   - Distribution of numeric columns (docs/day4_distributions.png)
   - Correlation heatmap (docs/day4_correlation_heatmap.png)
   - Top-10 category counts (docs/day4_top_categories.png)
3. Support the 5 observations & 200-word EDA narrative saved in docs/day4_eda_narrative.md.
"""

from pathlib import Path
import io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "sample_dataset.csv"
INDIAN_DATA_PATH = ROOT_DIR / "data" / "indian_retail_sales.csv"
DOCS_DIR = ROOT_DIR / "docs"


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("=== 1. df.info() ===")
    buf = io.StringIO()
    df.info(buf=buf)
    print(buf.getvalue())

    print("=== 2. df.describe() (First 8 numeric columns) ===")
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "target"]
    print(df[num_cols[:8]].describe().round(3).to_string())

    print("\n=== 3. df.isnull().sum() ===")
    missing = df.isnull().sum()
    print(f"Total missing values across all columns: {missing.sum()}")
    print("Target distribution (0=malignant, 1=benign):")
    print(df["diagnosis"].value_counts().to_string())

    # Plot 1: Distribution of key numeric columns (10 mean features)
    mean_cols = [c for c in df.columns if c.startswith("mean ")][:10]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for ax, col in zip(axes.flat, mean_cols):
        sns.histplot(df[col], kde=True, ax=ax, color="#2563eb", edgecolor="white", bins=25)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Day 4 EDA — Distribution of Key Numeric Features (Breast Cancer Dataset)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    dist_path = DOCS_DIR / "day4_distributions.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {dist_path.relative_to(ROOT_DIR)}")

    # Plot 2: Correlation heatmap (10 mean features + target)
    corr_cols = mean_cols + ["target"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Day 4 EDA — Feature Correlation Heatmap", fontsize=13, fontweight="bold")
    fig.tight_layout()
    heatmap_path = DOCS_DIR / "day4_correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {heatmap_path.relative_to(ROOT_DIR)}")

    # Plot 3: Top-10 category counts (using city from Indian dataset + diagnosis/radius buckets)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    radius_counts = df["radius_bucket"].value_counts().head(10)
    sns.barplot(x=radius_counts.values, y=radius_counts.index, hue=radius_counts.index, legend=False, palette="viridis", ax=ax1)
    ax1.set_title("Sample Dataset: Radius Bucket Counts", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Count")

    if INDIAN_DATA_PATH.exists():
        ind_df = pd.read_csv(INDIAN_DATA_PATH)
        city_counts = ind_df["city"].value_counts().head(10)
        sns.barplot(x=city_counts.values, y=city_counts.index, hue=city_counts.index, legend=False, palette="mako", ax=ax2)
        ax2.set_title("Indian Retail Dataset: Top-10 City Order Counts", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Orders")
    else:
        diag_counts = df["diagnosis"].value_counts()
        sns.barplot(x=diag_counts.values, y=diag_counts.index, hue=diag_counts.index, legend=False, palette="mako", ax=ax2)
        ax2.set_title("Sample Dataset: Diagnosis Counts", fontsize=12, fontweight="bold")

    fig.suptitle("Day 4 EDA — Top Category Counts", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    cat_path = DOCS_DIR / "day4_top_categories.png"
    fig.savefig(cat_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {cat_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
