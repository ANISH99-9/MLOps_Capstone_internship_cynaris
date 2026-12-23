"""W1D5 Practical & Project Tasks: MLflow Run, FastAPI /health Check & Week 1 Output Visualisation.

Generates:
- results/week1_results.csv (model evaluation metrics tracked in MLflow)
- docs/week1_output.png     (4-panel summary visual combining metrics, class balance, feature distribution, and endpoint status)
"""

from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
from app import app
from src.train_pipeline import run_week1_training_pipeline


def main() -> None:
    print("=== 1. Running MLflow Training Pipeline ===")
    records = run_week1_training_pipeline()
    results_df = pd.DataFrame(records)
    print(results_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].to_string(index=False))

    print("\n=== 2. Verifying FastAPI /health & /data/preview Endpoints ===")
    client = TestClient(app)
    health_resp = client.get("/health")
    print(f"GET /health       -> HTTP {health_resp.status_code} | {health_resp.json()}")
    assert health_resp.status_code == 200, "Health endpoint must return HTTP 200"

    preview_resp = client.get("/data/preview?rows=5")
    print(f"GET /data/preview -> HTTP {preview_resp.status_code} | rows={preview_resp.json()['rows']}, cols={preview_resp.json()['columns_count']}")
    assert preview_resp.status_code == 200, "Preview endpoint must return HTTP 200"

    print("\n=== 3. Generating docs/week1_output.png ===")
    df = pd.read_csv(config.SAMPLE_DATASET_PATH)
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel 1: Model metric comparison bar chart
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    melted = results_df.melt(id_vars=["model"], value_vars=metric_cols, var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="Metric", y="Score", hue="model", palette=["#2563eb", "#16a34a"], ax=axes[0, 0])
    axes[0, 0].set_ylim(0.85, 1.02)
    axes[0, 0].set_title("MLflow Tracked Model Comparison", fontweight="bold")
    axes[0, 0].legend(title="Model", loc="lower right")
    axes[0, 0].grid(axis="y", alpha=0.3)

    # Panel 2: Diagnosis target distribution
    diag_counts = df["diagnosis"].value_counts()
    colors = ["#16a34a" if lbl == "benign" else "#dc2626" for lbl in diag_counts.index]
    bars = axes[0, 1].bar(diag_counts.index, diag_counts.values, color=colors, edgecolor="white", width=0.55)
    for bar, val in zip(bars, diag_counts.values):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, val + 6, f"{val} ({val / len(df):.1%})", ha="center", fontweight="bold")
    axes[0, 1].set_ylim(0, max(diag_counts.values) * 1.18)
    axes[0, 1].set_title("Dataset Target Balance (n=569)", fontweight="bold")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].grid(axis="y", alpha=0.3)

    # Panel 3: Feature distribution by diagnosis (mean radius)
    sns.kdeplot(data=df, x="mean radius", hue="diagnosis", fill=True, alpha=0.4, palette={"benign": "#16a34a", "malignant": "#dc2626"}, ax=axes[1, 0])
    axes[1, 0].set_title("Mean Radius Distribution by Diagnosis", fontweight="bold")
    axes[1, 0].grid(alpha=0.3)

    # Panel 4: System & Pipeline Summary Box
    axes[1, 1].axis("off")
    best_row = results_df.sort_values("roc_auc", ascending=False).iloc[0]
    summary_text = (
        "Week 1 MLOps Capstone — Output Evidence\n"
        "---------------------------------------\n"
        f"Dataset      : sample_dataset.csv ({df.shape[0]} rows, {df.shape[1]} cols)\n"
        f"Best Model   : {best_row['model']}\n"
        f"Accuracy     : {best_row['accuracy']:.4f}\n"
        f"F1 Score     : {best_row['f1_score']:.4f}\n"
        f"ROC-AUC      : {best_row['roc_auc']:.4f}\n"
        f"MLflow Run   : {best_row['run_id'][:12]}...\n"
        f"Experiment   : {config.MLFLOW_EXPERIMENT_NAME}\n"
        f"FastAPI      : GET /health -> HTTP {health_resp.status_code} (healthy)\n"
        f"Data Preview : GET /data/preview -> HTTP {preview_resp.status_code}\n"
        f"Results CSV  : results/week1_results.csv"
    )
    axes[1, 1].text(
        0.04, 0.5, summary_text,
        family="monospace", fontsize=10.5, va="center",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.5),
    )

    fig.suptitle("Week 1 MLOps Capstone — First End-to-End Output", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(config.WEEK1_OUTPUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved visual output: {config.WEEK1_OUTPUT_PNG.relative_to(ROOT_DIR)}")
    print(f"Saved metrics CSV  : {config.RESULTS_CSV_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
