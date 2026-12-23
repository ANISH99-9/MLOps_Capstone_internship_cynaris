"""Week 4 Day 1: 5-Fold Cross-Validation & Learning Curve."""

from datetime import date
from pathlib import Path
import sys
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve

WEEK4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK4_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK4_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK4_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
RESULTS_CSV = MODELS_DIR / "results.csv"
LC_PNG = MODELS_DIR / "learning_curve.png"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    eng_df = engineer_features(df)
    X = eng_df.drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore").select_dtypes(include=[np.number])
    y = eng_df["target"]

    model = joblib.load(BEST_MODEL_PATH)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_out = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    print("=== Week 4 Day 1: 5-Fold Cross-Validation ===")
    new_rows = []
    for metric in scoring:
        vals = cv_out[f"test_{metric}"]
        mean_v, std_v = float(vals.mean()), float(vals.std())
        print(f"  {metric:<10}: {mean_v:.4f} +/- {std_v:.4f}")
        new_rows.append(
            {
                "model_name": "BestModel_CV5",
                "metric_name": f"cv5_{metric}_mean",
                "score": round(mean_v, 4),
                "date": date.today().isoformat(),
            }
        )

    # Append CV scores to models/results.csv
    results_df = pd.read_csv(RESULTS_CSV)
    results_df = results_df[results_df["model_name"] != "BestModel_CV5"]
    results_df = pd.concat([results_df, pd.DataFrame(new_rows)], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)

    # Plot Learning Curve
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring="accuracy", train_sizes=np.linspace(0.15, 1.0, 8), n_jobs=-1
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean, val_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, "o-", color="#2563eb", label="Training Accuracy")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#2563eb")
    ax.plot(train_sizes, val_mean, "s-", color="#16a34a", label="5-Fold CV Accuracy")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#16a34a")
    ax.set_title("Week 4 Day 1 — Learning Curve (Best Model)", fontweight="bold")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.85, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(LC_PNG, dpi=150)
    plt.close(fig)

    print(f"Saved learning curve: {LC_PNG}")
    print(f"Updated results CSV : {RESULTS_CSV}")


if __name__ == "__main__":
    main()
