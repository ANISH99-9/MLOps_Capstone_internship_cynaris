"""Week 3 Day 4: Compare Models, Retrain Best Model on Full Dataset & Write Model Card."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

WEEK3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK3_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK3_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK3_DIR / "models"
RESULTS_CSV = MODELS_DIR / "results.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_CARD_MD = MODELS_DIR / "model_card.md"


def build_estimator(name: str):
    if name == "LogisticRegression_Baseline":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    if name == "RandomForestClassifier":
        return Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    if name == "GradientBoostingClassifier":
        return Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(random_state=42))])
    if name == "DecisionTreeClassifier_d5":
        return Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))])
    raise ValueError(f"Unknown model name: {name}")


def main() -> None:
    results_df = pd.read_csv(RESULTS_CSV).sort_values("score", ascending=False)
    best_row = results_df.iloc[0]
    best_name = str(best_row["model_name"])
    best_score = float(best_row["score"])

    # Load full cleaned dataset & apply feature engineering (raw unscaled -> Pipeline handles scaling!)
    df = pd.read_csv(DATA_PATH)
    eng_df = engineer_features(df)
    X_full = eng_df.drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore").select_dtypes(include=[np.number])
    y_full = eng_df["target"]

    best_pipeline = build_estimator(best_name)
    best_pipeline.fit(X_full, y_full)

    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    table_rows = "\n".join(
        f"| `{r['model_name']}` | `{r['metric_name']}` | **{r['score']:.4f}** | {r['date']} |"
        for _, r in results_df.iterrows()
    )

    card_text = f"""# Model Card — Week 3 Best Model Candidate

## Summary
- **Selected Model:** `{best_name}` (wrapped in `StandardScaler` + classifier `Pipeline`)
- **Artifact Path:** `models/best_model.pkl` (`joblib` serialized)
- **Best Holdout Accuracy:** **{best_score:.4f}** (`{best_row['metric_name']}`)
- **Training Data:** `data/cleaned_dataset.csv` — Breast Cancer Wisconsin Diagnostic dataset (`{len(X_full)}` rows × `{X_full.shape[1]}` numeric & engineered features)
- **Target Variable:** `target` (`0` = malignant, `1` = benign)

## Model Comparison (`models/results.csv`)

| Model | Metric | Score | Date |
|---|---|---:|---|
{table_rows}

## Retraining Strategy
The winning model was retrained on **100% of the cleaned dataset (`n={len(X_full)}`)** inside a scikit-learn `Pipeline` containing `StandardScaler` so inference accepts raw engineered feature vectors with zero train/serve skew.

## Known Limitations
1. **Small Dataset Size (`n=569`):** Performance may vary on external clinical cohorts or imaging devices outside the Wisconsin study.
2. **Moderate Class Imbalance:** `62.7%` benign vs `37.3%` malignant — Week 4 adds cross-validation, recall/precision analysis, and confusion matrices.
3. **High Feature Collinearity:** Geometric features (`mean radius`, `mean perimeter`, `mean area`) correlate above `0.98`; regularization and drift monitoring are important.
4. **Research/Educational Scope:** Not cleared for clinical diagnosis; predictions require medical review.
"""
    MODEL_CARD_MD.write_text(card_text, encoding="utf-8")

    print("=== Week 3 Day 4: Best Model Selected & Saved ===")
    print(results_df.to_string(index=False))
    print(f"\nBest model  : {best_name} (score={best_score:.4f})")
    print(f"Saved model : {BEST_MODEL_PATH}")
    print(f"Saved card  : {MODEL_CARD_MD}")


if __name__ == "__main__":
    main()
