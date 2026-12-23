"""Week 4 Day 2: Hyperparameter Tuning with RandomizedSearchCV(n_iter=20, cv=5)."""

from datetime import date
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WEEK4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK4_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK4_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK4_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
TUNED_MODEL_PATH = MODELS_DIR / "tuned_model.pkl"
RESULTS_CSV = MODELS_DIR / "results.csv"
MODEL_CARD_MD = MODELS_DIR / "model_card.md"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    eng_df = engineer_features(df)
    X = eng_df.drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore").select_dtypes(include=[np.number])
    y = eng_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    base_model = joblib.load(BEST_MODEL_PATH)
    clf_type = type(base_model.named_steps["clf"]).__name__

    if isinstance(base_model.named_steps["clf"], LogisticRegression):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=42))])
        param_dist = {
            "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs", "liblinear", "saga"],
            "clf__class_weight": [None, "balanced"],
        }
    else:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=42))])
        param_dist = {
            "clf__n_estimators": [100, 200, 300, 400],
            "clf__max_depth": [None, 5, 10, 15, 20],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2"],
        }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=20,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_params = search.best_params_
    best_cv_score = float(search.best_score_)
    test_acc = float(search.best_estimator_.score(X_test, y_test))

    # Retrain tuned pipeline on full dataset for production serving
    tuned_full = search.best_estimator_
    tuned_full.fit(X, y)
    joblib.dump(tuned_full, TUNED_MODEL_PATH)

    # Also record in results.csv
    results_df = pd.read_csv(RESULTS_CSV)
    results_df = results_df[results_df["model_name"] != "TunedModel_RandomizedSearch"]
    new_rows = pd.DataFrame(
        [
            {"model_name": "TunedModel_RandomizedSearch", "metric_name": "cv5_roc_auc", "score": round(best_cv_score, 4), "date": date.today().isoformat()},
            {"model_name": "TunedModel_RandomizedSearch", "metric_name": "test_accuracy", "score": round(test_acc, 4), "date": date.today().isoformat()},
        ]
    )
    results_df = pd.concat([results_df, new_rows], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)

    # Append tuning update to model_card.md
    params_md = "\n".join(f"- `{k}`: `{v}`" for k, v in best_params.items())
    update_section = f"""
---

## Week 4 Day 2 — Hyperparameter Tuning Update
- **Base Estimator:** `{clf_type}`
- **Search Strategy:** `RandomizedSearchCV(n_iter=20, cv=5, scoring="roc_auc")`
- **Best CV ROC-AUC:** **{best_cv_score:.4f}**
- **Holdout Test Accuracy:** **{test_acc:.4f}**
- **Saved Artifact:** `models/tuned_model.pkl` (retrained on 100% cleaned data, `n={len(X)}`)

### Best Parameters
{params_md}
"""
    existing = MODEL_CARD_MD.read_text(encoding="utf-8") if MODEL_CARD_MD.exists() else "# Model Card\n"
    if "## Week 4 Day 2 — Hyperparameter Tuning Update" in existing:
        existing = existing.split("---\n\n## Week 4 Day 2 — Hyperparameter Tuning Update")[0].rstrip() + "\n"
    MODEL_CARD_MD.write_text(existing + update_section, encoding="utf-8")

    print("=== Week 4 Day 2: Hyperparameter Tuning Complete ===")
    print(f"Estimator          : {clf_type}")
    print(f"Best params        : {best_params}")
    print(f"Best CV ROC-AUC    : {best_cv_score:.4f}")
    print(f"Test Accuracy      : {test_acc:.4f}")
    print(f"Saved tuned model  : {TUNED_MODEL_PATH}")
    print(f"Updated model card : {MODEL_CARD_MD}")


if __name__ == "__main__":
    main()
