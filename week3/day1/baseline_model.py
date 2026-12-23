"""Week 3 Day 1: Add Baseline Model (LogisticRegression)."""

from datetime import date
from pathlib import Path
import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

WEEK3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK3_DIR))

from preprocessing.pipeline import preprocess

DATA_PATH = WEEK3_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK3_DIR / "models"
PRED_CSV = MODELS_DIR / "linear_predictions.csv"
RESULTS_CSV = MODELS_DIR / "results.csv"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X, y, _ = preprocess(df, fit_scaler=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Simple baseline model (< 5 lines of sklearn)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)

    pred_df = pd.DataFrame(
        {"actual": y_test.values, "predicted": preds, "prob_benign": probs.round(4)}
    )
    pred_df.to_csv(PRED_CSV, index=False)

    results_df = pd.DataFrame(
        [
            {
                "model_name": "LogisticRegression_Baseline",
                "metric_name": "accuracy",
                "score": round(float(acc), 4),
                "date": date.today().isoformat(),
            }
        ]
    )
    results_df.to_csv(RESULTS_CSV, index=False)

    print("=== Week 3 Day 1: Baseline Model ===")
    print(f"Accuracy: {acc:.4f}")
    print("\n5-row sample predictions vs actuals:")
    print(pred_df.head(5).to_string(index=False))
    print(f"\nSaved: {PRED_CSV}")
    print(f"Saved: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
