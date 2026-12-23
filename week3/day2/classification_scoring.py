"""Week 3 Day 2: Add Classification/Scoring (RandomForest & GradientBoosting)."""

from datetime import date
from pathlib import Path
import sys
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

WEEK3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK3_DIR))

from preprocessing.pipeline import preprocess

DATA_PATH = WEEK3_DIR / "data" / "cleaned_dataset.csv"
SCORED_CSV = WEEK3_DIR / "data" / "scored_records.csv"
RESULTS_CSV = WEEK3_DIR / "models" / "results.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X, y, _ = preprocess(df, fit_scaler=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    rf_acc = accuracy_score(y_test, rf_preds)

    gb = GradientBoostingClassifier(random_state=42)
    gb.fit(X_train, y_train)
    gb_preds = gb.predict(X_test)
    gb_acc = accuracy_score(y_test, gb_preds)

    # Save scored records (using RandomForest predictions on full test set)
    scored = X_test.copy()
    scored["actual"] = y_test.values
    scored["predicted"] = rf_preds
    scored["prob_benign"] = rf_probs.round(4)
    scored.to_csv(SCORED_CSV, index=False)

    # Top 5 feature importances from RandomForest
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    top5 = imp.head(5).round(4)

    # Append rows to models/results.csv (preserving Day 1 baseline)
    results_df = pd.read_csv(RESULTS_CSV)
    results_df = results_df[~results_df["model_name"].isin(["RandomForestClassifier", "GradientBoostingClassifier"])]
    new_rows = pd.DataFrame(
        [
            {"model_name": "RandomForestClassifier", "metric_name": "accuracy", "score": round(float(rf_acc), 4), "date": date.today().isoformat()},
            {"model_name": "GradientBoostingClassifier", "metric_name": "accuracy", "score": round(float(gb_acc), 4), "date": date.today().isoformat()},
        ]
    )
    results_df = pd.concat([results_df, new_rows], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)

    print("=== Week 3 Day 2: Tree-Based Classification & Scoring ===")
    print(f"RandomForestClassifier     accuracy: {rf_acc:.4f}")
    print(f"GradientBoostingClassifier accuracy: {gb_acc:.4f}")
    print("\nTop 5 Most Important Features (RandomForest):")
    print(top5.to_string())
    print(f"\nSaved: {SCORED_CSV}")
    print(f"Updated: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
