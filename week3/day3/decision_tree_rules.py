"""Week 3 Day 3: Add Decision Tree Rules & Feature Importances Plot."""

from datetime import date
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

WEEK3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK3_DIR))

from preprocessing.pipeline import preprocess

DATA_PATH = WEEK3_DIR / "data" / "cleaned_dataset.csv"
MODELS_DIR = WEEK3_DIR / "models"
RULES_TXT = MODELS_DIR / "decision_tree_rules.txt"
IMP_PNG = MODELS_DIR / "feature_importances.png"
RESULTS_CSV = MODELS_DIR / "results.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X, y, _ = preprocess(df, fit_scaler=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree.fit(X_train, y_train)
    preds = tree.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Export human-readable tree rules
    rules_text = export_text(tree, feature_names=list(X.columns))
    RULES_TXT.write_text(rules_text, encoding="utf-8")

    # Plot top 15 feature importances
    imp = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=True)
    imp_nonzero = imp[imp > 0].tail(15)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp_nonzero.index, imp_nonzero.values, color="#2563eb")
    ax.set_title("Week 3 Day 3 — Decision Tree (max_depth=5) Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance Score (Gini)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMP_PNG, dpi=150)
    plt.close(fig)

    # Append score to models/results.csv
    results_df = pd.read_csv(RESULTS_CSV)
    results_df = results_df[results_df["model_name"] != "DecisionTreeClassifier_d5"]
    new_row = pd.DataFrame(
        [
            {
                "model_name": "DecisionTreeClassifier_d5",
                "metric_name": "accuracy",
                "score": round(float(acc), 4),
                "date": date.today().isoformat(),
            }
        ]
    )
    results_df = pd.concat([results_df, new_row], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)

    print("=== Week 3 Day 3: Decision Tree Rules ===")
    print(f"DecisionTreeClassifier (max_depth=5) accuracy: {acc:.4f}")
    print(f"Saved rules: {RULES_TXT} ({len(rules_text.splitlines())} lines)")
    print(f"Saved plot : {IMP_PNG}")
    print(f"Updated    : {RESULTS_CSV}")


if __name__ == "__main__":
    main()
