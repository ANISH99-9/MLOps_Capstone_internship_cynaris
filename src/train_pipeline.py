"""Key Module 3: End-to-end scikit-learn training pipeline with MLflow experiment tracking."""

from pathlib import Path
from typing import Any, Dict, List
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.data_loader import load_csv_dataset
from src.preprocessing import clean_dataframe, split_features_target


def run_week1_training_pipeline(
    dataset_path: Path = config.SAMPLE_DATASET_PATH,
    results_csv_path: Path = config.RESULTS_CSV_PATH,
) -> List[Dict[str, Any]]:
    """Train baseline ML models, log runs to MLflow, and export evaluation metrics CSV."""
    df = load_csv_dataset(dataset_path)
    df_clean = clean_dataframe(df)

    # Drop human-readable label/bucket columns so only true measurement features are used
    X, y = split_features_target(
        df_clean,
        target_col="target",
        drop_cols=["diagnosis", "radius_bucket"],
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    models = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("clf", RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE)),
            ]
        ),
    }

    records: List[Dict[str, Any]] = []

    for model_name, pipeline in models.items():
        with mlflow.start_run(run_name=f"week1_{model_name.lower()}") as run:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred)), 4),
                "recall": round(float(recall_score(y_test, y_pred)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            }

            mlflow.log_params(
                {
                    "model_name": model_name,
                    "n_rows": len(df_clean),
                    "n_features": X.shape[1],
                    "test_size": config.TEST_SIZE,
                    "random_state": config.RANDOM_STATE,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            records.append(
                {
                    "run_id": run.info.run_id,
                    "model": model_name,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": X.shape[1],
                    **metrics,
                }
            )

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(results_csv_path, index=False)
    return records


if __name__ == "__main__":
    results = run_week1_training_pipeline()
    print("=== Week 1 MLflow Training Results ===")
    for row in results:
        print(row)
