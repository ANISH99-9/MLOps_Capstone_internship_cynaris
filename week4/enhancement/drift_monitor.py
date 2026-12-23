"""Week 4 Day 4: Enhancement Sub-Task 1 — Automated Data Drift Detection (Evidently AI).

Sub-task 1 (IMPLEMENTED):
    Compare reference training data against a production/simulated batch using Evidently AI,
    save HTML report + JSON summary, and evaluate the retraining trigger flag.

TODO (Sub-task 2 — Automated Retraining Hook):
    Connect `retraining_required=True` to trigger `week4/day2/hyperparameter_tuning.py`
    and compare candidate recall/ROC-AUC against the active model before swapping artifacts.

TODO (Sub-task 3 — MLflow Promotion & Alerting):
    Register validated candidate models in MLflow Model Registry and send Slack/email
    notifications containing the drift report link and metric delta.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

WEEK4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK4_DIR))

from preprocessing.pipeline import engineer_features

DATA_PATH = WEEK4_DIR / "data" / "cleaned_dataset.csv"
REPORT_HTML = WEEK4_DIR / "docs" / "drift_report.html"
SUMMARY_JSON = WEEK4_DIR / "docs" / "drift_summary.json"
DRIFT_SHARE_THRESHOLD = 0.30


def simulate_shifted_batch(ref_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic current batch with mild covariate shift on key features for testing."""
    rng = np.random.default_rng(seed)
    curr = ref_df.sample(n=150, random_state=seed).copy()
    curr["mean radius"] = curr["mean radius"] * rng.uniform(1.12, 1.25, size=len(curr))
    curr["mean area"] = curr["mean area"] * rng.uniform(1.20, 1.40, size=len(curr))
    curr["mean perimeter"] = curr["mean perimeter"] * rng.uniform(1.12, 1.25, size=len(curr))
    curr["mean texture"] = curr["mean texture"] + rng.normal(2.5, 0.8, size=len(curr))
    return curr


def run_drift_check(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    """Run Evidently DataDriftPreset and return summary dict."""
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    ref_eng = engineer_features(reference_df).drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore")
    curr_eng = engineer_features(current_df).drop(columns=["target", "diagnosis", "radius_bucket"], errors="ignore")

    num_cols = list(ref_eng.select_dtypes(include=[np.number]).columns)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_eng[num_cols], current_data=curr_eng[num_cols])

    REPORT_HTML.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(REPORT_HTML))

    raw = report.as_dict()
    drift_metric = raw["metrics"][0]["result"]
    share_drifted = float(drift_metric.get("share_of_drifted_columns", 0.0))
    n_drifted = int(drift_metric.get("number_of_drifted_columns", 0))
    n_total = int(drift_metric.get("number_of_columns", len(num_cols)))
    dataset_drift = bool(drift_metric.get("dataset_drift", False))
    retraining_required = dataset_drift or (share_drifted >= DRIFT_SHARE_THRESHOLD)

    summary = {
        "n_reference_rows": len(reference_df),
        "n_current_rows": len(current_df),
        "n_features_checked": n_total,
        "n_drifted_features": n_drifted,
        "share_drifted_features": round(share_drifted, 4),
        "dataset_drift_detected": dataset_drift,
        "drift_share_threshold": DRIFT_SHARE_THRESHOLD,
        "retraining_required": retraining_required,
        "report_html": str(REPORT_HTML.relative_to(WEEK4_DIR)),
        "next_action": "TODO: trigger automated retraining pipeline" if retraining_required else "No retraining needed",
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ref_df = pd.read_csv(DATA_PATH)
    curr_df = simulate_shifted_batch(ref_df)
    summary = run_drift_check(ref_df, curr_df)
    print("=== Week 4 Day 4: Evidently AI Drift Check ===")
    print(json.dumps(summary, indent=2))
