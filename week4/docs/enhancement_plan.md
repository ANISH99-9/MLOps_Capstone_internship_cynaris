# Enhancement Plan — Automated Model Retraining via Data Drift Detection (Evidently AI)

## 1. Goal
Detect incoming feature distribution drift in production inference data and trigger an automated retraining workflow before model accuracy degrades silently.

## 2. Technique
Use **Evidently AI** (`DataDriftPreset` / `DatasetDriftMetric`) to compare live inference batches against the Week 2 reference training dataset (`data/cleaned_dataset.csv`). When the share of drifted features crosses a configurable threshold (e.g., `>= 30%` of features or key features such as `mean radius` / `mean area` drift with `p < 0.05`), automatically emit a drift alert JSON report and queue retraining of the scikit-learn pipeline with MLflow logging.

## 3. Expected Metric Improvement
- **Accuracy/Recall Protection:** Prevents silent **2–5%+** recall drop on shifted patient cohorts over time.
- **Operational SLA:** Reduces drift detection time from weeks (manual audit) to **< 1 minute** per batch check.

## 4. Files to Create / Change
| File | Change |
|---|---|
| `week4/enhancement/drift_monitor.py` | New script computing Evidently AI drift report + retraining trigger stub |
| `week4/app.py` | Log incoming `/predict` feature payloads for batch drift checks (TODO hook) |
| `week4/docs/drift_report.html` | Auto-generated visual drift report artifact |
| `week4/requirements.txt` | Ensure `evidently>=0.4.40` is listed |

## 5. New Libraries & Data Sources
- **Library:** `evidently` (already installed in environment: `0.4.40`)
- **Data Sources:** Reference baseline (`data/cleaned_dataset.csv`) + logged inference batch (simulated shifted batch during Week 4 testing)

## 6. Implementation Sub-Tasks & Time Estimates (each < 2 hours)
1. **Sub-task 1 — Drift Detection Skeleton (`1.5 hrs`):** Build `week4/enhancement/drift_monitor.py` using Evidently AI `Report(metrics=[DataDriftPreset()])` to compare reference vs current batch, export HTML & JSON summary, and detect drift trigger threshold. *(Implemented on Week 4 Day 4)*
2. **Sub-task 2 — Automated Retraining Hook (`1.5 hrs`):** Wire drift trigger flag to re-run `RandomizedSearchCV` / `train_best_model.py` and validate candidate F1/recall beats the active model. *(TODO for Week 4+)*
3. **Sub-task 3 — MLflow Promotion & Alerting (`1.0 hr`):** Register promoted models in MLflow Model Registry and send Slack/email notification on drift events. *(TODO for Week 4+)*

## 7. Mentor Approval Status
- [ ] Pending mentor review before Week 4 implementation begins
