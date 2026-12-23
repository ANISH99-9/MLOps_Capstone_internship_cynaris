# Week 1 — Day 5: Data Visualisation (`Create First Output in 60`)

## Files
- `project_task_day5.py` — Week 1 completion checklist verification script (`8/8 [PASS]`)
- `playground_day5.py` — Simulated training/validation loss & accuracy curves
- `visualization_and_mlflow.py` — Runs MLflow experiment tracking, checks FastAPI `/health` & `/data/preview` (HTTP `200`), writes `week1_results.csv`, and generates `week1_output.png`

## Outputs Included in This Folder
- `week1_output.png` — 4-panel Week 1 visual deliverable
- `day5_training_curves.png` — Simulated training curves
- `week1_results.csv` — Tracked metrics (`LogisticRegression`: **98.25%** acc, **0.9954** ROC-AUC; `RandomForest`: **95.61%** acc, **0.9937** ROC-AUC)

## Run (from `week1/`)
```powershell
python day5/playground_day5.py
python day5/visualization_and_mlflow.py
python day5/project_task_day5.py
```
