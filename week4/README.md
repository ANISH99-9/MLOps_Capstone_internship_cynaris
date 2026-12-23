# Week 4 — Evaluation, Tuning, Drift Monitoring & Production Serving

Complete Week 4 deliverables organized day-by-day (`day1/`–`day5/`) plus production Dockerised FastAPI service (`app.py`, `Dockerfile`, `requirements.txt`), `models/`, `docs/`, and `enhancement/`.

| Day | Task | Key Deliverable | Folder |
|---|---|---|---|
| **Day 1** | Cross-Validation & Evaluation | `models/results.csv` (5-fold CV) + `models/learning_curve.png` | [`day1/`](day1/) |
| **Day 2** | Hyperparameter Tuning | `models/tuned_model.pkl` + updated `models/model_card.md` | [`day2/`](day2/) |
| **Day 3** | Choose the Right Metrics | `docs/model_performance.md` + `models/confusion_matrix.png` | [`day3/`](day3/) |
| **Day 4** | Implement Enhancement (Day 1) | `enhancement/drift_monitor.py` (Evidently AI) + `docs/drift_report.html` | [`day4/`](day4/) |
| **Day 5** | Package & Serve Your Model | `app.py` (`/health`, `/predict`, `/model/info`) + `Dockerfile` + `requirements.txt` | [`day5/`](day5/) |

## Run Production API
```powershell
uvicorn app:app --reload --port 8000
# Docker:
docker build -t mlops-capstone-api .
docker run -p 8000:8000 mlops-capstone-api
```
