# Week 4 — Day 5: Package & Serve Your Model

- Deliverables:
  - [`../app.py`](../app.py) — FastAPI `/health` (`{"status": "ok", "model": "tuned_model.pkl"}`), `/model/info`, and `/predict` with Pydantic schema validation & structured request logging
  - [`../Dockerfile`](../Dockerfile) — Containerised Python 3.12 service with `HEALTHCHECK`
  - [`../requirements.txt`](../requirements.txt) — Production dependencies
