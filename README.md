# AI/ML Internship — Week 1 MLOps Capstone

This repository implements all **Week 1 (Day 1 to Day 5)** practical tasks, playground exercises, and capstone project deliverables for the **MLOps Capstone: Full Production Pipeline**.

---

## Week 1 Summary (3 Sentences)

This project implements a modular end-to-end MLOps pipeline combining data loading, cleaning, exploratory analysis, scikit-learn model training with MLflow experiment tracking, and a FastAPI serving layer with a `/health` endpoint. It uses the real Breast Cancer Wisconsin Diagnostic dataset (`data/sample_dataset.csv`, 569 rows, 30 numeric features, binary `target`) plus an Indian retail sales dataset (`data/indian_retail_sales.csv`, 605 raw / 600 cleaned rows) for Day 2 Pandas practice. On the stratified test split (`n=114`), `LogisticRegression` achieved **98.25% accuracy**, **0.9861 F1-score**, and **0.9954 ROC-AUC** (logged in MLflow run `9c06b84f1e954439bc5cb64ea4f6aced`), saved to `results/week1_results.csv` and visualized in `docs/week1_output.png`.

---

## Day 1 — Environment Setup Notes (`Clone & Run 60`)

- **Workspace:** `progress_project/` *(original LMS template command: `mkdir ai-ml-internship && cd ai-ml-internship`)*
- **Python Version:** `3.12.10`
- **Virtual Environment:** `venv/` (activated on Windows via `.\venv\Scripts\Activate.ps1`, Linux/macOS via `source venv/bin/activate`)
- **Git & Docker:** Git `2.56.1.windows.2`, Docker `29.10.1`
- **Installed Stack:** `numpy 1.26.4`, `pandas 2.2.2`, `scikit-learn 1.5.2`, `mlflow 2.16.2`, `fastapi 0.115.0`, `uvicorn 0.30.6`, `matplotlib 3.9.2`, `seaborn 0.13.2`, `pyarrow 17.0.0`, `docker 7.1.0`, `pytest 8.3.3`

### Run the Application Locally

```powershell
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Prepare datasets
python data/prepare_datasets.py

# Terminal 1 — FastAPI Server
uvicorn app:app --reload --port 8000
# Endpoints: http://127.0.0.1:8000/health | /data/preview | /model/results | /docs

# Terminal 2 — MLflow Tracking UI
mlflow ui --backend-store-uri file:./mlruns --port 5000
# Open: http://127.0.0.1:5000
```

> **Deliverable Proof:** Take a screenshot of the browser showing `GET /health` returning HTTP `200` and the MLflow UI showing the tracked runs in `week1_mlops_capstone`.

---

## Day 2 — Codebase & Folder Structure (`Explore 60 Codebase Structure`)

| Folder / File | 1-Line Description |
|---|---|
| `app.py` | **Main entry point** — FastAPI app exposing `/`, `/health`, `/data/preview`, and `/model/results`. |
| `config.py` | Centralized configuration module loading project paths, MLflow URI, and settings from environment variables. |
| `.env.example` | Template documenting required runtime environment variables (`APP_NAME`, `API_PORT`, `MLFLOW_TRACKING_URI`, etc.). |
| `requirements.txt` | Pinned dependency specification for the approved AI/ML and MLOps stack. |
| `src/` | Core reusable Python package containing data loading, preprocessing, and training modules. |
| `data/` | Raw, reference, and cleaned datasets (`sample_dataset.csv`, `indian_retail_sales.csv`, CSV & Parquet exports). |
| `day1/` | Day 1 scripts: environment check, Python foundations playground, and NumPy array/statistics tasks. |
| `day2/` | Day 2 scripts: project structure explorer, functions/lambdas playground, and Pandas manipulation tasks. |
| `day3/` | Day 3 scripts: import scanner/data-flow mapper, NumPy masking playground, and data cleaning runner. |
| `day4/` | Day 4 scripts: dataset loader verification, student DataFrame playground, and EDA plotting script. |
| `day5/` | Day 5 scripts: Week 1 checklist, training curves playground, and MLflow + FastAPI + summary plot pipeline. |
| `docs/` | Generated EDA charts, training curves, `week1_output.png`, EDA narrative, Viva answers, and self-review checklist. |
| `results/` | Structured pipeline evaluation output (`week1_results.csv`). |
| `tests/` | Automated `pytest` suite verifying data loading, cleaning, outlier detection, and FastAPI endpoints. |
| `venv/` | Local Python virtual environment isolating project dependencies (ignored by Git). |

### Key Architecture Identification
- **Main entry point:** `app.py`
- **Configuration & environment variables:** `config.py` and `.env.example`
- **3 Key Python Modules:**
  1. `src/data_loader.py` — Validates and loads CSV datasets and builds structured schema summaries (rows, columns, dtypes, missing counts, duplicates).
  2. `src/preprocessing.py` — Cleans DataFrames (duplicate removal, median/mode imputation), detects IQR outliers, and splits features `X` and target `y`.
  3. `src/train_pipeline.py` — Trains `LogisticRegression` (with `StandardScaler`) and `RandomForestClassifier`, logs parameters/metrics/models to MLflow, and writes `results/week1_results.csv`.

---

## Day 3 — Data Flow Mapping & End-to-End MLOps (`Map Data Flow in 60`)

### Data Pipeline Trace
- **INPUT:** `data/sample_dataset.csv` — 569 tumor diagnostic records × 30 numeric measurement features + binary `target` (`0` malignant, `1` benign). *(Day 2 practice uses `data/indian_retail_sales.csv` + `data/indian_city_reference.csv`.)*
- **PROCESS:** `src/data_loader.py` (CSV load & validation) → `src/preprocessing.py` (duplicate removal, median/mode imputation, IQR outlier checks, `X`/`y` split) → `src/train_pipeline.py` (stratified 80/20 split, `StandardScaler` + model training).
- **OUTPUT:** Tracked MLflow experiment runs (`mlruns/`), metrics table (`results/week1_results.csv`), summary figure (`docs/week1_output.png`), and live JSON responses from FastAPI (`GET /health`, `GET /data/preview`, `GET /model/results`).

### ASCII Data Flow Diagram

```text
+-----------------------------------+
|            INPUT DATA             |
|  data/sample_dataset.csv (569x33) |
|  data/indian_retail_sales.csv     |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|        src/data_loader.py         |
|  load_csv_dataset()               |
|  get_dataset_summary()            |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|       src/preprocessing.py        |
|  clean_dataframe()                |
|  detect_outliers_iqr()            |
|  split_features_target() -> X, y  |
+-----------------+-----------------+
                  |
                  v
+-----------------------------------+
|       src/train_pipeline.py       |
|  Stratified Split (80% / 20%)     |
|  LogisticRegression & RandomForest|
+--------+-----------------+--------+
         |                 |
         v                 v
+-----------------+  +----------------------------+
|  MLflow Server  |  |      OUTPUT ARTIFACTS      |
|  mlruns/ store  |  |  results/week1_results.csv |
|  params/metrics |  |  docs/week1_output.png     |
|  model artifact |  |  docs/day4_*.png           |
+-----------------+  +--------------+-------------+
                                    |
                                    v
                     +----------------------------+
                     |    FastAPI Service (app.py)|
                     |  GET /health      -> 200   |
                     |  GET /data/preview -> 200  |
                     |  GET /model/results -> 200 |
                     +----------------------------+
```

### Core Concept: End-to-End MLOps
1. **Experiment Tracking (MLflow):** Records parameters, evaluation metrics (`accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`), and serialized models for every run so experiments are reproducible and comparable.
2. **Containerisation (Docker):** Packages the Python runtime, dependencies, and FastAPI app into a portable container image to eliminate environment drift between local machines and cloud deployments.
3. **CI/CD (Automated Testing & Delivery):** Automatically runs `pytest`, linting, and build checks on each pull request before promoting validated models or APIs to production.
4. **Model Serving (FastAPI + Uvicorn):** Exposes low-latency REST endpoints (`/health` for liveness probes, `/data/preview` for inspection, `/model/results` for metrics, and future `/predict` endpoints for inference).

---

## Day 4 — Sample Dataset Loaded (`Load Sample Data Into 60`)

- **Dataset:** `data/sample_dataset.csv` (Breast Cancer Wisconsin Diagnostic dataset from `sklearn.datasets.load_breast_cancer`)
- **Size:** `569` rows × `33` columns (`≥ 500` rows requirement satisfied)
- **Target:** `target` (`0` = malignant, `212` rows / `37.3%`; `1` = benign, `357` rows / `62.7%`)
- **Preview Verification:** `python day4/project_task_day4.py` and `GET /data/preview?rows=5`
- **EDA Artifacts:**
  - `docs/day4_distributions.png` — Histograms & KDEs of the 10 `mean *` features
  - `docs/day4_correlation_heatmap.png` — Annotated correlation matrix
  - `docs/day4_top_categories.png` — Radius buckets & top-10 Indian city order counts
  - `docs/day4_eda_narrative.md` — 5 key observations + 200-word EDA narrative

---

## Day 5 — First End-to-End Output & Review (`Create First Output in 60`)

### Tracked Model Results (`results/week1_results.csv`)

| Model | MLflow Run ID | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| `LogisticRegression` | `9c06b84f1e954439bc5cb64ea4f6aced` | `0.9825` | `0.9861` | `0.9861` | `0.9861` | `0.9954` |
| `RandomForest` | `9cd9cc5e6fc348dfac7b8c7b07814b5c` | `0.9561` | `0.9589` | `0.9722` | `0.9655` | `0.9937` |

### Key Output Files
- `docs/week1_output.png` — 4-panel Week 1 visual deliverable (model comparison, class balance, KDE distribution, API/MLflow evidence box)
- `docs/day5_training_curves.png` — Simulated training/validation loss & accuracy curves
- `results/week1_results.csv` — Exported MLflow metrics table

### Week 1 Review & Surprises to Flag for Mentor
- **Does the output make sense?** Yes — both models achieve high ROC-AUC (`> 0.99`) and recall (`> 0.97`), which aligns with well-separated `mean radius` distributions between benign and malignant tumors.
- **Surprise #1 — Linear model beat Random Forest:** `LogisticRegression` with `StandardScaler` outperformed untuned `RandomForest` (`98.25%` vs `95.61%` accuracy). Standardizing correlated geometric features allows a regularized linear boundary to generalize better on a small tabular dataset (`n=569`).
- **Surprise #2 — MLflow model signature warning:** MLflow warned that models were logged without an explicit `signature` / `input_example`. Adding `infer_signature()` and an `input_example` in Week 2 will harden model serving validation.
- **Dataset transparency note:** `data/sample_dataset.csv` is the genuine Breast Cancer Wisconsin dataset (`sklearn.datasets`), while `data/indian_retail_sales.csv` (Day 2) is an offline-generated structured Indian retail dataset (600+ rows) so all scripts run reproducibly without internet access; you can swap in any Kaggle Indian CSV at the same path.

---

## Additional Documentation
- [STEP_BY_STEP_GUIDE.md](STEP_BY_STEP_GUIDE.md) — Exact day-by-day PowerShell commands and Git PR instructions
- [docs/viva_answers.md](docs/viva_answers.md) — Prepared answers for all Week 1 Day 1–5 Viva Questions
- [docs/self_review_checklist.md](docs/self_review_checklist.md) — Rubric checklist and CIA mentor log template
