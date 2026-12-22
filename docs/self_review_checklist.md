# Week 1 Self-Review Checklist & CIA Mentor Log

## Daily Deliverable & Git Verification

| Day | Topic | Script(s) | Output Evidence | Branch & Commit | Status |
|---|---|---|---|---|---|
| Day 1 | W1D1: Python for ML — NumPy Fundamentals & Clone/Run | `day1/project_task_day1.py`, `day1/playground_day1.py`, `day1/numpy_fundamentals.py` | Console stats + running FastAPI/MLflow | `feat/aiml-W1-anish` | [x] |
| Day 2 | W1D2: Pandas for Data Manipulation & Codebase Structure | `day2/project_task_day2.py`, `day2/playground_day2.py`, `day2/pandas_manipulation.py` | `data/cleaned_data.csv`, `data/cleaned_data.parquet`, README structure | `feat/aiml-W1-anish` | [x] |
| Day 3 | W1D3: Data Loading, Cleaning & Data Flow Mapping | `day3/project_task_day3.py`, `day3/playground_day3.py`, `day3/data_cleaning.py`, `tests/test_pipeline.py` | ASCII data flow + MLOps notes in README + passing pytest | `feat/aiml-W1-anish` | [x] |
| Day 4 | W1D4: EDA & Load Sample Data | `day4/project_task_day4.py`, `day4/playground_day4.py`, `day4/eda_analysis.py` | `data/sample_dataset.csv`, 3 EDA plots, `docs/day4_eda_narrative.md` | `feat/aiml-W1-anish` | [x] |
| Day 5 | W1D5: Data Visualisation & First End-to-End Output | `day5/project_task_day5.py`, `day5/playground_day5.py`, `day5/visualization_and_mlflow.py` | `docs/week1_output.png`, `results/week1_results.csv`, `docs/day5_training_curves.png`, MLflow run | `feat/aiml-W1-anish` | [x] |

## Evaluation Rubric Self-Check
- **Code Quality (30%):** Clean functions, docstrings, comments, no Python loops in NumPy vectorised math, modular `src/` package, passing `pytest` tests.
- **Git Workflow (20%):** Feature branch `feat/aiml-W1-[your-name]`, separate descriptive commits per day, clean `.gitignore` excluding `venv/` and cache files.
- **AI Usage (20%):** Record at least 2 CIA / Full Stack Mentor Mode code-review interactions per day in the log below before final submission.
- **Documentation (15%):** `README.md` covers setup, folder tree with 1-line descriptions, ASCII data flow diagram, MLOps concepts, and 3-sentence Week 1 summary.
- **Viva (15%):** Complete answers prepared in `docs/viva_answers.md`.

## CIA Mentor Interaction Log (Template to Fill After Mentor Review)
| Day | Interaction # | Prompt / Review Question | Key Feedback Received | Change Applied |
|---|---|---|---|---|
| Day 1 | 1 | Reviewed NumPy broadcasting & venv setup | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 1 | 2 | Reviewed `app.py` FastAPI health route | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 2 | 1 | Reviewed Pandas filter/groupby/merge/pivot | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 2 | 2 | Reviewed Parquet vs CSV export sizing | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 3 | 1 | Reviewed `src/preprocessing.py` imputation strategy | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 3 | 2 | Reviewed ASCII data flow & MLOps notes | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 4 | 1 | Reviewed `day4_eda_narrative.md` observations | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 4 | 2 | Reviewed correlation heatmap & category plots | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 5 | 1 | Reviewed MLflow logged params/metrics | _Add CIA mentor feedback_ | _Add action taken_ |
| Day 5 | 2 | Reviewed `docs/week1_output.png` & surprises | _Add CIA mentor feedback_ | _Add action taken_ |
