# Week 1 Step-by-Step Execution Guide (Windows PowerShell)

Follow these exact commands day by day to reproduce every output, capture required screenshots, and push your branch.

> **Tip:** Open PowerShell inside `c:\Users\chvln\Downloads\progress_project`.

---

## Day 1 — W1D1: Python for ML — NumPy Fundamentals & Clone & Run 60

1. **Workspace & Virtual Environment** (already created in this repo):
   ```powershell
   # Original LMS command (Linux/macOS):
   # mkdir ai-ml-internship && cd ai-ml-internship
   # python -m venv venv && source venv/bin/activate

   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   ```
2. **Verify installed packages & tools**:
   ```powershell
   docker --version
   python day1/project_task_day1.py
   ```
3. **Prepare datasets (needed by Day 1 CSV stats, Day 2 Pandas, Day 4 EDA, Day 5 MLflow)**:
   ```powershell
   python data/prepare_datasets.py
   ```
4. **Run Day 1 Playground & NumPy Fundamentals**:
   ```powershell
   python day1/playground_day1.py
   python day1/numpy_fundamentals.py
   ```
5. **Run MLflow UI & FastAPI app** (in two separate PowerShell terminals):
   ```powershell
   # Terminal 1:
   .\venv\Scripts\Activate.ps1
   uvicorn app:app --reload --port 8000
   # Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs

   # Terminal 2:
   .\venv\Scripts\Activate.ps1
   mlflow ui --backend-store-uri file:./mlruns --port 5000
   # Open http://127.0.0.1:5000
   ```
6. **Screenshot Deliverable:** Take a screenshot of your browser showing FastAPI `/health` (200 OK) / `/docs` and MLflow UI.

---

## Day 2 — W1D2: Pandas for Data Manipulation & Explore 60 Codebase Structure

1. **Run codebase structure explorer**:
   ```powershell
   python day2/project_task_day2.py
   ```
2. **Run Day 2 playground & Pandas manipulation tasks**:
   ```powershell
   python day2/playground_day2.py
   python day2/pandas_manipulation.py
   ```
3. **Verify outputs**:
   - `data/cleaned_data.csv`
   - `data/cleaned_data.parquet` (smaller than CSV!)
   - `README.md` folder structure section with 1-line descriptions per folder.

---

## Day 3 — W1D3: Data Loading, Cleaning & Inspection & Map Data Flow in 60

1. **Scan project ML/MLOps imports & print data flow summary**:
   ```powershell
   python day3/project_task_day3.py
   ```
2. **Run Day 3 playground & data cleaning pipeline**:
   ```powershell
   python day3/playground_day3.py
   python day3/data_cleaning.py
   ```
3. **Run automated unit tests**:
   ```powershell
   python -m pytest -v
   ```
4. **Deliverable Check:** `README.md` contains the ASCII data flow diagram and end-to-end MLOps explanation (experiment tracking, containerisation, CI/CD, model serving).

---

## Day 4 — W1D4: Exploratory Data Analysis (EDA) & Load Sample Data Into 60

1. **Verify `data/sample_dataset.csv` (>= 500 rows, binary prediction target)**:
   ```powershell
   python day4/project_task_day4.py
   ```
2. **Run Day 4 playground & full EDA script**:
   ```powershell
   python day4/playground_day4.py
   python day4/eda_analysis.py
   ```
3. **Verify live 5-row preview in FastAPI**:
   With `uvicorn app:app --reload` running, open `http://127.0.0.1:8000/data/preview?rows=5` and take a screenshot for your Day 4 deliverable proof.
4. **Review generated files**:
   - `docs/day4_distributions.png`
   - `docs/day4_correlation_heatmap.png`
   - `docs/day4_top_categories.png`
   - `docs/day4_eda_narrative.md`

---

## Day 5 — W1D5: Data Visualisation — Matplotlib & Seaborn & Create First Output in 60

1. **Run training curves playground**:
   ```powershell
   python day5/playground_day5.py
   ```
2. **Run MLflow experiment, FastAPI `/health` check & generate Week 1 output visual**:
   ```powershell
   python day5/visualization_and_mlflow.py
   ```
3. **Run Week 1 completion checklist**:
   ```powershell
   python day5/project_task_day5.py
   ```
4. **Open MLflow UI to capture your first tracked run screenshot**:
   ```powershell
   mlflow ui --backend-store-uri file:./mlruns --port 5000
   ```
5. **Review generated outputs**:
   - `docs/week1_output.png`
   - `docs/day5_training_curves.png`
   - `results/week1_results.csv`

---

## Git Push & Pull Request

This repository is initialized locally with branch `feat/aiml-W1-ANISH99-9` and clean day-wise commits. To push to GitHub and raise a PR:

```powershell
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin feat/aiml-W1-ANISH99-9
```

Then open GitHub and click **Compare & pull request**.
