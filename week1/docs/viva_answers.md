# Week 1 — Viva Questions & Answers (Day 1 to Day 5)

## Day 1 — W1D1: Python for ML — NumPy Fundamentals

### 1. What is broadcasting in NumPy? Give an example.
Broadcasting is NumPy's mechanism for performing arithmetic operations on arrays of different shapes without explicitly copying data in memory. NumPy aligns shapes from the trailing (rightmost) dimension leftward: two dimensions are compatible if they are equal or if one of them is `1`.

**Example (from `day1/numpy_fundamentals.py`):**
```python
arr_2d = np.arange(1, 13).reshape(3, 4)  # shape (3, 4)
bias = np.array([1.0, 2.0, 3.0, 4.0])    # shape (4,) -> broadcast to (3, 4)
result = arr_2d + bias                   # adds bias to every row
```

### 2. Why is vectorised NumPy faster than Python loops?
- **Contiguous typed memory:** NumPy `ndarray` stores homogeneous C-typed elements in contiguous memory blocks, avoiding Python object pointers and per-element dynamic type checks.
- **Compiled C/BLAS execution:** Vectorised operations dispatch loops directly into optimized C/Fortran routines (and SIMD instructions), eliminating Python bytecode interpreter overhead per iteration.

### 3. When would you use a NumPy array vs a Pandas Series?
- Use a **NumPy `ndarray`** for homogeneous numerical computation, linear algebra, matrix multiplication, ML model inputs, and high-performance math operations.
- Use a **Pandas `Series`** when you need labeled indices (e.g., dates, IDs), mixed/nullable dtypes, missing-value alignment, string/datetime accessors, or tabular operations (`groupby`, `merge`, `pivot_table`).

---

## Day 2 — W1D2: Pandas for Data Manipulation

### 1. What is the difference between `loc` and `iloc`?
- **`loc` (label-based):** Selects rows/columns by explicit index labels and column names. Slices are **inclusive** of the stop label (`df.loc[0:4]` returns 5 rows when index is `0..n`).
- **`iloc` (integer position-based):** Selects rows/columns by 0-based integer positions. Slices are **exclusive** of the stop index (`df.iloc[0:4]` returns 4 rows).

### 2. When would you use `merge` vs `join` vs `concat`?
- **`pd.merge()`:** SQL-style joins on one or more column values (`inner`, `left`, `right`, `outer`), ideal for enriching a transactions table with a lookup table (like merging `city` with `indian_city_reference.csv`).
- **`df.join()`:** Convenience wrapper for joining primarily on DataFrame **indices** (default left join).
- **`pd.concat()`:** Stacks DataFrames vertically (adding rows) or horizontally (adding columns) without matching on key values.

### 3. How does `groupby` work internally in Pandas?
Pandas follows the **Split–Apply–Combine** pattern:
1. **Split:** Builds a hash/factorization mapping from unique group keys to row positions.
2. **Apply:** Evaluates the aggregation or transformation function independently on each group (using vectorized Cython routines for built-ins like `sum`, `mean`, `count`).
3. **Combine:** Assembles the per-group results back into a new Series or DataFrame indexed by group keys.

---

## Day 3 — W1D3: Data Loading, Cleaning & Inspection

### 1. Explain what you built today and why you made your key design decisions.
I built reusable `src/data_loader.py` and `src/preprocessing.py` modules, a data-cleaning runner (`day3/data_cleaning.py`), a cross-platform import scanner (`day3/project_task_day3.py`), and pytest unit tests (`tests/test_pipeline.py`). I used median imputation for numeric columns (robust to outliers) and mode imputation for categorical columns, and replaced the PDF's Unix-only `grep` command with pure Python `pathlib` + `re` so the script runs natively on Windows, macOS, and Linux.

### 2. What was the hardest part? How did you solve it?
Ensuring the import scanner avoided counting third-party packages inside `venv/` or comments, and keeping cleaning logic reusable without mutating input DataFrames. I solved this by filtering out `venv/`, `__pycache__/`, and `.git/` paths, using anchored regexes for `import`/`from`, and calling `df.copy()` before transformations.

### 3. If you had one more day, what would you improve?
I would add schema validation with `pydantic` or `pandera` to enforce expected column ranges/dtypes before training, and log cleaning statistics (rows dropped, cells imputed) as MLflow artifacts.

---

## Day 4 — W1D4: Exploratory Data Analysis (EDA)

### 1. Explain what you built today and why you made your key design decisions.
I loaded the real Breast Cancer Wisconsin dataset (569 rows, 30 numeric features + target) into `data/sample_dataset.csv`, exposed a live 5-row preview through FastAPI (`GET /data/preview`), ran full summary diagnostics (`info`, `describe`, `isnull().sum()`), and generated three plots (distributions, correlation heatmap, and top-10 category counts) plus a 200-word EDA narrative.

### 2. What was the hardest part? How did you solve it?
Handling multicollinearity visibility and keeping feature scales readable across plots. I plotted the 10 `mean *` features in a clean 2×5 grid and used a labeled diverging correlation heatmap (`coolwarm`, centered at `0`).

### 3. If you had one more day, what would you improve?
I would add class-conditional boxplots to inspect outliers per diagnosis class, compute Variance Inflation Factor (VIF) to quantify collinearity among radius/perimeter/area, and run interactive profiling.

---

## Day 5 — W1D5: Data Visualisation — Matplotlib & Seaborn

### 1. Explain what you built today and why you made your key design decisions.
I integrated scikit-learn training pipelines (`LogisticRegression` with `StandardScaler`, and `RandomForestClassifier`) with MLflow experiment tracking, verified FastAPI `/health` and `/data/preview` return HTTP 200, exported tracked metrics to `results/week1_results.csv`, generated the 4-panel visual deliverable `docs/week1_output.png`, and added a completion checklist script (`day5/project_task_day5.py`).

### 2. What was the hardest part? How did you solve it?
Keeping matplotlib rendering headless-safe on Windows terminals and ensuring both `mlflow` tracking URIs and file paths work reliably with spaces or backslashes. I configured `matplotlib.use("Agg")` and used `Path.as_posix()` for `MLFLOW_TRACKING_URI`.

### 3. If you had one more day, what would you improve?
I would add a Dockerfile + GitHub Actions CI workflow running `pytest` on every PR, log confusion-matrix and ROC-curve plots directly as MLflow artifacts, and register the best model in the MLflow Model Registry.
