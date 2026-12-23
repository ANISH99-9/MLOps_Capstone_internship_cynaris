# Week 1 completion checklist — run this to verify
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
data_dir = ROOT_DIR / "data"
docs_dir = ROOT_DIR / "docs"
results_dir = ROOT_DIR / "results"

checks = {
    "Virtual environment present (venv/)": (ROOT_DIR / "venv").exists() or bool(os.environ.get("VIRTUAL_ENV")),
    "data/ directory exists": data_dir.exists(),
    "Sample dataset present (*.csv)": data_dir.exists() and any(f.endswith(".csv") for f in os.listdir(data_dir)),
    "docs/ output exists": docs_dir.exists() and (docs_dir / "week1_output.png").exists(),
    "results/week1_results.csv exists": (results_dir / "week1_results.csv").exists(),
    "README.md present": (ROOT_DIR / "README.md").exists(),
    "FastAPI app.py present": (ROOT_DIR / "app.py").exists(),
    "MLflow runs logged (mlruns/)": (ROOT_DIR / "mlruns").exists(),
}

print("=== Week 1 Completion Checklist ===")
for item, ok in checks.items():
    status = "[PASS]" if ok else "[FAIL]"
    print(f"  {status} {item}")
