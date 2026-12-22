# Week 1, Day 3 — Import Scanner & Data Flow Mapper
# (Cross-platform pure-Python version of the grep-based starter script in the PDF)
from pathlib import Path
import re

project_root = Path(__file__).resolve().parent.parent
packages = ["numpy", "pandas", "torch", "sklearn", "transformers", "mlflow", "fastapi", "matplotlib", "seaborn"]

print("=== Key ML/MLOps Import Scanner ===")
py_files = [
    p for p in project_root.rglob("*.py")
    if "venv" not in p.parts and "__pycache__" not in p.parts and ".git" not in p.parts
]

for pkg in packages:
    pattern = re.compile(rf"^\s*(?:import\s+{pkg}\b|from\s+{pkg}\b)", re.MULTILINE)
    matches = [p.relative_to(project_root).as_posix() for p in py_files if pattern.search(p.read_text(encoding="utf-8", errors="ignore"))]
    if matches:
        print(f"  {pkg:<12} used in {len(matches):>2} file(s): {', '.join(sorted(matches)[:4])}")

print("\n--- Data Flow Summary ---")
print("INPUT   : data/sample_dataset.csv (569 rows, 30 numeric features + target/diagnosis)")
print("PROCESS : src/data_loader.py -> src/preprocessing.py -> src/train_pipeline.py")
print("OUTPUT  : mlruns/ (MLflow tracked models/metrics), results/week1_results.csv, docs/week1_output.png, FastAPI JSON endpoints")
