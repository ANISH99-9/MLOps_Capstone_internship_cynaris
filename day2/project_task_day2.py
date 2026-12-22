# Week 1, Day 2 — Project Structure Explorer
import os
import pathlib

project_root = pathlib.Path(__file__).resolve().parent.parent

print("=== Project Structure Explorer ===")
print(f"Root: {project_root}\n")

for item in sorted(os.listdir(project_root)):
    full_path = os.path.join(project_root, item)
    if item.startswith(".") and item != ".env.example":
        continue
    if os.path.isdir(full_path):
        try:
            children = [f for f in os.listdir(full_path) if not f.startswith(".") and f != "__pycache__"]
            print(f"[DIR]  {item}/ ({len(children)} items)")
            for child in sorted(children)[:8]:
                print(f"         - {child}")
        except OSError:
            print(f"[DIR]  {item}/")
    else:
        size_bytes = os.path.getsize(full_path)
        print(f"[FILE] {item} ({size_bytes} bytes)")

print("\n=== Key Architecture Identification ===")
print("Main entry point   : app.py (FastAPI server)")
print("Configuration      : config.py & .env.example")
print("Key Python modules :")
print("  1. src/data_loader.py    - Reusable CSV loading & schema summary")
print("  2. src/preprocessing.py  - Cleaning, imputation, IQR outlier checks, X/y split")
print("  3. src/train_pipeline.py - Scikit-learn training + MLflow experiment logging")
