# Week 1, Day 1 — Environment Verification Script
import subprocess
import sys

print("=== Python Environment Check ===")
print(f"Python version: {sys.version}")
print(f"Python path: {sys.executable}")

tools = ["git", "docker"]
for tool in tools:
    try:
        result = subprocess.run([tool, "--version"], capture_output=True, text=True)
        output = result.stdout.strip() or result.stderr.strip()
        print(f"{tool}: {output[:80]}")
    except FileNotFoundError:
        print(f"{tool}: NOT FOUND — install before proceeding")

print("\n=== Core Package Check ===")
packages = ["numpy", "pandas", "sklearn", "mlflow", "fastapi", "uvicorn", "matplotlib", "seaborn", "pyarrow", "docker"]
for pkg in packages:
    try:
        mod = __import__(pkg)
        version = getattr(mod, "__version__", "installed")
        print(f"  [OK] {pkg}: {version}")
    except ImportError:
        print(f"  [MISSING] {pkg}")
