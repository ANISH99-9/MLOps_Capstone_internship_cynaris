"""Week 2 Day 5: Runner for preprocessing/pipeline.py."""

import subprocess
import sys
from pathlib import Path

WEEK2_DIR = Path(__file__).resolve().parent.parent
PIPELINE_PATH = WEEK2_DIR / "preprocessing" / "pipeline.py"

if __name__ == "__main__":
    res = subprocess.run([sys.executable, str(PIPELINE_PATH)], check=True)
    raise SystemExit(res.returncode)
