"""Week 4 Day 5: Live FastAPI server probe verifying /health, /predict, and 422 validation."""

import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import pandas as pd

WEEK4_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = WEEK4_DIR / "data" / "cleaned_dataset.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    raw_cols = [c for c in df.columns if c not in ("target", "diagnosis", "radius_bucket")]
    sample_row = {c: float(df.iloc[0][c]) for c in raw_cols}
    expected = int(df.iloc[0]["target"])

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8011"],
        cwd=str(WEEK4_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(30):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8011/health", timeout=2) as r:
                    health_body = json.loads(r.read().decode())
                    print("GET /health -> HTTP", r.status, health_body)
                    assert r.status == 200 and health_body["status"] == "ok"
                    break
            except Exception:
                time.sleep(0.4)
        else:
            raise RuntimeError("Uvicorn server did not start in time")

        req = urllib.request.Request(
            "http://127.0.0.1:8011/predict",
            data=json.dumps({"features": sample_row}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            pred_body = json.loads(r.read().decode())
            print("POST /predict -> HTTP", r.status, pred_body)
            print("Expected class:", expected, "| Predicted class:", pred_body["predicted_class"])
            assert r.status == 200 and pred_body["predicted_class"] == expected

        bad_req = urllib.request.Request(
            "http://127.0.0.1:8011/predict",
            data=json.dumps({"features": {"mean radius": 12.0}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=5)
            raise AssertionError("Expected HTTP 422 for incomplete payload")
        except urllib.error.HTTPError as exc:
            print("POST /predict (incomplete payload) -> HTTP", exc.code, "[validation OK]")
            assert exc.code == 422
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print("ALL WEEK 4 API CHECKS PASSED!")


if __name__ == "__main__":
    main()
