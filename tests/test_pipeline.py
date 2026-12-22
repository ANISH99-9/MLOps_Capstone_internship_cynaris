"""Unit tests for Week 1 MLOps Capstone (data loader, preprocessing, and FastAPI endpoints)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import app
from src.data_loader import get_dataset_summary, load_csv_dataset
from src.preprocessing import clean_dataframe, detect_outliers_iqr, split_features_target


def test_sample_dataset_loads_and_has_min_500_rows():
    df = load_csv_dataset(ROOT_DIR / "data" / "sample_dataset.csv")
    assert df.shape[0] >= 500
    assert "target" in df.columns
    summary = get_dataset_summary(df)
    assert summary["rows"] == df.shape[0]
    assert summary["columns_count"] == df.shape[1]


def test_clean_dataframe_removes_duplicates_and_nulls():
    raw = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, 1.0],
            "b": ["x", None, "x", "x"],
        }
    )
    cleaned = clean_dataframe(raw)
    assert cleaned.isnull().sum().sum() == 0
    assert len(cleaned) == 3  # duplicate row dropped


def test_detect_outliers_iqr_flags_extreme_value():
    df = pd.DataFrame({"val": [10, 11, 12, 12, 13, 14, 15, 200]})
    counts = detect_outliers_iqr(df)
    assert counts["val"] == 1


def test_split_features_target():
    df = pd.DataFrame({"f1": [1, 2], "f2": [3, 4], "label_str": ["a", "b"], "target": [0, 1]})
    X, y = split_features_target(df, target_col="target", drop_cols=["label_str"])
    assert list(X.columns) == ["f1", "f2"]
    assert list(y) == [0, 1]


def test_fastapi_health_endpoint_returns_200():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"


def test_fastapi_data_preview_returns_5_rows():
    client = TestClient(app)
    resp = client.get("/data/preview?rows=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["rows"] >= 500
    assert len(body["preview"]) == 5
