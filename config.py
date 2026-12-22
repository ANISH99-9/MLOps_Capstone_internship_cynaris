"""Centralized configuration and environment variable loader for the Week 1 MLOps Capstone."""

import os
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file)
except ImportError:
    pass

# Application metadata
APP_NAME = os.getenv("APP_NAME", "AI-ML MLOps Capstone API")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
APP_ENV = os.getenv("APP_ENV", "development")
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Directories
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
DOCS_DIR = BASE_DIR / os.getenv("DOCS_DIR", "docs")
RESULTS_DIR = BASE_DIR / os.getenv("RESULTS_DIR", "results")

# Datasets
SAMPLE_DATASET_PATH = BASE_DIR / os.getenv("SAMPLE_DATASET_PATH", "data/sample_dataset.csv")
INDIAN_DATASET_PATH = BASE_DIR / os.getenv("INDIAN_DATASET_PATH", "data/indian_retail_sales.csv")

# Output files
RESULTS_CSV_PATH = RESULTS_DIR / "week1_results.csv"
WEEK1_OUTPUT_PNG = DOCS_DIR / "week1_output.png"

# MLflow settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:///{(BASE_DIR / 'mlruns').as_posix()}")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "week1_mlops_capstone")

# Reproducibility settings
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
