"""FastAPI entry point for the Week 1 MLOps Capstone project."""

from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
import pandas as pd

import config
from src.data_loader import get_dataset_summary, load_csv_dataset

app = FastAPI(
    title=config.APP_NAME,
    version=config.APP_VERSION,
    description="End-to-end MLOps Capstone API serving dataset previews, health checks, and Week 1 model metrics.",
)


@app.get("/")
def root():
    """Root endpoint listing available API routes."""
    return {
        "project": config.APP_NAME,
        "version": config.APP_VERSION,
        "environment": config.APP_ENV,
        "endpoints": {
            "health": "/health",
            "data_preview": "/data/preview",
            "model_results": "/model/results",
            "docs": "/docs",
        },
    }


@app.get("/health")
def health_check():
    """Health check endpoint returning HTTP 200 and project readiness status."""
    return {
        "status": "healthy",
        "service": config.APP_NAME,
        "version": config.APP_VERSION,
        "dataset_ready": config.SAMPLE_DATASET_PATH.exists(),
        "results_ready": config.RESULTS_CSV_PATH.exists(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/data/preview")
def preview_dataset(rows: int = 5):
    """Load sample_dataset.csv and return schema metadata plus a row preview."""
    if not config.SAMPLE_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found at {config.SAMPLE_DATASET_PATH}. Run day4/generate_datasets.py first.",
        )

    df = load_csv_dataset(config.SAMPLE_DATASET_PATH)
    summary = get_dataset_summary(df)
    preview_rows = max(1, min(rows, 20))
    summary["preview"] = df.head(preview_rows).to_dict(orient="records")
    return summary


@app.get("/model/results")
def get_model_results():
    """Return latest tracked Week 1 model evaluation metrics from results/week1_results.csv."""
    if not config.RESULTS_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Results file not found yet. Run day5/visualization_and_mlflow.py first.",
        )

    results_df = pd.read_csv(config.RESULTS_CSV_PATH)
    return {
        "source": str(config.RESULTS_CSV_PATH.relative_to(config.BASE_DIR)),
        "records": results_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=config.API_HOST, port=config.API_PORT, reload=True)
