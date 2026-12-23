"""Week 4 Day 5: Production FastAPI Model Serving Application."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from preprocessing.pipeline import engineer_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "tuned_model.pkl"

# Structured request logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("week4_model_api")

app = FastAPI(
    title="MLOps Capstone — Production Prediction API",
    version="1.0.0",
    description="Dockerised FastAPI service serving the Week 4 tuned breast cancer diagnostic classifier.",
)

# Load serialized tuned pipeline once at startup
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
FEATURE_NAMES: List[str] = list(getattr(model, "feature_names_in_", [])) if model is not None else []


class PredictRequest(BaseModel):
    """Validated feature payload accepting the 30 raw numeric tumor measurements."""

    features: Dict[str, float] = Field(
        ...,
        description="Dictionary mapping the 30 raw measurement column names to numeric values.",
    )


class PredictResponse(BaseModel):
    """Structured prediction response."""

    predicted_class: int
    diagnosis: str
    probability_benign: float
    probability_malignant: float
    model_version: str
    timestamp: str


@app.get("/health")
def health():
    """Health probe endpoint returning status ok and active model artifact name."""
    return {
        "status": "ok",
        "model": MODEL_PATH.name if model is not None else "missing",
        "model_loaded": model is not None,
        "expected_features_count": len(FEATURE_NAMES),
    }


@app.get("/model/info")
def model_info():
    """Return active model metadata and expected feature names."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded.")
    return {
        "model_path": str(MODEL_PATH.name),
        "pipeline_steps": list(model.named_steps.keys()),
        "estimator": type(model.named_steps["clf"]).__name__,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    """Validate input schema, engineer Week 2 features, log request, and return prediction."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded.")

    try:
        raw_df = pd.DataFrame([payload.features])
        # Compute engineered features identically to training (zero train/serve skew)
        required_raw = [
            "mean radius", "mean perimeter", "mean area",
            "mean compactness", "mean concavity", "worst radius",
        ]
        missing_raw = [c for c in required_raw if c not in raw_df.columns]
        if missing_raw:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required input feature(s): {missing_raw}",
            )

        eng_df = engineer_features(raw_df)

        missing_final = [c for c in FEATURE_NAMES if c not in eng_df.columns]
        if missing_final:
            raise HTTPException(
                status_code=422,
                detail=f"Missing expected feature(s) after engineering: {missing_final}",
            )

        X_in = eng_df[FEATURE_NAMES]
        pred_class = int(model.predict(X_in)[0])
        proba = model.predict_proba(X_in)[0]
        prob_malig = float(proba[0])
        prob_benign = float(proba[1])
        diagnosis = "benign" if pred_class == 1 else "malignant"

        logger.info(
            "PREDICT | class=%d (%s) | p_benign=%.4f | p_malignant=%.4f",
            pred_class, diagnosis, prob_benign, prob_malig,
        )

        return PredictResponse(
            predicted_class=pred_class,
            diagnosis=diagnosis,
            probability_benign=round(prob_benign, 4),
            probability_malignant=round(prob_malig, 4),
            model_version="week4_tuned_v1",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
