"""
Optional REST API for Customer Churn Prediction (FastAPI)
Run locally: uvicorn api:app --host 0.0.0.0 --port 8000
Docs available at: http://localhost:8000/docs
"""

import json
import os
from typing import Any, Dict, List
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from train import train_and_save

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "churn_pipeline.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

if not os.path.exists(PIPELINE_PATH) or not os.path.exists(METADATA_PATH):
    train_and_save()

pipeline = joblib.load(PIPELINE_PATH)
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API serving the trained Customer Churn ML pipeline",
    version="1.0.0",
)


class CustomerPayload(BaseModel):
    features: Dict[str, Any]


class BatchPayload(BaseModel):
    customers: List[Dict[str, Any]]


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": metadata["best_model"], "roc_auc": metadata["metrics"]["roc_auc"]}


@app.get("/schema")
def get_schema():
    return {"feature_order": metadata["feature_order"], "schema": metadata["schema"]}


@app.post("/predict")
def predict_single(payload: CustomerPayload):
    feature_order = metadata["feature_order"]
    missing = [c for c in feature_order if c not in payload.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required features: {missing}")

    df = pd.DataFrame([payload.features])[feature_order]
    prob = float(pipeline.predict_proba(df)[0][1])
    risk_tier = "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low")
    return {
        "will_churn": prob >= 0.5,
        "churn_probability": round(prob, 4),
        "risk_tier": risk_tier,
    }


@app.post("/predict-batch")
def predict_batch(payload: BatchPayload):
    feature_order = metadata["feature_order"]
    df = pd.DataFrame(payload.customers)
    missing = [c for c in feature_order if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required features: {missing}")

    probs = pipeline.predict_proba(df[feature_order])[:, 1]
    results = [
        {
            "will_churn": bool(p >= 0.5),
            "churn_probability": round(float(p), 4),
            "risk_tier": "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low"),
        }
        for p in probs
    ]
    return {"count": len(results), "predictions": results}
