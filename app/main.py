"""HTTP entry point for the Zomato Order Intelligence models."""

from __future__ import annotations

import logging
from pathlib import Path

from src.parte import ModelRegistry


ROOT = Path(__file__).resolve().parents[1]
registry = ModelRegistry(ROOT)
logger = logging.getLogger("zomato-platform")
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO)

try:
    from fastapi import FastAPI, HTTPException

    app = FastAPI(
        title="Zomato Order Intelligence Platform",
        version="1.0.0",
        description="Responsible delivery, cancellation, anomaly, recommendation, and support APIs.",
    )

    @app.get("/health")
    def health():
        return registry.health()

    @app.post("/predict/delivery")
    def predict_delivery(payload: dict):
        try:
            return {"predicted_delivery_time_min": registry.predict_delivery(payload)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/predict/cancellation")
    def predict_cancellation(payload: dict):
        try:
            return {"predictions": registry.predict_cancellation(payload)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/predict/anomaly")
    def predict_anomaly(payload: dict):
        try:
            return {"predictions": registry.predict_anomaly(payload)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/recommend")
    def recommend(payload: dict):
        user_id = payload.get("user_id")
        k = int(payload.get("k", 5))
        if user_id is None:
            raise HTTPException(status_code=400, detail="user_id is required")
        return {"user_id": int(user_id), "restaurant_ids": registry.recommend(int(user_id), k)}

    @app.post("/support")
    def support(payload: dict):
        query = str(payload.get("query", ""))
        return registry.answer_support(query)

except ImportError:
    app = None
