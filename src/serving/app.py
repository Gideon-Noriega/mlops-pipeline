"""FastAPI model serving application for fraud detection.

Provides REST endpoints for real-time and batch fraud scoring with
model versioning, health checks, and prediction latency tracking.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.models.predict import FraudPredictor, MLflowModelStore
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TransactionFeatures,
)

logger = structlog.get_logger(__name__)

# Global state
predictor: FraudPredictor | None = None
model_info: dict[str, Any] = {}
prediction_latencies: list[float] = []


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for model loading.

    Loads the model on startup and cleans up on shutdown.

    Args:
        app: FastAPI application instance.

    Yields:
        None after successful initialization.
    """
    global predictor, model_info

    model_name = os.getenv("MODEL_NAME", "fraud-detection")
    model_stage = os.getenv("MODEL_STAGE", "Production")
    threshold = float(os.getenv("MODEL_THRESHOLD", "0.5"))

    try:
        model_store = MLflowModelStore()
        predictor = FraudPredictor(
            model_store=model_store,
            model_name=model_name,
            model_stage=model_stage,
            threshold=threshold,
        )
        model_info = model_store.get_model_info(model_name, model_stage)
        logger.info(
            "model_loaded_on_startup",
            model_name=model_name,
            model_stage=model_stage,
        )
    except Exception as e:
        logger.error("model_load_failed", error=str(e))
        # Allow server to start without model for health checks
        predictor = None
        model_info = {"error": str(e)}

    yield

    # Cleanup
    logger.info("application_shutdown")


app = FastAPI(
    title="Fraud Detection Model Server",
    description="Real-time credit card fraud detection scoring API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns:
        Current service health status and model state.
    """
    return HealthResponse(
        status="healthy" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        model_name=model_info.get("model_name"),
        model_version=model_info.get("version"),
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info() -> ModelInfoResponse:
    """Get current model information and metrics.

    Returns:
        Model metadata including version, metrics, and expected features.

    Raises:
        HTTPException: If no model is loaded.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfoResponse(
        model_name=predictor.model_name,
        model_version=model_info.get("version", "unknown"),
        model_stage=predictor.model_stage,
        metrics=model_info.get("metrics", {}),
        features=predictor.feature_names,
        threshold=predictor.threshold,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionFeatures) -> PredictionResponse:
    """Score a single transaction for fraud.

    Args:
        transaction: Transaction features to score.

    Returns:
        Fraud prediction with probability and metadata.

    Raises:
        HTTPException: If model is not loaded or prediction fails.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Convert to DataFrame
        features_df = pd.DataFrame([transaction.model_dump()])

        # Make prediction
        result = predictor.predict(features_df)

        latency = time.time() - start_time
        prediction_latencies.append(latency)

        # Keep only last 1000 latencies
        if len(prediction_latencies) > 1000:
            prediction_latencies.pop(0)

        logger.info(
            "prediction_made",
            is_fraud=result["is_fraud"],
            probability=round(result["fraud_probability"], 4),
            latency_ms=round(latency * 1000, 2),
        )

        return PredictionResponse(
            is_fraud=result["is_fraud"],
            fraud_probability=result["fraud_probability"],
            threshold=result["threshold"],
            model_name=result["model_name"],
            model_version=model_info.get("version", "unknown"),
        )

    except Exception as e:
        logger.error("prediction_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score a batch of transactions for fraud.

    Args:
        request: Batch of transaction features.

    Returns:
        Batch prediction results with summary statistics.

    Raises:
        HTTPException: If model is not loaded or prediction fails.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Convert to DataFrame
        features_df = pd.DataFrame([t.model_dump() for t in request.transactions])

        # Make batch predictions
        results_df = predictor.predict_batch(features_df)

        predictions = [
            PredictionResponse(
                is_fraud=bool(row["is_fraud"]),
                fraud_probability=float(row["fraud_probability"]),
                threshold=float(row["threshold"]),
                model_name=predictor.model_name,
                model_version=model_info.get("version", "unknown"),
            )
            for _, row in results_df.iterrows()
        ]

        total_flagged = int(results_df["is_fraud"].sum())
        fraud_rate = float(results_df["is_fraud"].mean())

        latency = time.time() - start_time
        logger.info(
            "batch_prediction_made",
            n_transactions=len(request.transactions),
            n_flagged=total_flagged,
            latency_ms=round(latency * 1000, 2),
        )

        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=len(predictions),
            total_flagged=total_flagged,
            fraud_rate=fraud_rate,
        )

    except Exception as e:
        logger.error("batch_prediction_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    """Get serving metrics including latency statistics.

    Returns:
        Dictionary of serving performance metrics.
    """
    if not prediction_latencies:
        return {"total_predictions": 0, "message": "No predictions yet"}

    import numpy as np

    latencies_ms = [l * 1000 for l in prediction_latencies]

    return {
        "total_predictions": len(prediction_latencies),
        "latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "median": round(float(np.median(latencies_ms)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
            "max": round(float(np.max(latencies_ms)), 2),
        },
    }
