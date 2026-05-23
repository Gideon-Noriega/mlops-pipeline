"""Pydantic request/response schemas for the model serving API.

Defines strict input validation and structured output formats for
the fraud detection prediction endpoints.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    """Input features for a single transaction prediction.

    All features should be pre-computed from the feature engineering pipeline.
    """

    transaction_amount_zscore: float = Field(
        ..., description="Z-score of transaction amount"
    )
    amount_to_avg_ratio: float = Field(
        ..., ge=0, description="Ratio of amount to customer average"
    )
    log_amount: float = Field(
        ..., ge=0, description="Log-transformed transaction amount"
    )
    amount_percentile: float = Field(
        ..., ge=0, le=1, description="Amount percentile within customer history"
    )
    hour_of_day: int = Field(
        ..., ge=0, le=23, description="Hour of the transaction (0-23)"
    )
    hour_sin: float = Field(
        ..., ge=-1, le=1, description="Sine-encoded hour"
    )
    hour_cos: float = Field(
        ..., ge=-1, le=1, description="Cosine-encoded hour"
    )
    day_of_week: int = Field(
        ..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)"
    )
    is_weekend: int = Field(
        ..., ge=0, le=1, description="Whether transaction is on weekend"
    )
    is_night: int = Field(
        ..., ge=0, le=1, description="Whether transaction is at night (22:00-05:00)"
    )
    time_since_last_transaction: float = Field(
        ..., ge=0, description="Seconds since customer's last transaction"
    )
    merchant_category_risk_score: float = Field(
        ..., ge=0, le=1, description="Risk score of merchant category"
    )
    log_distance: float = Field(
        ..., ge=0, description="Log-transformed distance from home"
    )
    distance_zscore: float = Field(
        ..., description="Z-score of distance from customer's typical distance"
    )
    is_far_from_home: int = Field(
        ..., ge=0, le=1, description="Whether transaction is far from home"
    )
    transaction_frequency_1h: int = Field(
        ..., ge=0, description="Number of transactions in past 1 hour"
    )
    transaction_frequency_6h: int = Field(
        ..., ge=0, description="Number of transactions in past 6 hours"
    )
    transaction_frequency_24h: int = Field(
        ..., ge=0, description="Number of transactions in past 24 hours"
    )


class PredictionResponse(BaseModel):
    """Response from single prediction endpoint."""

    is_fraud: bool = Field(..., description="Whether the transaction is predicted as fraud")
    fraud_probability: float = Field(
        ..., ge=0, le=1, description="Probability of fraud (0-1)"
    )
    threshold: float = Field(..., description="Classification threshold used")
    model_name: str = Field(..., description="Name of the model used")
    model_version: str = Field(..., description="Version of the model used")


class BatchPredictionRequest(BaseModel):
    """Request for batch prediction endpoint."""

    transactions: list[TransactionFeatures] = Field(
        ..., min_length=1, max_length=10000, description="List of transactions to score"
    )


class BatchPredictionResponse(BaseModel):
    """Response from batch prediction endpoint."""

    predictions: list[PredictionResponse] = Field(..., description="List of predictions")
    total_transactions: int = Field(..., description="Total transactions scored")
    total_flagged: int = Field(..., description="Number flagged as fraud")
    fraud_rate: float = Field(..., description="Proportion flagged as fraud")


class HealthResponse(BaseModel):
    """Response from health check endpoint."""

    status: str = Field(..., description="Service health status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_name: Optional[str] = Field(None, description="Loaded model name")
    model_version: Optional[str] = Field(None, description="Loaded model version")


class ModelInfoResponse(BaseModel):
    """Response from model info endpoint."""

    model_name: str = Field(..., description="Model name in registry")
    model_version: str = Field(..., description="Model version")
    model_stage: str = Field(..., description="Model stage (Production/Staging)")
    metrics: dict[str, float] = Field(..., description="Model performance metrics")
    features: list[str] = Field(..., description="Expected input feature names")
    threshold: float = Field(..., description="Classification threshold")
