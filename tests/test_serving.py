"""Tests for the FastAPI model serving endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.serving.schemas import TransactionFeatures


@pytest.fixture
def sample_transaction() -> dict:
    """Create a sample transaction request payload."""
    return {
        "transaction_amount_zscore": 1.5,
        "amount_to_avg_ratio": 2.0,
        "log_amount": 4.5,
        "amount_percentile": 0.85,
        "hour_of_day": 14,
        "hour_sin": 0.5,
        "hour_cos": -0.866,
        "day_of_week": 3,
        "is_weekend": 0,
        "is_night": 0,
        "time_since_last_transaction": 3600.0,
        "merchant_category_risk_score": 0.05,
        "log_distance": 2.3,
        "distance_zscore": 1.2,
        "is_far_from_home": 0,
        "transaction_frequency_1h": 1,
        "transaction_frequency_6h": 3,
        "transaction_frequency_24h": 8,
    }


class TestSchemas:
    """Tests for Pydantic request/response schemas."""

    def test_valid_transaction(self, sample_transaction: dict) -> None:
        """Valid transaction should pass validation."""
        features = TransactionFeatures(**sample_transaction)
        assert features.hour_of_day == 14

    def test_invalid_hour(self, sample_transaction: dict) -> None:
        """Invalid hour should raise validation error."""
        sample_transaction["hour_of_day"] = 25
        with pytest.raises(Exception):
            TransactionFeatures(**sample_transaction)

    def test_invalid_probability_range(self, sample_transaction: dict) -> None:
        """Amount percentile outside [0,1] should fail."""
        sample_transaction["amount_percentile"] = 1.5
        with pytest.raises(Exception):
            TransactionFeatures(**sample_transaction)


class TestHealthEndpoint:
    """Tests for the health check endpoint (without model)."""

    def test_health_returns_status(self) -> None:
        """Health endpoint should return a status field."""
        from src.serving.app import app

        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
