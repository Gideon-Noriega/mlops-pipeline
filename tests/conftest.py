"""Shared test fixtures for the MLOps pipeline test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_raw_data() -> pd.DataFrame:
    """Generate a small sample of raw transaction data for testing."""
    rng = np.random.default_rng(42)
    n_samples = 200

    categories = ["grocery", "gas_station", "restaurant", "online_shopping"]
    base_timestamp = pd.Timestamp("2024-01-01")
    time_offsets = pd.to_timedelta(rng.uniform(0, 7 * 24 * 3600, size=n_samples), unit="s")

    df = pd.DataFrame(
        {
            "transaction_id": [f"txn_{i:08d}" for i in range(n_samples)],
            "customer_id": rng.choice(20, size=n_samples),
            "timestamp": base_timestamp + time_offsets,
            "amount": rng.lognormal(mean=3.5, sigma=1.0, size=n_samples),
            "merchant_category": rng.choice(categories, size=n_samples),
            "distance_from_home": rng.exponential(scale=10.0, size=n_samples),
            "is_fraud": np.concatenate(
                [np.zeros(n_samples - 10), np.ones(10)]
            )[rng.permutation(n_samples)].astype(int),
            "merchant_lat": rng.uniform(30.0, 45.0, size=n_samples),
            "merchant_lon": rng.uniform(-120.0, -75.0, size=n_samples),
            "home_lat": rng.uniform(30.0, 45.0, size=n_samples),
            "home_lon": rng.uniform(-120.0, -75.0, size=n_samples),
        }
    )

    return df.sort_values("timestamp").reset_index(drop=True)


@pytest.fixture
def sample_features(sample_raw_data: pd.DataFrame) -> pd.DataFrame:
    """Generate sample features from raw data."""
    from src.data.feature_engineering import build_features

    return build_features(sample_raw_data, include_target=True)


@pytest.fixture
def sample_predictions() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate sample predictions for evaluation tests."""
    rng = np.random.default_rng(42)
    n = 100

    y_true = np.concatenate([np.zeros(90), np.ones(10)])
    y_proba = np.clip(y_true + rng.normal(0, 0.3, size=n), 0, 1)
    y_pred = (y_proba >= 0.5).astype(int)

    return y_true, y_pred, y_proba
