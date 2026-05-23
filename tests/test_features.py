"""Tests for feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import (
    build_features,
    compute_amount_features,
    compute_distance_features,
    compute_merchant_risk_score,
    compute_temporal_features,
    compute_transaction_frequency,
)


class TestTemporalFeatures:
    """Tests for temporal feature extraction."""

    def test_hour_of_day_range(self, sample_raw_data: pd.DataFrame) -> None:
        """Hour of day should be between 0 and 23."""
        result = compute_temporal_features(sample_raw_data)
        assert result["hour_of_day"].between(0, 23).all()

    def test_is_weekend_binary(self, sample_raw_data: pd.DataFrame) -> None:
        """Weekend flag should be 0 or 1."""
        result = compute_temporal_features(sample_raw_data)
        assert set(result["is_weekend"].unique()).issubset({0, 1})

    def test_cyclical_encoding(self, sample_raw_data: pd.DataFrame) -> None:
        """Cyclical encodings should be between -1 and 1."""
        result = compute_temporal_features(sample_raw_data)
        assert result["hour_sin"].between(-1, 1).all()
        assert result["hour_cos"].between(-1, 1).all()

    def test_time_since_last_nonnegative(self, sample_raw_data: pd.DataFrame) -> None:
        """Time since last transaction should be non-negative."""
        result = compute_temporal_features(sample_raw_data)
        assert (result["time_since_last_transaction"] >= 0).all()


class TestAmountFeatures:
    """Tests for amount-based features."""

    def test_zscore_mean_near_zero(self, sample_raw_data: pd.DataFrame) -> None:
        """Z-score should have mean approximately 0."""
        result = compute_amount_features(sample_raw_data)
        assert abs(result["transaction_amount_zscore"].mean()) < 0.1

    def test_amount_ratio_positive(self, sample_raw_data: pd.DataFrame) -> None:
        """Amount to average ratio should be positive."""
        result = compute_amount_features(sample_raw_data)
        assert (result["amount_to_avg_ratio"] > 0).all()

    def test_log_amount_nonnegative(self, sample_raw_data: pd.DataFrame) -> None:
        """Log amount should be non-negative."""
        result = compute_amount_features(sample_raw_data)
        assert (result["log_amount"] >= 0).all()


class TestMerchantRiskScore:
    """Tests for merchant risk score computation."""

    def test_risk_scores_in_range(self, sample_raw_data: pd.DataFrame) -> None:
        """Risk scores should be between 0 and 1."""
        result = compute_merchant_risk_score(sample_raw_data)
        assert result["merchant_category_risk_score"].between(0, 1).all()

    def test_custom_risk_scores(self, sample_raw_data: pd.DataFrame) -> None:
        """Custom risk scores should be applied correctly."""
        custom_scores = {"grocery": 0.1, "gas_station": 0.2, "restaurant": 0.3, "online_shopping": 0.4}
        result = compute_merchant_risk_score(sample_raw_data, risk_scores=custom_scores)
        for category, score in custom_scores.items():
            mask = result["merchant_category"] == category
            if mask.any():
                assert (result.loc[mask, "merchant_category_risk_score"] == score).all()


class TestDistanceFeatures:
    """Tests for distance-based features."""

    def test_log_distance_nonnegative(self, sample_raw_data: pd.DataFrame) -> None:
        """Log distance should be non-negative."""
        result = compute_distance_features(sample_raw_data)
        assert (result["log_distance"] >= 0).all()

    def test_far_from_home_binary(self, sample_raw_data: pd.DataFrame) -> None:
        """Far from home flag should be binary."""
        result = compute_distance_features(sample_raw_data)
        assert set(result["is_far_from_home"].unique()).issubset({0, 1})


class TestBuildFeatures:
    """Tests for the full feature pipeline."""

    def test_output_columns(self, sample_raw_data: pd.DataFrame) -> None:
        """Output should contain all expected feature columns."""
        result = build_features(sample_raw_data)
        expected_cols = [
            "transaction_amount_zscore",
            "amount_to_avg_ratio",
            "hour_of_day",
            "is_weekend",
            "merchant_category_risk_score",
            "transaction_frequency_1h",
            "is_fraud",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_no_null_values(self, sample_raw_data: pd.DataFrame) -> None:
        """Features should not contain null values."""
        result = build_features(sample_raw_data)
        assert result.isnull().sum().sum() == 0

    def test_preserves_row_count(self, sample_raw_data: pd.DataFrame) -> None:
        """Feature engineering should not change the number of rows."""
        result = build_features(sample_raw_data)
        assert len(result) == len(sample_raw_data)
