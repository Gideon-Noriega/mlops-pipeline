"""Tests for data validation schemas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.data_validation import DataValidator


class TestRawDataValidation:
    """Tests for raw transaction data validation."""

    def test_valid_data_passes(self, sample_raw_data: pd.DataFrame) -> None:
        """Valid raw data should pass validation."""
        validator = DataValidator()
        is_valid, errors = validator.validate(sample_raw_data, stage="raw", raise_on_error=False)
        assert is_valid
        assert len(errors) == 0

    def test_invalid_amount_fails(self, sample_raw_data: pd.DataFrame) -> None:
        """Negative amounts should fail validation."""
        validator = DataValidator()
        bad_data = sample_raw_data.copy()
        bad_data.loc[0, "amount"] = -10.0

        is_valid, errors = validator.validate(bad_data, stage="raw", raise_on_error=False)
        assert not is_valid

    def test_invalid_fraud_label_fails(self, sample_raw_data: pd.DataFrame) -> None:
        """Invalid fraud labels should fail validation."""
        validator = DataValidator()
        bad_data = sample_raw_data.copy()
        bad_data.loc[0, "is_fraud"] = 5

        is_valid, errors = validator.validate(bad_data, stage="raw", raise_on_error=False)
        assert not is_valid


class TestClassBalance:
    """Tests for class balance checking."""

    def test_normal_balance(self, sample_raw_data: pd.DataFrame) -> None:
        """Normal fraud ratio should pass balance check."""
        validator = DataValidator()
        result = validator.check_class_balance(sample_raw_data)
        assert result is True

    def test_extreme_imbalance(self) -> None:
        """Extremely imbalanced data should fail."""
        validator = DataValidator()
        df = pd.DataFrame({"is_fraud": [0] * 1000})
        result = validator.check_class_balance(df, min_positive_ratio=0.001)
        assert result is False


class TestDataFreshness:
    """Tests for data freshness checking."""

    def test_fresh_data(self, sample_raw_data: pd.DataFrame) -> None:
        """Recent data should pass freshness check."""
        validator = DataValidator()
        # Set timestamps to recent
        fresh_data = sample_raw_data.copy()
        fresh_data["timestamp"] = pd.Timestamp.now() - pd.Timedelta(hours=1)
        result = validator.check_data_freshness(fresh_data, max_age_hours=48.0)
        assert result is True

    def test_stale_data(self, sample_raw_data: pd.DataFrame) -> None:
        """Old data should fail freshness check."""
        validator = DataValidator()
        stale_data = sample_raw_data.copy()
        stale_data["timestamp"] = pd.Timestamp("2020-01-01")
        result = validator.check_data_freshness(stale_data, max_age_hours=48.0)
        assert result is False
