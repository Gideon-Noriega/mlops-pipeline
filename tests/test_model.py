"""Tests for model training and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import (
    evaluate_model,
    find_optimal_threshold,
)
from src.models.predict import FraudPredictor


class TestEvaluation:
    """Tests for model evaluation metrics."""

    def test_metrics_keys(
        self, sample_predictions: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Evaluation should return all expected metric keys."""
        y_true, y_pred, y_proba = sample_predictions
        metrics = evaluate_model(y_true, y_pred, y_proba)

        required_keys = ["accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr"]
        for key in required_keys:
            assert key in metrics, f"Missing metric: {key}"

    def test_metrics_in_range(
        self, sample_predictions: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """All metrics should be between 0 and 1."""
        y_true, y_pred, y_proba = sample_predictions
        metrics = evaluate_model(y_true, y_pred, y_proba)

        for key in ["accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr"]:
            assert 0 <= metrics[key] <= 1, f"{key} out of range: {metrics[key]}"

    def test_confusion_matrix_sum(
        self, sample_predictions: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Confusion matrix values should sum to total samples."""
        y_true, y_pred, y_proba = sample_predictions
        metrics = evaluate_model(y_true, y_pred, y_proba)

        total = (
            metrics["true_positives"]
            + metrics["false_positives"]
            + metrics["true_negatives"]
            + metrics["false_negatives"]
        )
        assert total == len(y_true)


class TestOptimalThreshold:
    """Tests for threshold optimization."""

    def test_threshold_in_range(
        self, sample_predictions: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Optimal threshold should be between 0.1 and 0.9."""
        y_true, _, y_proba = sample_predictions
        threshold, score = find_optimal_threshold(y_true, y_proba)
        assert 0.1 <= threshold <= 0.9

    def test_score_positive(
        self, sample_predictions: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> None:
        """Optimal score should be positive."""
        y_true, _, y_proba = sample_predictions
        _, score = find_optimal_threshold(y_true, y_proba)
        assert score > 0


class TestFraudPredictor:
    """Tests for the FraudPredictor class."""

    def test_predict_returns_dict(self, sample_features: pd.DataFrame) -> None:
        """Single prediction should return a dictionary."""
        from xgboost import XGBClassifier

        # Train a simple model
        feature_cols = [
            col for col in sample_features.columns
            if col not in ["transaction_id", "customer_id", "is_fraud"]
        ]
        X = sample_features[feature_cols]
        y = sample_features["is_fraud"]

        model = XGBClassifier(n_estimators=10, max_depth=3, use_label_encoder=False, eval_metric="logloss")
        model.fit(X, y, verbose=False)

        predictor = FraudPredictor(model=model, threshold=0.5)
        result = predictor.predict(X.iloc[[0]])

        assert "is_fraud" in result
        assert "fraud_probability" in result
        assert isinstance(result["is_fraud"], bool)
        assert 0 <= result["fraud_probability"] <= 1

    def test_batch_predict_shape(self, sample_features: pd.DataFrame) -> None:
        """Batch prediction should return correct shape."""
        from xgboost import XGBClassifier

        feature_cols = [
            col for col in sample_features.columns
            if col not in ["transaction_id", "customer_id", "is_fraud"]
        ]
        X = sample_features[feature_cols]
        y = sample_features["is_fraud"]

        model = XGBClassifier(n_estimators=10, max_depth=3, use_label_encoder=False, eval_metric="logloss")
        model.fit(X, y, verbose=False)

        predictor = FraudPredictor(model=model, threshold=0.5)
        result = predictor.predict_batch(X)

        assert len(result) == len(X)
        assert "fraud_probability" in result.columns
        assert "is_fraud" in result.columns
