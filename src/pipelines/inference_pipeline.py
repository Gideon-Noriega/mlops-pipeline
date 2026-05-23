"""Batch inference pipeline.

Processes batches of transactions through the feature engineering
and model scoring pipeline, outputting fraud predictions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import structlog

from src.data.feature_engineering import build_features
from src.models.predict import FraudPredictor, MLflowModelStore

logger = structlog.get_logger(__name__)


class InferencePipeline:
    """Batch inference pipeline for scoring transaction data.

    Loads a production model, applies feature engineering to raw transactions,
    and generates fraud predictions with probabilities.

    Attributes:
        predictor: FraudPredictor instance with loaded model.
        model_name: Name of the loaded model.
    """

    def __init__(
        self,
        model_name: str = "fraud-detection",
        model_stage: str = "Production",
        threshold: float = 0.5,
    ) -> None:
        """Initialize the inference pipeline.

        Args:
            model_name: MLflow registered model name.
            model_stage: Model stage to load.
            threshold: Classification threshold.
        """
        self.model_name = model_name
        self.model_stage = model_stage

        model_store = MLflowModelStore()
        self.predictor = FraudPredictor(
            model_store=model_store,
            model_name=model_name,
            model_stage=model_stage,
            threshold=threshold,
        )

        logger.info(
            "inference_pipeline_initialized",
            model_name=model_name,
            model_stage=model_stage,
        )

    def run(
        self,
        input_path: Path | str | None = None,
        input_df: pd.DataFrame | None = None,
        output_path: Path | str | None = None,
    ) -> pd.DataFrame:
        """Run batch inference on transaction data.

        Args:
            input_path: Path to raw transaction data (parquet).
            input_df: Pre-loaded DataFrame of raw transactions.
            output_path: Path to save predictions.

        Returns:
            DataFrame with original data and prediction columns.

        Raises:
            ValueError: If neither input_path nor input_df is provided.
        """
        # Load data
        if input_df is not None:
            raw_df = input_df
        elif input_path is not None:
            raw_df = pd.read_parquet(input_path)
        else:
            raise ValueError("Either input_path or input_df must be provided")

        logger.info("batch_inference_started", n_transactions=len(raw_df))

        # Build features
        features_df = build_features(raw_df, include_target=False)

        # Get feature columns only (exclude IDs)
        feature_cols = [
            col for col in features_df.columns if col not in ["transaction_id", "customer_id"]
        ]
        X = features_df[feature_cols]

        # Make predictions
        predictions_df = self.predictor.predict_batch(X)

        # Combine with original data
        result = raw_df.copy()
        result["fraud_probability"] = predictions_df["fraud_probability"].values
        result["is_fraud_predicted"] = predictions_df["is_fraud"].values
        result["model_name"] = self.model_name
        result["model_stage"] = self.model_stage

        # Save if output path specified
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.to_parquet(output_path, index=False)
            logger.info("predictions_saved", path=str(output_path), n_predictions=len(result))

        n_flagged = int(result["is_fraud_predicted"].sum())
        logger.info(
            "batch_inference_complete",
            n_transactions=len(result),
            n_flagged=n_flagged,
            flag_rate=round(n_flagged / len(result), 4),
        )

        return result


def run_batch_inference(
    input_path: str,
    output_path: str,
    model_name: str = "fraud-detection",
    model_stage: str = "Production",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Convenience function for running batch inference from CLI/Airflow.

    Args:
        input_path: Path to input data.
        output_path: Path for output predictions.
        model_name: Model name in registry.
        model_stage: Model stage.
        threshold: Classification threshold.

    Returns:
        Summary of inference results.
    """
    pipeline = InferencePipeline(
        model_name=model_name,
        model_stage=model_stage,
        threshold=threshold,
    )

    result = pipeline.run(input_path=Path(input_path), output_path=Path(output_path))

    return {
        "n_transactions": len(result),
        "n_flagged": int(result["is_fraud_predicted"].sum()),
        "flag_rate": float(result["is_fraud_predicted"].mean()),
        "output_path": output_path,
    }
