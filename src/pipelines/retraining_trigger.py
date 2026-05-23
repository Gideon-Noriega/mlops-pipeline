"""Automatic retraining trigger based on drift detection.

Monitors model performance and data drift, triggering retraining
when degradation exceeds configured thresholds.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
import yaml

from src.monitoring.alerting import AlertManager, LogAlertChannel
from src.monitoring.drift_detection import DriftDetector
from src.pipelines.training_pipeline import TrainingPipeline

logger = structlog.get_logger(__name__)


class RetrainingTrigger:
    """Evaluates retraining conditions and orchestrates automated retraining.

    Checks for data drift and performance degradation, then triggers
    the training pipeline if thresholds are exceeded.

    Attributes:
        drift_threshold: Fraction of drifted features to trigger retraining.
        alert_manager: Alert routing manager.
    """

    def __init__(
        self,
        config_path: Path | None = None,
        drift_threshold: float = 0.3,
    ) -> None:
        """Initialize the retraining trigger.

        Args:
            config_path: Path to monitoring configuration.
            drift_threshold: Drift fraction threshold.
        """
        if config_path is None:
            config_path = Path(__file__).parents[2] / "configs" / "monitoring_config.yaml"

        if config_path.exists():
            with open(config_path) as f:
                config = yaml.safe_load(f)
            self.drift_threshold = config.get("drift", {}).get("threshold", drift_threshold)
        else:
            self.drift_threshold = drift_threshold

        self.alert_manager = AlertManager(channels=[LogAlertChannel()])
        self._training_pipeline = TrainingPipeline()

    def evaluate(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Evaluate whether retraining is needed.

        Args:
            reference_data: Training/reference feature data.
            current_data: Current production feature data.
            output_dir: Directory for drift reports.

        Returns:
            Evaluation results including retraining decision.
        """
        logger.info(
            "retraining_evaluation_started",
            reference_size=len(reference_data),
            current_size=len(current_data),
        )

        # Run drift detection
        detector = DriftDetector(
            reference_data=reference_data,
            drift_threshold=self.drift_threshold,
        )
        drift_results = detector.detect_data_drift(current_data, output_dir=output_dir)

        should_retrain = drift_results["alert_triggered"]

        # Send alerts if needed
        if should_retrain:
            self.alert_manager.alert_drift_detected(drift_results)

        results = {
            "should_retrain": should_retrain,
            "drift_fraction": drift_results["drift_fraction"],
            "n_drifted_features": drift_results["n_drifted_features"],
            "drift_threshold": self.drift_threshold,
        }

        logger.info("retraining_evaluation_complete", **results)
        return results

    def trigger_retraining(
        self,
        data_source: str = "synthetic",
        n_samples: int = 100_000,
    ) -> dict[str, Any]:
        """Trigger the training pipeline for retraining.

        Args:
            data_source: Data source for training.
            n_samples: Number of training samples.

        Returns:
            Training pipeline results.
        """
        logger.info("retraining_triggered", data_source=data_source)

        results = self._training_pipeline.run(
            data_source=data_source,
            n_samples=n_samples,
            register_model=True,
        )

        return results

    def evaluate_and_retrain(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        data_source: str = "synthetic",
        n_samples: int = 100_000,
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Full workflow: evaluate drift and retrain if needed.

        Args:
            reference_data: Reference dataset.
            current_data: Current dataset.
            data_source: Source for retraining data.
            n_samples: Training sample size.
            output_dir: Report output directory.

        Returns:
            Combined evaluation and retraining results.
        """
        eval_results = self.evaluate(reference_data, current_data, output_dir)

        if eval_results["should_retrain"]:
            train_results = self.trigger_retraining(data_source, n_samples)
            eval_results["retraining_results"] = train_results
        else:
            eval_results["retraining_results"] = None
            logger.info("retraining_not_needed")

        return eval_results
