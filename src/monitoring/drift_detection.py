"""Data drift detection using Evidently AI.

Monitors feature distributions and model performance over time,
generating drift reports and triggering alerts when significant
drift is detected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from evidently.report import Report

logger = structlog.get_logger(__name__)


def load_monitoring_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load monitoring configuration.

    Args:
        config_path: Path to monitoring_config.yaml.

    Returns:
        Monitoring configuration dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).parents[2] / "configs" / "monitoring_config.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


class DriftDetector:
    """Detects data and target drift between reference and current datasets.

    Uses Evidently AI to compute statistical tests for drift detection
    including KS test, PSI, and chi-squared tests.

    Attributes:
        reference_data: Reference (training) dataset for comparison.
        feature_columns: List of feature column names to monitor.
        drift_threshold: Proportion of drifted features to trigger alert.
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        feature_columns: list[str] | None = None,
        target_column: str | None = "is_fraud",
        drift_threshold: float = 0.3,
        config_path: Path | None = None,
    ) -> None:
        """Initialize the drift detector.

        Args:
            reference_data: Reference dataset (typically training data).
            feature_columns: Feature columns to monitor.
            target_column: Target column name (if available).
            drift_threshold: Fraction of features drifted to trigger alert.
            config_path: Path to monitoring configuration.
        """
        self.reference_data = reference_data
        self.target_column = target_column
        self.drift_threshold = drift_threshold

        if feature_columns is None:
            # Auto-detect numeric feature columns
            exclude_cols = {"transaction_id", "customer_id", target_column or ""}
            self.feature_columns = [
                col
                for col in reference_data.select_dtypes(include=["number"]).columns
                if col not in exclude_cols
            ]
        else:
            self.feature_columns = feature_columns

        # Load config
        if config_path:
            config = load_monitoring_config(config_path)
            self.drift_threshold = config.get("drift", {}).get("threshold", drift_threshold)

        self.column_mapping = ColumnMapping(
            target=target_column,
            numerical_features=self.feature_columns,
        )

        logger.info(
            "drift_detector_initialized",
            n_features=len(self.feature_columns),
            reference_size=len(reference_data),
            drift_threshold=self.drift_threshold,
        )

    def detect_data_drift(
        self,
        current_data: pd.DataFrame,
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run data drift detection between reference and current data.

        Uses KS test for numerical features and chi-squared for categorical.

        Args:
            current_data: Current production data to check for drift.
            output_dir: Directory to save drift report artifacts.

        Returns:
            Drift detection results including per-feature drift status.
        """
        logger.info("data_drift_detection_started", current_size=len(current_data))

        # Build Evidently report
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=self.reference_data[self.feature_columns],
            current_data=current_data[self.feature_columns],
            column_mapping=self.column_mapping,
        )

        # Extract results
        report_dict = report.as_dict()
        drift_results = self._parse_drift_results(report_dict)

        # Save report if output_dir specified
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # HTML report
            html_path = output_dir / "data_drift_report.html"
            report.save_html(str(html_path))

            # JSON metrics
            json_path = output_dir / "drift_metrics.json"
            with open(json_path, "w") as f:
                json.dump(drift_results, f, indent=2, default=str)

            logger.info("drift_report_saved", output_dir=str(output_dir))

        return drift_results

    def detect_target_drift(
        self,
        current_data: pd.DataFrame,
        output_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Detect drift in the target variable distribution.

        Args:
            current_data: Current data with target labels.
            output_dir: Directory to save report.

        Returns:
            Target drift results.
        """
        if self.target_column is None or self.target_column not in current_data.columns:
            return {"error": "Target column not available in current data"}

        report = Report(metrics=[TargetDriftPreset()])
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )

        report_dict = report.as_dict()

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            report.save_html(str(output_dir / "target_drift_report.html"))

        return {"report": report_dict, "target_column": self.target_column}

    def _parse_drift_results(self, report_dict: dict[str, Any]) -> dict[str, Any]:
        """Parse Evidently report dict into structured drift results.

        Args:
            report_dict: Raw Evidently report dictionary.

        Returns:
            Parsed drift results with summary.
        """
        metrics = report_dict.get("metrics", [])
        feature_drift: dict[str, bool] = {}
        n_drifted = 0

        for metric in metrics:
            result = metric.get("result", {})
            if "drift_by_columns" in result:
                for col_name, col_data in result["drift_by_columns"].items():
                    is_drifted = col_data.get("drift_detected", False)
                    feature_drift[col_name] = is_drifted
                    if is_drifted:
                        n_drifted += 1

        n_total = len(feature_drift) if feature_drift else len(self.feature_columns)
        drift_fraction = n_drifted / n_total if n_total > 0 else 0.0
        alert_triggered = drift_fraction >= self.drift_threshold

        results = {
            "drift_detected": alert_triggered,
            "drift_fraction": drift_fraction,
            "n_drifted_features": n_drifted,
            "n_total_features": n_total,
            "drift_threshold": self.drift_threshold,
            "feature_drift": feature_drift,
            "alert_triggered": alert_triggered,
        }

        logger.info(
            "drift_detection_complete",
            drift_fraction=round(drift_fraction, 3),
            n_drifted=n_drifted,
            alert_triggered=alert_triggered,
        )

        return results

    def check_drift_and_alert(
        self,
        current_data: pd.DataFrame,
        output_dir: Path | str | None = None,
    ) -> bool:
        """Run drift check and determine if retraining is needed.

        Args:
            current_data: Current production data.
            output_dir: Directory for report artifacts.

        Returns:
            True if drift exceeds threshold and retraining is recommended.
        """
        results = self.detect_data_drift(current_data, output_dir=output_dir)
        return results["alert_triggered"]


def run_drift_check(
    reference_path: Path | str,
    current_path: Path | str,
    output_dir: Path | str,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run a complete drift check from file paths.

    Convenience function for running drift detection from CLI or Airflow.

    Args:
        reference_path: Path to reference data parquet.
        current_path: Path to current data parquet.
        output_dir: Directory for output reports.
        config_path: Path to monitoring config.

    Returns:
        Drift detection results.
    """
    reference_data = pd.read_parquet(reference_path)
    current_data = pd.read_parquet(current_path)

    detector = DriftDetector(
        reference_data=reference_data,
        config_path=config_path,
    )

    return detector.detect_data_drift(current_data, output_dir=output_dir)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)

    # Demo with synthetic data
    from src.data.feature_engineering import build_features
    from src.data.make_dataset import generate_synthetic_data

    # Generate reference and current data
    ref_raw = generate_synthetic_data(n_samples=10_000, random_state=42)
    ref_features = build_features(ref_raw)

    cur_raw = generate_synthetic_data(n_samples=5_000, random_state=99)
    cur_features = build_features(cur_raw)

    detector = DriftDetector(reference_data=ref_features)
    results = detector.detect_data_drift(cur_features)
    print(f"Drift detected: {results['drift_detected']}")
    print(f"Drifted features: {results['n_drifted_features']}/{results['n_total_features']}")
