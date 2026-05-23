"""Model performance monitoring over time.

Tracks prediction accuracy, precision, recall, and other metrics
over time windows to detect performance degradation.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = structlog.get_logger(__name__)


class PerformanceMonitor:
    """Monitors model performance over time windows.

    Computes metrics on recent predictions where ground truth has been
    established (via delayed labels or feedback).

    Attributes:
        baseline_metrics: Expected performance from training evaluation.
        degradation_threshold: Relative drop to trigger alert.
    """

    def __init__(
        self,
        baseline_metrics: dict[str, float] | None = None,
        degradation_threshold: float = 0.05,
    ) -> None:
        """Initialize the performance monitor.

        Args:
            baseline_metrics: Reference metrics from model evaluation.
            degradation_threshold: Relative metric drop to flag degradation.
        """
        self.baseline_metrics = baseline_metrics or {}
        self.degradation_threshold = degradation_threshold
        self._performance_history: list[dict[str, Any]] = []

    def compute_metrics(
        self,
        y_true: pd.Series | np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        window_label: str = "current",
    ) -> dict[str, Any]:
        """Compute performance metrics for a batch of labeled predictions.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities.
            window_label: Label for this time window.

        Returns:
            Dictionary of computed metrics.
        """
        metrics: dict[str, Any] = {
            "window": window_label,
            "timestamp": datetime.utcnow().isoformat(),
            "n_samples": len(y_true),
            "n_positive": int(np.sum(y_true)),
            "positive_rate": float(np.mean(y_true)),
        }

        if len(np.unique(y_true)) > 1:
            metrics.update(
                {
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                    "auc_roc": float(roc_auc_score(y_true, y_proba)),
                    "auc_pr": float(average_precision_score(y_true, y_proba)),
                }
            )
        else:
            metrics.update(
                {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "auc_roc": 0.0,
                    "auc_pr": 0.0,
                    "warning": "Only one class present in labels",
                }
            )

        # Check for degradation
        degradation = self._check_degradation(metrics)
        metrics["degradation_detected"] = degradation["any_degraded"]
        metrics["degraded_metrics"] = degradation["degraded_metrics"]

        self._performance_history.append(metrics)
        logger.info("performance_metrics_computed", **metrics)

        return metrics

    def _check_degradation(self, metrics: dict[str, Any]) -> dict[str, Any]:
        """Check if current metrics show significant degradation.

        Args:
            metrics: Current window metrics.

        Returns:
            Degradation analysis results.
        """
        degraded_metrics: list[str] = []
        monitored = ["precision", "recall", "f1", "auc_roc", "auc_pr"]

        for metric_name in monitored:
            if metric_name not in metrics or metric_name not in self.baseline_metrics:
                continue

            current_value = metrics[metric_name]
            baseline_value = self.baseline_metrics[metric_name]

            if baseline_value > 0:
                relative_drop = (baseline_value - current_value) / baseline_value
                if relative_drop > self.degradation_threshold:
                    degraded_metrics.append(metric_name)

        return {
            "any_degraded": len(degraded_metrics) > 0,
            "degraded_metrics": degraded_metrics,
        }

    def get_performance_trend(
        self,
        metric_name: str = "auc_pr",
        last_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get the trend of a metric over time.

        Args:
            metric_name: Metric to retrieve.
            last_n: Number of most recent windows. None returns all.

        Returns:
            List of metric values with timestamps.
        """
        history = self._performance_history
        if last_n is not None:
            history = history[-last_n:]

        return [
            {
                "timestamp": h["timestamp"],
                "window": h["window"],
                metric_name: h.get(metric_name),
            }
            for h in history
        ]

    def generate_performance_report(
        self,
        output_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Generate a summary performance report.

        Args:
            output_path: Optional path to save the report.

        Returns:
            Performance report dictionary.
        """
        if not self._performance_history:
            return {"error": "No performance data available"}

        latest = self._performance_history[-1]
        report = {
            "latest_metrics": latest,
            "baseline_metrics": self.baseline_metrics,
            "n_windows_tracked": len(self._performance_history),
            "degradation_threshold": self.degradation_threshold,
            "overall_health": "healthy"
            if not latest.get("degradation_detected")
            else "degraded",
        }

        if output_path:
            import json

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(report, f, indent=2, default=str)

        return report
