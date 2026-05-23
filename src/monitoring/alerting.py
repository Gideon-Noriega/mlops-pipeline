"""Alerting module for drift and performance degradation notifications.

Supports Slack webhook and email alerting when model monitoring
detects issues that require attention.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class AlertChannel(ABC):
    """Abstract interface for alert delivery channels."""

    @abstractmethod
    def send_alert(self, title: str, message: str, severity: str, details: dict[str, Any]) -> bool:
        """Send an alert through this channel.

        Args:
            title: Alert title.
            message: Alert message body.
            severity: Alert severity (info, warning, critical).
            details: Additional structured details.

        Returns:
            True if alert was sent successfully.
        """
        ...


class SlackAlertChannel(AlertChannel):
    """Slack webhook-based alert channel.

    Attributes:
        webhook_url: Slack incoming webhook URL.
    """

    def __init__(self, webhook_url: str | None = None) -> None:
        """Initialize with Slack webhook URL.

        Args:
            webhook_url: Webhook URL. Defaults to ALERT_WEBHOOK_URL env var.
        """
        self.webhook_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL", "")

    def send_alert(self, title: str, message: str, severity: str, details: dict[str, Any]) -> bool:
        """Send alert to Slack via webhook.

        Args:
            title: Alert title.
            message: Alert message.
            severity: Severity level.
            details: Additional details.

        Returns:
            True if sent successfully.
        """
        if not self.webhook_url:
            logger.warning("slack_webhook_not_configured")
            return False

        severity_emoji = {"info": "information_source", "warning": "warning", "critical": "rotating_light"}
        emoji = severity_emoji.get(severity, "bell")

        payload = {
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": f":{emoji}: {title}"},
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": message},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Severity:*\n{severity.upper()}"},
                        {"type": "mrkdwn", "text": f"*Time:*\n{datetime.utcnow().isoformat()}"},
                    ],
                },
            ]
        }

        if details:
            detail_text = "\n".join(f"- {k}: {v}" for k, v in details.items())
            payload["blocks"].append(
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": f"*Details:*\n{detail_text}"},
                }
            )

        try:
            import httpx

            response = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            success = response.status_code == 200
            if success:
                logger.info("slack_alert_sent", title=title, severity=severity)
            else:
                logger.error("slack_alert_failed", status_code=response.status_code)
            return success
        except Exception as e:
            logger.error("slack_alert_error", error=str(e))
            return False


class LogAlertChannel(AlertChannel):
    """Log-based alert channel for development and fallback.

    Writes alerts to structured logs instead of external services.
    """

    def send_alert(self, title: str, message: str, severity: str, details: dict[str, Any]) -> bool:
        """Log the alert using structured logging.

        Args:
            title: Alert title.
            message: Alert message.
            severity: Severity level.
            details: Additional details.

        Returns:
            Always True.
        """
        logger.warning(
            "alert_triggered",
            alert_title=title,
            alert_message=message,
            severity=severity,
            details=details,
        )
        return True


class AlertManager:
    """Manages alert routing and deduplication.

    Routes alerts to configured channels with rate limiting to prevent
    alert fatigue.

    Attributes:
        channels: List of alert delivery channels.
        alert_history: Recent alert log for deduplication.
    """

    def __init__(
        self,
        channels: list[AlertChannel] | None = None,
        cooldown_minutes: int = 60,
    ) -> None:
        """Initialize the alert manager.

        Args:
            channels: Alert channels to use. Defaults to LogAlertChannel.
            cooldown_minutes: Minimum minutes between duplicate alerts.
        """
        self.channels = channels or [LogAlertChannel()]
        self.cooldown_minutes = cooldown_minutes
        self._alert_history: dict[str, datetime] = {}

    def alert_drift_detected(
        self,
        drift_results: dict[str, Any],
    ) -> bool:
        """Send alert for detected data drift.

        Args:
            drift_results: Results from DriftDetector.

        Returns:
            True if alert was sent.
        """
        alert_key = "drift_detected"
        if self._is_in_cooldown(alert_key):
            logger.info("alert_suppressed_cooldown", alert_key=alert_key)
            return False

        title = "Data Drift Detected - Fraud Detection Model"
        n_drifted = drift_results.get("n_drifted_features", 0)
        n_total = drift_results.get("n_total_features", 0)
        fraction = drift_results.get("drift_fraction", 0)

        message = (
            f"Data drift detected in {n_drifted}/{n_total} features "
            f"({fraction:.1%} drift rate).\n"
            f"Threshold: {drift_results.get('drift_threshold', 0.3):.0%}\n"
            f"Action recommended: Review data pipeline and consider retraining."
        )

        severity = "critical" if fraction > 0.5 else "warning"
        details = {
            "drift_fraction": f"{fraction:.3f}",
            "drifted_features": n_drifted,
            "total_features": n_total,
        }

        return self._send_to_all_channels(alert_key, title, message, severity, details)

    def alert_performance_degradation(
        self,
        metrics: dict[str, Any],
    ) -> bool:
        """Send alert for model performance degradation.

        Args:
            metrics: Performance metrics from PerformanceMonitor.

        Returns:
            True if alert was sent.
        """
        alert_key = "performance_degradation"
        if self._is_in_cooldown(alert_key):
            return False

        degraded = metrics.get("degraded_metrics", [])
        title = "Model Performance Degradation - Fraud Detection"
        message = (
            f"Performance degradation detected in metrics: {', '.join(degraded)}.\n"
            f"Current AUC-PR: {metrics.get('auc_pr', 'N/A')}\n"
            f"Action recommended: Investigate data quality and trigger retraining."
        )

        severity = "critical" if "auc_roc" in degraded else "warning"
        details = {
            "degraded_metrics": ", ".join(degraded),
            "auc_pr": str(metrics.get("auc_pr", "N/A")),
            "recall": str(metrics.get("recall", "N/A")),
        }

        return self._send_to_all_channels(alert_key, title, message, severity, details)

    def _is_in_cooldown(self, alert_key: str) -> bool:
        """Check if an alert is within its cooldown period.

        Args:
            alert_key: Unique alert identifier.

        Returns:
            True if alert should be suppressed.
        """
        if alert_key not in self._alert_history:
            return False

        last_sent = self._alert_history[alert_key]
        from datetime import timedelta

        return (datetime.utcnow() - last_sent) < timedelta(minutes=self.cooldown_minutes)

    def _send_to_all_channels(
        self,
        alert_key: str,
        title: str,
        message: str,
        severity: str,
        details: dict[str, Any],
    ) -> bool:
        """Send alert to all configured channels.

        Args:
            alert_key: Alert identifier for deduplication.
            title: Alert title.
            message: Alert body.
            severity: Severity level.
            details: Additional details.

        Returns:
            True if at least one channel succeeded.
        """
        any_success = False
        for channel in self.channels:
            try:
                success = channel.send_alert(title, message, severity, details)
                any_success = any_success or success
            except Exception as e:
                logger.error("alert_channel_failed", channel=type(channel).__name__, error=str(e))

        if any_success:
            self._alert_history[alert_key] = datetime.utcnow()

        return any_success
