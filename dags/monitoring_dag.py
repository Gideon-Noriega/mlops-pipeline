"""Airflow DAG for daily model monitoring and drift detection.

Runs daily at 06:00 UTC to check for data drift and model performance
degradation, triggering alerts and retraining as needed.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def check_data_drift_task() -> dict:
    """Run data drift detection."""
    from src.data.feature_engineering import build_features
    from src.data.make_dataset import generate_synthetic_data
    from src.monitoring.drift_detection import DriftDetector

    # Load reference data (training data)
    reference_raw = generate_synthetic_data(n_samples=50_000, random_state=42)
    reference_features = build_features(reference_raw)

    # Load current production data (simulated)
    current_raw = generate_synthetic_data(n_samples=10_000, random_state=99)
    current_features = build_features(current_raw)

    detector = DriftDetector(reference_data=reference_features)
    results = detector.detect_data_drift(current_features)

    return results


def decide_retraining(ti: object) -> str:
    """Branch: decide whether to trigger retraining."""
    drift_results = ti.xcom_pull(task_ids="check_data_drift")  # type: ignore[attr-defined]

    if drift_results.get("alert_triggered", False):
        return "trigger_retraining"
    return "no_action_needed"


def trigger_retraining_task() -> dict:
    """Trigger model retraining pipeline."""
    from src.pipelines.training_pipeline import TrainingPipeline

    pipeline = TrainingPipeline()
    results = pipeline.run(data_source="synthetic", n_samples=100_000, register_model=True)
    return {"success": results["success"]}


def send_drift_alert_task(ti: object) -> None:
    """Send drift alert notification."""
    from src.monitoring.alerting import AlertManager, LogAlertChannel

    drift_results = ti.xcom_pull(task_ids="check_data_drift")  # type: ignore[attr-defined]
    alert_manager = AlertManager(channels=[LogAlertChannel()])
    alert_manager.alert_drift_detected(drift_results)


def no_action_task() -> str:
    """No retraining needed - log and exit."""
    return "no_drift_detected"


with DAG(
    dag_id="fraud_detection_monitoring",
    default_args=default_args,
    description="Daily drift monitoring and alert pipeline",
    schedule_interval="0 6 * * *",  # Daily 06:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "fraud-detection", "monitoring"],
) as dag:
    check_drift = PythonOperator(
        task_id="check_data_drift",
        python_callable=check_data_drift_task,
    )

    decide = BranchPythonOperator(
        task_id="decide_retraining",
        python_callable=decide_retraining,
    )

    trigger_retrain = PythonOperator(
        task_id="trigger_retraining",
        python_callable=trigger_retraining_task,
    )

    send_alert = PythonOperator(
        task_id="send_drift_alert",
        python_callable=send_drift_alert_task,
        trigger_rule="none_failed_min_one_success",
    )

    no_action = PythonOperator(
        task_id="no_action_needed",
        python_callable=no_action_task,
    )

    check_drift >> decide
    decide >> trigger_retrain >> send_alert
    decide >> no_action
