"""Airflow DAG for scheduled model retraining.

Runs weekly (Sunday 03:00 UTC) to retrain the fraud detection model
with the latest available data.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}


def validate_data_task() -> dict:
    """Validate input data freshness and schema."""
    from src.data.data_validation import DataValidator
    from src.data.make_dataset import make_dataset

    raw_df = make_dataset(source="synthetic", n_samples=100_000)
    validator = DataValidator()
    is_valid, errors = validator.validate(raw_df, stage="raw", raise_on_error=False)

    return {"is_valid": is_valid, "n_errors": len(errors), "shape": list(raw_df.shape)}


def build_features_task() -> str:
    """Build features and save to feature store."""
    from pathlib import Path

    from src.data.make_dataset import make_dataset
    from src.features.build_features import build_training_features

    raw_df = make_dataset(source="synthetic", n_samples=100_000)
    output_path = Path("/tmp/mlops-pipeline/features/latest.parquet")
    build_training_features(raw_df=raw_df, output_path=output_path)

    return str(output_path)


def train_model_task() -> str:
    """Train model with MLflow logging."""
    from pathlib import Path

    import pandas as pd

    from src.models.train import train_and_log

    features_path = Path("/tmp/mlops-pipeline/features/latest.parquet")
    features_df = pd.read_parquet(features_path)

    run_id = train_and_log(features_df=features_df, register_model=True)
    return run_id


def evaluate_model_task(ti: object) -> dict:
    """Evaluate trained model against promotion thresholds."""
    import mlflow

    run_id = ti.xcom_pull(task_ids="train_model")  # type: ignore[attr-defined]
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    metrics = run.data.metrics
    return {
        "run_id": run_id,
        "auc_roc": metrics.get("auc_roc", 0),
        "auc_pr": metrics.get("auc_pr", 0),
        "meets_threshold": metrics.get("auc_roc", 0) >= 0.95,
    }


with DAG(
    dag_id="fraud_detection_training",
    default_args=default_args,
    description="Weekly fraud detection model retraining pipeline",
    schedule_interval="0 3 * * 0",  # Sunday 03:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "fraud-detection", "training"],
) as dag:
    validate_data = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data_task,
    )

    build_features = PythonOperator(
        task_id="build_features",
        python_callable=build_features_task,
    )

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=train_model_task,
    )

    evaluate_model = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model_task,
    )

    validate_data >> build_features >> train_model >> evaluate_model
