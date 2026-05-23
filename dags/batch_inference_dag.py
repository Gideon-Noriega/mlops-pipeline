"""Airflow DAG for hourly batch inference predictions.

Processes new transaction batches through the fraud detection model
on an hourly schedule.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
}


def fetch_new_transactions_task() -> str:
    """Fetch new transactions for scoring."""
    from pathlib import Path

    from src.data.make_dataset import generate_synthetic_data

    # In production, this would fetch from a data lake or queue
    # Here we simulate with synthetic data
    output_path = Path("/tmp/mlops-pipeline/data/batch/pending_transactions.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    transactions = generate_synthetic_data(n_samples=1_000, random_state=None)
    # Remove fraud label (unknown at inference time)
    transactions = transactions.drop(columns=["is_fraud"])
    transactions.to_parquet(output_path, index=False)

    return str(output_path)


def run_batch_scoring_task(ti: object) -> str:
    """Run model scoring on the batch."""
    from pathlib import Path

    import pandas as pd

    from src.data.feature_engineering import build_features
    from src.models.predict import FraudPredictor, MLflowModelStore

    input_path = ti.xcom_pull(task_ids="fetch_transactions")  # type: ignore[attr-defined]
    transactions = pd.read_parquet(input_path)

    # Build features
    features_df = build_features(transactions, include_target=False)
    feature_cols = [
        col for col in features_df.columns if col not in ["transaction_id", "customer_id"]
    ]

    # Load model and predict
    model_store = MLflowModelStore()
    predictor = FraudPredictor(
        model_store=model_store,
        model_name="fraud-detection",
        model_stage="Production",
    )

    predictions = predictor.predict_batch(features_df[feature_cols])

    # Combine and save
    output_path = Path("/tmp/mlops-pipeline/data/batch/scored_transactions.parquet")
    result = transactions.copy()
    result["fraud_probability"] = predictions["fraud_probability"].values
    result["is_fraud_predicted"] = predictions["is_fraud"].values
    result.to_parquet(output_path, index=False)

    return str(output_path)


def flag_suspicious_task(ti: object) -> dict:
    """Flag suspicious transactions for manual review."""
    import pandas as pd

    scored_path = ti.xcom_pull(task_ids="run_batch_scoring")  # type: ignore[attr-defined]
    scored_df = pd.read_parquet(scored_path)

    # Flag high-confidence fraud predictions
    flagged = scored_df[scored_df["fraud_probability"] >= 0.8]

    return {
        "total_scored": len(scored_df),
        "total_flagged": len(flagged),
        "flag_rate": round(len(flagged) / len(scored_df), 4) if len(scored_df) > 0 else 0,
    }


with DAG(
    dag_id="fraud_detection_batch_inference",
    default_args=default_args,
    description="Hourly batch inference for fraud detection",
    schedule_interval="0 * * * *",  # Every hour
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "fraud-detection", "inference"],
) as dag:
    fetch_transactions = PythonOperator(
        task_id="fetch_transactions",
        python_callable=fetch_new_transactions_task,
    )

    run_scoring = PythonOperator(
        task_id="run_batch_scoring",
        python_callable=run_batch_scoring_task,
    )

    flag_suspicious = PythonOperator(
        task_id="flag_suspicious",
        python_callable=flag_suspicious_task,
    )

    fetch_transactions >> run_scoring >> flag_suspicious
