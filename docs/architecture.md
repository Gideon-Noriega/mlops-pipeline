# Architecture

## System Overview

This MLOps pipeline implements end-to-end machine learning lifecycle management for a credit card fraud detection system.

```
                    +-------------------+
                    |  Training Data    |
                    |  (S3 / Local)     |
                    +--------+----------+
                             |
                    +--------v----------+
                    | Feature Engineering|
                    | (pandas / PySpark) |
                    +--------+----------+
                             |
              +--------------+--------------+
              |                             |
    +---------v---------+     +------------v-----------+
    |  Model Training   |     | Hyperparameter Tuning  |
    |  (XGBoost + CV)   |     |  (Optuna, 50 trials)  |
    +---------+---------+     +------------+-----------+
              |                             |
              +--------------+--------------+
                             |
                    +--------v----------+
                    | Experiment Tracking|
                    |     (MLflow)       |
                    +--------+----------+
                             |
                    +--------v----------+
                    |  Model Registry   |
                    |  (MLflow + MinIO) |
                    +--------+----------+
                             |
              +--------------+--------------+
              |                             |
    +---------v---------+     +------------v-----------+
    | Model Validation  |     |   Model Serving        |
    | (Automated Tests) |     |   (FastAPI + Docker)   |
    +---------+---------+     +------------+-----------+
              |                             |
              +--------------+--------------+
                             |
                    +--------v----------+
                    | Model Monitoring   |
                    | (Evidently AI)     |
                    +--------+----------+
                             |
                    +--------v----------+
                    | Alerting + Retrain |
                    |  (Slack + Airflow) |
                    +-------------------+
```

## Components

### Data Layer
- **make_dataset.py**: Generates synthetic fraud data or downloads from Kaggle
- **feature_engineering.py**: Transforms raw transactions into ML features
- **data_validation.py**: Pandera schema validation at pipeline boundaries

### Training Layer
- **train.py**: XGBoost training with MLflow experiment tracking
- **hyperparameter_tuning.py**: Optuna Bayesian optimization (AUC-PR objective)
- **evaluate.py**: Comprehensive metrics + visualizations

### Serving Layer
- **FastAPI** application with /predict (single) and /predict/batch endpoints
- Dockerized for consistent deployment
- Loads model from MLflow registry (Production stage)

### Monitoring Layer
- **Evidently AI** for statistical drift detection
- **Performance tracking** over time windows
- **Alerting** via Slack webhooks with rate limiting

### Orchestration
- **Airflow DAGs** for scheduled training, monitoring, and inference
- **GitHub Actions** for CI/CD (lint, test, deploy)
- **Retraining triggers** based on drift detection

## Infrastructure

| Service | Port | Purpose |
|---------|------|---------|
| MLflow | 5000 | Experiment tracking + model registry |
| PostgreSQL | 5432 | MLflow backend + Airflow metadata |
| MinIO | 9000/9001 | S3-compatible artifact storage |
| Model Server | 8000 | FastAPI fraud prediction API |
| Airflow | 8080 | Workflow orchestration |
| Redis | 6379 | Airflow Celery broker |
