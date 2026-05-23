# MLOps Pipeline: Credit Card Fraud Detection

End-to-end MLOps pipeline demonstrating production-grade machine learning lifecycle management for credit card fraud detection.

## Architecture

```
Training Data (S3/Local)
    -> Feature Engineering (pandas/PySpark)
    -> Model Training (scikit-learn + XGBoost)
    -> Experiment Tracking (MLflow)
    -> Model Registry (MLflow)
    -> Model Validation (automated tests)
    -> Model Serving (FastAPI + Docker)
    -> Model Monitoring (Evidently AI)
    -> CI/CD (GitHub Actions)
    -> Orchestration (Airflow DAGs)
```

## Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- Make

### Setup
```bash
# Clone and install
git clone <repo-url>
cd mlops-pipeline
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env

# Start infrastructure
make docker-up

# Run training pipeline
make train

# Start model server
make serve
```

### API Usage
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount_zscore": 2.5,
    "amount_to_avg_ratio": 3.0,
    "log_amount": 5.2,
    "amount_percentile": 0.95,
    "hour_of_day": 2,
    "hour_sin": 0.5,
    "hour_cos": 0.866,
    "day_of_week": 5,
    "is_weekend": 1,
    "is_night": 1,
    "time_since_last_transaction": 120.0,
    "merchant_category_risk_score": 0.05,
    "log_distance": 4.0,
    "distance_zscore": 3.5,
    "is_far_from_home": 1,
    "transaction_frequency_1h": 5,
    "transaction_frequency_6h": 8,
    "transaction_frequency_24h": 12
  }'

# Model info
curl http://localhost:8000/model/info
```

## Project Structure

```
mlops-pipeline/
|-- src/
|   |-- data/          # Data ingestion, features, validation
|   |-- models/        # Training, evaluation, prediction
|   |-- features/      # Feature store interface
|   |-- serving/       # FastAPI model server
|   |-- monitoring/    # Drift detection, alerting
|   |-- pipelines/     # Orchestration pipelines
|-- dags/              # Airflow DAGs
|-- tests/             # Test suite
|-- configs/           # YAML configurations
|-- docs/              # Documentation
|-- .github/workflows/ # CI/CD pipelines
```

## Key Features

- **Experiment Tracking**: Full MLflow integration with parameter, metric, and artifact logging
- **Model Registry**: Automated promotion through None -> Staging -> Production stages
- **Feature Engineering**: 18 features including temporal, frequency, and risk-based transformations
- **Hyperparameter Optimization**: Optuna with AUC-PR objective (50 trials, cross-validated)
- **Model Serving**: FastAPI with single/batch prediction, health checks, latency tracking
- **Drift Detection**: Evidently AI with KS test, PSI, chi-squared on all features
- **Automated Retraining**: Triggered by drift exceeding 30% feature threshold
- **CI/CD**: GitHub Actions for linting, testing, training, and deployment
- **Orchestration**: Airflow DAGs for weekly training, daily monitoring, hourly inference

## Development

```bash
# Install dev dependencies
make install-dev

# Run linter
make lint

# Run type checker
make typecheck

# Run tests
make test

# Format code
make format
```

## Infrastructure Services

| Service | Port | Description |
|---------|------|-------------|
| MLflow | 5000 | Experiment tracking + model registry |
| PostgreSQL | 5432 | Metadata store |
| MinIO | 9000 | S3-compatible artifact storage |
| Model Server | 8000 | FastAPI prediction API |
| Airflow | 8080 | Workflow orchestration |
| Redis | 6379 | Celery message broker |

## Documentation

- [Architecture](docs/architecture.md) - System design and component details
- [Model Card](docs/model-card.md) - Model documentation, limitations, ethics
- [Runbook](docs/runbook.md) - Operations guide and troubleshooting

## License

MIT
