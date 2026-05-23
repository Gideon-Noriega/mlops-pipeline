# Operations Runbook

## Quick Start

```bash
# Start all services
make docker-up

# Run training pipeline locally
make train

# Start model server locally
make serve

# Run tests
make test
```

## Service Management

### Starting Services
```bash
docker compose up -d
```

### Checking Service Health
```bash
# MLflow
curl http://localhost:5000/health

# Model Server
curl http://localhost:8000/health

# Airflow
curl http://localhost:8080/health
```

### Viewing Logs
```bash
docker compose logs -f model-server
docker compose logs -f mlflow-server
docker compose logs -f airflow-scheduler
```

## Common Operations

### Manual Model Retraining
```bash
python -m src.pipelines.training_pipeline
```

### Run Drift Check
```bash
python -m src.monitoring.drift_detection
```

### Deploy New Model Version
1. Model passes automated tests in Staging
2. Promote to Production in MLflow UI or via API
3. Restart model server to pick up new version:
```bash
docker compose restart model-server
```

### Batch Scoring
```bash
python -m src.pipelines.inference_pipeline \
  --input-path data/batch/new_transactions.parquet \
  --output-path data/batch/scored.parquet
```

## Troubleshooting

### Model Server Returns 503
- **Cause**: Model not loaded (MLflow unreachable or model not registered)
- **Fix**: Check MLflow connectivity, verify model exists in registry at Production stage

### Drift Alert Triggered
- **Cause**: Production data distribution has shifted
- **Actions**:
  1. Review drift report in reports/monitoring/
  2. Check if data pipeline has issues (schema changes, missing values)
  3. If drift is genuine, trigger retraining
  4. Update reference data after retraining

### Airflow DAG Failure
- **Check**: Airflow UI at http://localhost:8080
- **Common issues**: MLflow connectivity, insufficient memory for training
- **Fix**: Check task logs, verify environment variables

### High Prediction Latency
- **Cause**: Model too complex or server under-resourced
- **Actions**:
  1. Check /metrics endpoint for latency stats
  2. Consider reducing model complexity (fewer trees)
  3. Scale horizontally (increase workers in Dockerfile CMD)

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| MLFLOW_TRACKING_URI | MLflow server URL | http://localhost:5000 |
| MODEL_NAME | Registered model name | fraud-detection |
| MODEL_STAGE | Model stage to serve | Production |
| MODEL_THRESHOLD | Classification threshold | 0.5 |
| ALERT_WEBHOOK_URL | Slack webhook for alerts | (none) |

## Backup and Recovery

### MLflow Data
- PostgreSQL: Regular pg_dump backups
- MinIO artifacts: Versioned in S3-compatible storage

### Model Recovery
```bash
# List all model versions
mlflow models list --name fraud-detection

# Load a specific version
mlflow models serve -m "models:/fraud-detection/3" -p 8000
```
