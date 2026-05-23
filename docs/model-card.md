# Model Card: Credit Card Fraud Detection

## Model Description

- **Model type**: XGBoost binary classifier
- **Task**: Predict whether a credit card transaction is fraudulent
- **Version**: 1.0
- **Training framework**: XGBoost 2.0+ with scikit-learn integration

## Intended Use

- **Primary use case**: Real-time fraud scoring of credit card transactions
- **Intended users**: Payment processing systems, fraud investigation teams
- **Out-of-scope uses**: This model should not be used as the sole decision-maker for blocking transactions. It is designed to flag suspicious activity for human review.

## Training Data

- **Source**: Synthetic data generated to mimic real-world transaction patterns
- **Size**: 100,000 transactions
- **Fraud ratio**: ~1.7% (class imbalanced)
- **Time span**: 30 days of simulated transaction history
- **Features**: 18 engineered features from raw transaction attributes

### Feature Categories
1. **Amount features**: z-score, ratio to customer average, log amount
2. **Temporal features**: hour, day of week, weekend/night flags, cyclical encodings
3. **Frequency features**: transaction count in 1h, 6h, 24h windows
4. **Merchant features**: category risk score
5. **Distance features**: log distance, z-score, far-from-home flag

## Performance Metrics

| Metric | Value | Notes |
|--------|-------|-------|
| AUC-ROC | >0.95 | Threshold for production promotion |
| AUC-PR | >0.80 | Primary metric (imbalance-aware) |
| Precision | Varies | Threshold-dependent |
| Recall | Varies | Threshold-dependent |
| F1 Score | Varies | At optimal threshold |

## Limitations

1. **Synthetic data**: Model is trained on synthetic data and may not capture all real-world fraud patterns
2. **Cold start**: New customers with limited transaction history will have less reliable frequency features
3. **Concept drift**: Fraud patterns evolve; model requires regular retraining
4. **Geographic bias**: Distance features assume a single home location per customer
5. **Temporal patterns**: Model captures daily/weekly patterns but may miss seasonal trends

## Ethical Considerations

- **False positives**: Legitimate transactions flagged as fraud cause customer inconvenience
- **False negatives**: Missed fraud results in financial loss for customers/institutions
- **Fairness**: Model does not use protected attributes (race, gender, age) directly, but merchant category and distance features may correlate with demographics
- **Transparency**: Feature importance is logged for every model version to enable explainability

## Monitoring and Maintenance

- **Drift detection**: Daily automated checks using Evidently AI
- **Retraining**: Triggered when >30% of features show statistical drift
- **Performance tracking**: AUC-PR monitored over rolling windows
- **Alerting**: Slack notifications on drift or degradation

## Model Governance

- All model versions tracked in MLflow Model Registry
- Promotion requires automated validation test passage
- Production models are archived (not deleted) when replaced
- Training data lineage tracked via feature store versioning
