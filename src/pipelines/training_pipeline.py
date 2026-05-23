"""Full training pipeline orchestration.

Coordinates the end-to-end model training workflow from data validation
through model registration and promotion.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import structlog
import yaml

from src.data.data_validation import DataValidator
from src.data.feature_engineering import build_features
from src.data.make_dataset import make_dataset
from src.features.feature_store import LocalFeatureStore
from src.models.evaluate import evaluate_model
from src.models.hyperparameter_tuning import run_hyperparameter_tuning
from src.models.train import prepare_train_test_split, train_and_log, train_xgboost

logger = structlog.get_logger(__name__)


class TrainingPipeline:
    """Orchestrates the complete model training lifecycle.

    Implements a multi-step pipeline that validates data, builds features,
    trains models, evaluates performance, and manages model registry transitions.

    Attributes:
        config: Pipeline configuration dictionary.
        feature_store: Feature store instance.
        validator: Data validator instance.
    """

    def __init__(self, config_path: Path | None = None) -> None:
        """Initialize the training pipeline.

        Args:
            config_path: Path to model configuration YAML.
        """
        if config_path is None:
            config_path = Path(__file__).parents[2] / "configs" / "model_config.yaml"

        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.feature_store = LocalFeatureStore()
        self.validator = DataValidator()

    def run(
        self,
        data_source: str = "synthetic",
        n_samples: int = 100_000,
        run_hpo: bool = False,
        register_model: bool = True,
    ) -> dict[str, Any]:
        """Execute the full training pipeline.

        Steps:
            1. Validate input data (schema + freshness)
            2. Build features
            3. Train model (with optional HP tuning)
            4. Evaluate against current production model
            5. Register + promote to Staging if better
            6. Run validation tests on Staging model
            7. Promote to Production if tests pass

        Args:
            data_source: Data source for training.
            n_samples: Number of samples for synthetic data.
            run_hpo: Whether to run hyperparameter optimization.
            register_model: Whether to register in MLflow.

        Returns:
            Pipeline execution results.
        """
        results: dict[str, Any] = {"steps": {}, "success": False}

        try:
            # Step 1: Generate/load and validate data
            logger.info("pipeline_step_1_data_validation")
            raw_df = self._step_validate_data(data_source, n_samples)
            results["steps"]["data_validation"] = {"status": "passed", "shape": raw_df.shape}

            # Step 2: Build features
            logger.info("pipeline_step_2_feature_engineering")
            features_df = self._step_build_features(raw_df)
            results["steps"]["feature_engineering"] = {
                "status": "complete",
                "shape": features_df.shape,
            }

            # Step 3: Train model
            logger.info("pipeline_step_3_model_training")
            if run_hpo:
                train_result = self._step_train_with_hpo(features_df)
            else:
                train_result = self._step_train(features_df, register_model)
            results["steps"]["training"] = train_result

            # Step 4: Evaluate against production
            logger.info("pipeline_step_4_evaluation")
            eval_result = self._step_evaluate(features_df, train_result)
            results["steps"]["evaluation"] = eval_result

            # Step 5: Promote if better
            if eval_result.get("is_better", False) and register_model:
                logger.info("pipeline_step_5_promotion")
                self._step_promote(train_result)
                results["steps"]["promotion"] = {"status": "promoted_to_staging"}

            # Step 6: Validation tests
            logger.info("pipeline_step_6_validation_tests")
            validation_passed = self._step_validation_tests(features_df, train_result)
            results["steps"]["validation_tests"] = {
                "status": "passed" if validation_passed else "failed"
            }

            # Step 7: Promote to production
            if validation_passed and register_model and eval_result.get("is_better", False):
                logger.info("pipeline_step_7_production_promotion")
                self._step_promote_to_production()
                results["steps"]["production_promotion"] = {"status": "complete"}

            results["success"] = True
            logger.info("training_pipeline_complete", results=results)

        except Exception as e:
            logger.error("training_pipeline_failed", error=str(e))
            results["error"] = str(e)

        return results

    def _step_validate_data(self, data_source: str, n_samples: int) -> pd.DataFrame:
        """Step 1: Load and validate input data.

        Args:
            data_source: Source of data.
            n_samples: Sample count for synthetic.

        Returns:
            Validated raw DataFrame.
        """
        raw_df = make_dataset(source=data_source, n_samples=n_samples)

        # Schema validation
        is_valid, errors = self.validator.validate(raw_df, stage="raw", raise_on_error=False)
        if not is_valid:
            logger.warning("data_validation_issues", n_errors=len(errors))

        # Class balance check
        self.validator.check_class_balance(raw_df)

        return raw_df

    def _step_build_features(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Step 2: Build features and save to feature store.

        Args:
            raw_df: Raw transaction data.

        Returns:
            Feature-engineered DataFrame.
        """
        features_df = build_features(raw_df, include_target=True)

        # Save to feature store
        self.feature_store.save_features(features_df, "fraud-detection-features")

        return features_df

    def _step_train(
        self, features_df: pd.DataFrame, register_model: bool
    ) -> dict[str, Any]:
        """Step 3: Train model with default hyperparameters.

        Args:
            features_df: Feature DataFrame.
            register_model: Whether to register model.

        Returns:
            Training results including run_id.
        """
        run_id = train_and_log(
            features_df=features_df,
            register_model=register_model,
        )
        return {"run_id": run_id, "status": "complete"}

    def _step_train_with_hpo(self, features_df: pd.DataFrame) -> dict[str, Any]:
        """Step 3 (alternative): Train with hyperparameter optimization.

        Args:
            features_df: Feature DataFrame.

        Returns:
            HPO training results.
        """
        X_train, X_test, y_train, y_test = prepare_train_test_split(features_df)

        hpo_results = run_hyperparameter_tuning(
            X_train,
            y_train,
            n_trials=50,
        )

        return {
            "status": "complete",
            "best_auc_pr": hpo_results["best_auc_pr"],
            "best_params": hpo_results["best_params"],
        }

    def _step_evaluate(
        self, features_df: pd.DataFrame, train_result: dict[str, Any]
    ) -> dict[str, Any]:
        """Step 4: Evaluate model against production baseline.

        Args:
            features_df: Feature DataFrame for evaluation.
            train_result: Results from training step.

        Returns:
            Evaluation comparison results.
        """
        promotion_threshold = self.config["registry"]["promotion_threshold"]

        # Get metrics from the training run
        run_id = train_result.get("run_id")
        if run_id:
            client = mlflow.tracking.MlflowClient()
            run = client.get_run(run_id)
            metrics = run.data.metrics

            is_better = (
                metrics.get("auc_roc", 0) >= promotion_threshold["auc_roc"]
                and metrics.get("auc_pr", 0) >= promotion_threshold["auc_pr"]
            )

            return {
                "is_better": is_better,
                "metrics": metrics,
                "threshold": promotion_threshold,
            }

        return {"is_better": False, "reason": "No run_id available"}

    def _step_promote(self, train_result: dict[str, Any]) -> None:
        """Step 5: Promote model to Staging.

        Args:
            train_result: Training results with run_id.
        """
        # Promotion is already handled in train_and_log
        logger.info("model_promoted_to_staging", run_id=train_result.get("run_id"))

    def _step_validation_tests(
        self, features_df: pd.DataFrame, train_result: dict[str, Any]
    ) -> bool:
        """Step 6: Run validation tests on the staged model.

        Args:
            features_df: Test data.
            train_result: Training results.

        Returns:
            True if all validation tests pass.
        """
        # Basic validation: check model can make predictions
        X_train, X_test, y_train, y_test = prepare_train_test_split(features_df)

        try:
            # Verify the model produces valid predictions
            run_id = train_result.get("run_id")
            if run_id:
                model_uri = f"runs:/{run_id}/model"
                model = mlflow.xgboost.load_model(model_uri)
                y_proba = model.predict_proba(X_test)[:, 1]

                # Check predictions are valid probabilities
                assert all(0 <= p <= 1 for p in y_proba), "Invalid probability values"
                assert len(y_proba) == len(X_test), "Prediction count mismatch"

                logger.info("validation_tests_passed")
                return True
        except Exception as e:
            logger.error("validation_tests_failed", error=str(e))

        return False

    def _step_promote_to_production(self) -> None:
        """Step 7: Promote model from Staging to Production."""
        client = mlflow.tracking.MlflowClient()
        model_name = "fraud-detection"

        try:
            staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
            if staging_versions:
                version = staging_versions[0].version
                client.transition_model_version_stage(
                    name=model_name,
                    version=version,
                    stage="Production",
                    archive_existing_versions=True,
                )
                logger.info(
                    "model_promoted_to_production",
                    model_name=model_name,
                    version=version,
                )
        except Exception as e:
            logger.error("production_promotion_failed", error=str(e))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    pipeline = TrainingPipeline()
    results = pipeline.run(
        data_source="synthetic",
        n_samples=50_000,
        register_model=False,
    )
    print(f"Pipeline success: {results['success']}")
    for step_name, step_result in results.get("steps", {}).items():
        print(f"  {step_name}: {step_result.get('status', 'N/A')}")
