"""Feature transformation orchestration module.

Coordinates feature building from raw data, applying all transformations
in the correct order and outputting the final feature matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import structlog
import yaml

from src.data.data_validation import DataValidator
from src.data.feature_engineering import build_features

logger = structlog.get_logger(__name__)


def load_feature_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load feature configuration from YAML.

    Args:
        config_path: Path to feature_config.yaml.

    Returns:
        Feature configuration dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).parents[2] / "configs" / "feature_config.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


def build_training_features(
    raw_data_path: Path | str | None = None,
    raw_df: pd.DataFrame | None = None,
    output_path: Path | str | None = None,
    validate: bool = True,
    config_path: Path | None = None,
) -> pd.DataFrame:
    """Build features for model training from raw data.

    Orchestrates the full feature engineering pipeline including validation,
    transformation, and optional output persistence.

    Args:
        raw_data_path: Path to raw data parquet.
        raw_df: Pre-loaded raw DataFrame.
        output_path: Path to save the feature parquet.
        validate: Whether to validate input/output data.
        config_path: Path to feature configuration.

    Returns:
        Feature-engineered DataFrame ready for training.

    Raises:
        ValueError: If neither raw_data_path nor raw_df is provided.
    """
    config = load_feature_config(config_path)
    validator = DataValidator()

    # Load raw data
    if raw_df is not None:
        df = raw_df
    elif raw_data_path is not None:
        df = pd.read_parquet(raw_data_path)
    else:
        raise ValueError("Either raw_data_path or raw_df must be provided")

    logger.info("build_features_started", input_shape=df.shape)

    # Validate input
    if validate:
        is_valid, errors = validator.validate(df, stage="raw", raise_on_error=False)
        if not is_valid:
            logger.warning("input_validation_warnings", n_errors=len(errors))

    # Build features
    frequency_windows = config.get("frequency_windows", [1, 6, 24])
    features_df = build_features(
        df,
        include_target=True,
        frequency_windows=frequency_windows,
    )

    # Validate output
    if validate:
        is_valid, errors = validator.validate(features_df, stage="features", raise_on_error=False)
        if not is_valid:
            logger.warning("output_validation_warnings", n_errors=len(errors))

    # Save if output path specified
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(output_path, index=False)
        logger.info("features_saved", path=str(output_path))

    logger.info("build_features_complete", output_shape=features_df.shape)
    return features_df


def build_inference_features(
    transaction_data: pd.DataFrame,
    config_path: Path | None = None,
) -> pd.DataFrame:
    """Build features for inference (without target column).

    Args:
        transaction_data: Raw transaction data for scoring.
        config_path: Path to feature configuration.

    Returns:
        Feature DataFrame for model inference.
    """
    config = load_feature_config(config_path)
    frequency_windows = config.get("frequency_windows", [1, 6, 24])

    features_df = build_features(
        transaction_data,
        include_target=False,
        frequency_windows=frequency_windows,
    )

    logger.info("inference_features_built", shape=features_df.shape)
    return features_df
