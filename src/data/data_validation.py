"""Data validation using Pandera schemas.

Defines schema contracts for raw transaction data and engineered features,
ensuring data quality throughout the pipeline.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pandera as pa
import structlog
from pandera import Check, Column, DataFrameSchema, Index

logger = structlog.get_logger(__name__)


# Schema for raw transaction data
RAW_TRANSACTION_SCHEMA = DataFrameSchema(
    columns={
        "transaction_id": Column(
            str,
            Check.str_matches(r"^txn_\d{8}$"),
            nullable=False,
            unique=True,
            description="Unique transaction identifier",
        ),
        "customer_id": Column(
            int,
            Check.greater_than_or_equal_to(0),
            nullable=False,
            description="Customer identifier",
        ),
        "timestamp": Column(
            "datetime64[ns]",
            nullable=False,
            description="Transaction timestamp",
        ),
        "amount": Column(
            float,
            Check.greater_than(0),
            nullable=False,
            description="Transaction amount in USD",
        ),
        "merchant_category": Column(
            str,
            Check.isin(
                [
                    "grocery",
                    "gas_station",
                    "restaurant",
                    "online_shopping",
                    "entertainment",
                    "travel",
                    "healthcare",
                    "utilities",
                ]
            ),
            nullable=False,
            description="Merchant category type",
        ),
        "distance_from_home": Column(
            float,
            Check.greater_than_or_equal_to(0),
            nullable=False,
            description="Distance from customer home in km",
        ),
        "is_fraud": Column(
            int,
            Check.isin([0, 1]),
            nullable=False,
            description="Fraud label (1=fraud, 0=legitimate)",
        ),
        "merchant_lat": Column(
            float,
            Check.in_range(-90, 90),
            nullable=False,
            description="Merchant latitude",
        ),
        "merchant_lon": Column(
            float,
            Check.in_range(-180, 180),
            nullable=False,
            description="Merchant longitude",
        ),
        "home_lat": Column(
            float,
            Check.in_range(-90, 90),
            nullable=False,
            description="Customer home latitude",
        ),
        "home_lon": Column(
            float,
            Check.in_range(-180, 180),
            nullable=False,
            description="Customer home longitude",
        ),
    },
    coerce=True,
    strict=False,
)


# Schema for engineered features (model input)
FEATURE_SCHEMA = DataFrameSchema(
    columns={
        "transaction_id": Column(str, nullable=False, unique=True),
        "customer_id": Column(int, nullable=False),
        "transaction_amount_zscore": Column(float, nullable=False),
        "amount_to_avg_ratio": Column(
            float,
            Check.greater_than(0),
            nullable=False,
        ),
        "log_amount": Column(
            float,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "amount_percentile": Column(
            float,
            Check.in_range(0, 1),
            nullable=False,
        ),
        "hour_of_day": Column(
            int,
            Check.in_range(0, 23),
            nullable=False,
        ),
        "hour_sin": Column(
            float,
            Check.in_range(-1, 1),
            nullable=False,
        ),
        "hour_cos": Column(
            float,
            Check.in_range(-1, 1),
            nullable=False,
        ),
        "day_of_week": Column(
            int,
            Check.in_range(0, 6),
            nullable=False,
        ),
        "is_weekend": Column(int, Check.isin([0, 1]), nullable=False),
        "is_night": Column(int, Check.isin([0, 1]), nullable=False),
        "time_since_last_transaction": Column(
            float,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "merchant_category_risk_score": Column(
            float,
            Check.in_range(0, 1),
            nullable=False,
        ),
        "log_distance": Column(
            float,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "distance_zscore": Column(float, nullable=False),
        "is_far_from_home": Column(int, Check.isin([0, 1]), nullable=False),
        "transaction_frequency_1h": Column(
            int,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "transaction_frequency_6h": Column(
            int,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
        "transaction_frequency_24h": Column(
            int,
            Check.greater_than_or_equal_to(0),
            nullable=False,
        ),
    },
    coerce=True,
    strict=False,
)


class DataValidator:
    """Validates data against predefined schemas at various pipeline stages.

    Attributes:
        schemas: Mapping of stage names to their Pandera schemas.
    """

    def __init__(self) -> None:
        """Initialize with default schemas."""
        self.schemas: dict[str, DataFrameSchema] = {
            "raw": RAW_TRANSACTION_SCHEMA,
            "features": FEATURE_SCHEMA,
        }

    def validate(
        self,
        df: pd.DataFrame,
        stage: str,
        raise_on_error: bool = True,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Validate a DataFrame against the schema for the given stage.

        Args:
            df: DataFrame to validate.
            stage: Pipeline stage name ('raw' or 'features').
            raise_on_error: Whether to raise an exception on validation failure.

        Returns:
            Tuple of (is_valid, list of error details).

        Raises:
            pa.errors.SchemaErrors: If validation fails and raise_on_error is True.
            KeyError: If the stage name is not recognized.
        """
        if stage not in self.schemas:
            raise KeyError(f"Unknown validation stage: {stage}. Available: {list(self.schemas)}")

        schema = self.schemas[stage]
        errors: list[dict[str, Any]] = []

        try:
            schema.validate(df, lazy=True)
            logger.info("data_validation_passed", stage=stage, shape=df.shape)
            return True, errors
        except pa.errors.SchemaErrors as exc:
            for error in exc.schema_errors:
                errors.append(
                    {
                        "schema_context": str(error.schema),
                        "column": str(error.schema) if hasattr(error, "schema") else None,
                        "check": str(error.check),
                        "reason": str(error.reason_code),
                    }
                )

            logger.error(
                "data_validation_failed",
                stage=stage,
                n_errors=len(errors),
                errors=errors[:5],  # Log first 5 errors
            )

            if raise_on_error:
                raise

            return False, errors

    def check_data_freshness(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "timestamp",
        max_age_hours: float = 48.0,
    ) -> bool:
        """Check if the data is recent enough for training.

        Args:
            df: DataFrame with a timestamp column.
            timestamp_col: Name of the timestamp column.
            max_age_hours: Maximum acceptable age in hours.

        Returns:
            True if data is fresh enough.
        """
        if timestamp_col not in df.columns:
            logger.warning("freshness_check_skipped", reason="no timestamp column")
            return True

        latest = pd.to_datetime(df[timestamp_col]).max()
        age_hours = (pd.Timestamp.now() - latest).total_seconds() / 3600

        is_fresh = age_hours <= max_age_hours
        logger.info(
            "data_freshness_check",
            latest_timestamp=str(latest),
            age_hours=round(age_hours, 1),
            max_age_hours=max_age_hours,
            is_fresh=is_fresh,
        )

        return is_fresh

    def check_class_balance(
        self,
        df: pd.DataFrame,
        target_col: str = "is_fraud",
        min_positive_ratio: float = 0.001,
        max_positive_ratio: float = 0.1,
    ) -> bool:
        """Check if class balance is within expected range.

        Args:
            df: DataFrame with target column.
            target_col: Name of the target column.
            min_positive_ratio: Minimum acceptable positive class ratio.
            max_positive_ratio: Maximum acceptable positive class ratio.

        Returns:
            True if class balance is within range.
        """
        if target_col not in df.columns:
            logger.warning("class_balance_check_skipped", reason="no target column")
            return True

        positive_ratio = df[target_col].mean()
        is_balanced = min_positive_ratio <= positive_ratio <= max_positive_ratio

        logger.info(
            "class_balance_check",
            positive_ratio=round(float(positive_ratio), 4),
            min_ratio=min_positive_ratio,
            max_ratio=max_positive_ratio,
            is_balanced=is_balanced,
        )

        return is_balanced
