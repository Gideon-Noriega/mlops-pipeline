"""Feature engineering pipeline for credit card fraud detection.

Creates derived features from raw transaction data including temporal patterns,
frequency-based features, and risk scores. Provides both pandas (batch) and
PySpark (distributed) implementations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


def compute_transaction_frequency(
    df: pd.DataFrame,
    windows_hours: list[int] | None = None,
) -> pd.DataFrame:
    """Compute transaction frequency features over rolling time windows.

    Args:
        df: DataFrame with 'customer_id' and 'timestamp' columns.
        windows_hours: List of window sizes in hours. Defaults to [1, 6, 24].

    Returns:
        DataFrame with frequency columns added.
    """
    if windows_hours is None:
        windows_hours = [1, 6, 24]

    df = df.sort_values(["customer_id", "timestamp"]).copy()

    for window_h in windows_hours:
        col_name = f"transaction_frequency_{window_h}h"
        window_td = pd.Timedelta(hours=window_h)

        # Count transactions per customer within the rolling window
        counts = []
        for _, group in df.groupby("customer_id"):
            timestamps = group["timestamp"].values
            group_counts = []
            for i, ts in enumerate(timestamps):
                window_start = ts - window_td
                count = int(np.sum((timestamps[:i] >= window_start) & (timestamps[:i] < ts)))
                group_counts.append(count)
            counts.extend(group_counts)

        df[col_name] = counts

    logger.info("transaction_frequency_computed", windows=windows_hours)
    return df


def compute_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute amount-based features including z-scores and ratios.

    Args:
        df: DataFrame with 'customer_id' and 'amount' columns.

    Returns:
        DataFrame with amount features added.
    """
    df = df.copy()

    # Global z-score
    global_mean = df["amount"].mean()
    global_std = df["amount"].std()
    df["transaction_amount_zscore"] = (df["amount"] - global_mean) / (global_std + 1e-8)

    # Per-customer average ratio
    customer_avg = df.groupby("customer_id")["amount"].transform("mean")
    df["amount_to_avg_ratio"] = df["amount"] / (customer_avg + 1e-8)

    # Log amount (handles skewness)
    df["log_amount"] = np.log1p(df["amount"])

    # Amount percentile within customer
    df["amount_percentile"] = df.groupby("customer_id")["amount"].rank(pct=True)

    logger.info("amount_features_computed")
    return df


def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features from transaction timestamps.

    Args:
        df: DataFrame with 'timestamp' column.

    Returns:
        DataFrame with temporal features added.
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])

    df["hour_of_day"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df["is_night"] = ((ts.dt.hour >= 22) | (ts.dt.hour <= 5)).astype(int)

    # Cyclical encoding for hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

    # Time since last transaction per customer
    df = df.sort_values(["customer_id", "timestamp"])
    df["time_since_last_transaction"] = (
        df.groupby("customer_id")["timestamp"].diff().dt.total_seconds().fillna(0)
    )

    logger.info("temporal_features_computed")
    return df


def compute_merchant_risk_score(
    df: pd.DataFrame,
    risk_scores: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Assign risk scores to merchant categories based on historical fraud rates.

    Args:
        df: DataFrame with 'merchant_category' column.
        risk_scores: Mapping of category to risk score. If None, computes from data.

    Returns:
        DataFrame with 'merchant_category_risk_score' added.
    """
    df = df.copy()

    if risk_scores is None:
        # Compute risk scores from historical fraud rates
        if "is_fraud" in df.columns:
            risk_scores = (
                df.groupby("merchant_category")["is_fraud"].mean().to_dict()
            )
        else:
            # Default risk scores
            risk_scores = {
                "grocery": 0.01,
                "gas_station": 0.02,
                "restaurant": 0.015,
                "online_shopping": 0.05,
                "entertainment": 0.03,
                "travel": 0.04,
                "healthcare": 0.01,
                "utilities": 0.01,
            }

    df["merchant_category_risk_score"] = df["merchant_category"].map(risk_scores).fillna(0.02)

    logger.info("merchant_risk_scores_computed", n_categories=len(risk_scores))
    return df


def compute_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distance-based features.

    Args:
        df: DataFrame with 'distance_from_home' column.

    Returns:
        DataFrame with distance features added.
    """
    df = df.copy()

    # Log distance
    df["log_distance"] = np.log1p(df["distance_from_home"])

    # Distance z-score per customer
    customer_mean_dist = df.groupby("customer_id")["distance_from_home"].transform("mean")
    customer_std_dist = df.groupby("customer_id")["distance_from_home"].transform("std")
    df["distance_zscore"] = (df["distance_from_home"] - customer_mean_dist) / (
        customer_std_dist + 1e-8
    )

    # Binary: is far from home (>2 std deviations)
    df["is_far_from_home"] = (df["distance_zscore"] > 2.0).astype(int)

    logger.info("distance_features_computed")
    return df


def build_features(
    df: pd.DataFrame,
    include_target: bool = True,
    frequency_windows: list[int] | None = None,
    merchant_risk_scores: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """Run the full feature engineering pipeline.

    Orchestrates all feature transformations in the correct order and returns
    the final feature matrix ready for model training.

    Args:
        df: Raw transaction DataFrame.
        include_target: Whether to include the target column.
        frequency_windows: Custom frequency window sizes.
        merchant_risk_scores: Custom merchant risk scores.

    Returns:
        Feature-engineered DataFrame.
    """
    logger.info("feature_engineering_started", input_shape=df.shape)

    # Ensure timestamp is datetime
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Apply feature transformations
    df = compute_temporal_features(df)
    df = compute_amount_features(df)
    df = compute_merchant_risk_score(df, risk_scores=merchant_risk_scores)
    df = compute_distance_features(df)
    df = compute_transaction_frequency(df, windows_hours=frequency_windows)

    # Select final feature columns
    feature_cols = [
        "transaction_amount_zscore",
        "amount_to_avg_ratio",
        "log_amount",
        "amount_percentile",
        "hour_of_day",
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_weekend",
        "is_night",
        "time_since_last_transaction",
        "merchant_category_risk_score",
        "log_distance",
        "distance_zscore",
        "is_far_from_home",
        "transaction_frequency_1h",
        "transaction_frequency_6h",
        "transaction_frequency_24h",
    ]

    output_cols = ["transaction_id", "customer_id"] + feature_cols
    if include_target and "is_fraud" in df.columns:
        output_cols.append("is_fraud")

    result = df[output_cols].copy()

    logger.info("feature_engineering_complete", output_shape=result.shape, n_features=len(feature_cols))
    return result


def build_features_spark(
    input_path: str,
    output_path: str,
    spark_config: dict | None = None,
) -> None:
    """PySpark implementation of feature engineering for large-scale data.

    Uses Spark window functions for efficient computation of rolling aggregates
    over large transaction datasets.

    Args:
        input_path: Path to input parquet data.
        output_path: Path to write feature parquet.
        spark_config: Optional Spark configuration overrides.
    """
    try:
        from pyspark.sql import SparkSession, Window
        from pyspark.sql import functions as F
    except ImportError:
        logger.error("pyspark_not_available")
        raise ImportError("PySpark is required. Install with: pip install mlops-pipeline[spark]")

    spark = SparkSession.builder.appName("FraudFeatureEngineering")

    if spark_config:
        for key, value in spark_config.items():
            spark = spark.config(key, value)

    spark_session = spark.getOrCreate()

    logger.info("spark_feature_engineering_started", input_path=input_path)

    df = spark_session.read.parquet(input_path)

    # Temporal features
    df = df.withColumn("hour_of_day", F.hour("timestamp"))
    df = df.withColumn("day_of_week", F.dayofweek("timestamp"))
    df = df.withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
    df = df.withColumn(
        "is_night",
        F.when((F.col("hour_of_day") >= 22) | (F.col("hour_of_day") <= 5), 1).otherwise(0),
    )
    df = df.withColumn("hour_sin", F.sin(2 * np.pi * F.col("hour_of_day") / 24))
    df = df.withColumn("hour_cos", F.cos(2 * np.pi * F.col("hour_of_day") / 24))

    # Amount features using window functions
    customer_window = Window.partitionBy("customer_id")
    df = df.withColumn("customer_avg_amount", F.avg("amount").over(customer_window))
    df = df.withColumn("customer_std_amount", F.stddev("amount").over(customer_window))
    df = df.withColumn(
        "transaction_amount_zscore",
        (F.col("amount") - F.col("customer_avg_amount"))
        / (F.col("customer_std_amount") + 1e-8),
    )
    df = df.withColumn(
        "amount_to_avg_ratio", F.col("amount") / (F.col("customer_avg_amount") + 1e-8)
    )
    df = df.withColumn("log_amount", F.log1p("amount"))

    # Distance features
    df = df.withColumn("log_distance", F.log1p("distance_from_home"))
    df = df.withColumn("customer_avg_distance", F.avg("distance_from_home").over(customer_window))
    df = df.withColumn(
        "customer_std_distance", F.stddev("distance_from_home").over(customer_window)
    )
    df = df.withColumn(
        "distance_zscore",
        (F.col("distance_from_home") - F.col("customer_avg_distance"))
        / (F.col("customer_std_distance") + 1e-8),
    )

    # Transaction frequency using range-based windows
    time_window_1h = (
        Window.partitionBy("customer_id")
        .orderBy(F.col("timestamp").cast("long"))
        .rangeBetween(-3600, 0)
    )
    time_window_6h = (
        Window.partitionBy("customer_id")
        .orderBy(F.col("timestamp").cast("long"))
        .rangeBetween(-21600, 0)
    )
    time_window_24h = (
        Window.partitionBy("customer_id")
        .orderBy(F.col("timestamp").cast("long"))
        .rangeBetween(-86400, 0)
    )

    df = df.withColumn("transaction_frequency_1h", F.count("*").over(time_window_1h) - 1)
    df = df.withColumn("transaction_frequency_6h", F.count("*").over(time_window_6h) - 1)
    df = df.withColumn("transaction_frequency_24h", F.count("*").over(time_window_24h) - 1)

    # Write output
    df.write.mode("overwrite").parquet(output_path)
    logger.info("spark_features_written", output_path=output_path)

    spark_session.stop()
