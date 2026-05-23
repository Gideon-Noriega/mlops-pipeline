"""Download and prepare raw credit card fraud detection data.

This module handles fetching the raw dataset (Kaggle Credit Card Fraud dataset
or synthetic equivalents), performing initial cleaning, and saving to the
configured data directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import structlog
import yaml

logger = structlog.get_logger(__name__)


def load_config(config_path: Path | None = None) -> dict:
    """Load feature configuration from YAML.

    Args:
        config_path: Path to the configuration file. Defaults to
            configs/feature_config.yaml.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).parents[2] / "configs" / "feature_config.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


def generate_synthetic_data(
    n_samples: int = 100_000,
    fraud_ratio: float = 0.017,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic credit card transaction data for development/testing.

    Creates a realistic synthetic dataset with features mimicking real
    credit card transaction patterns, including temporal patterns, merchant
    categories, and geographical features.

    Args:
        n_samples: Total number of transactions to generate.
        fraud_ratio: Proportion of fraudulent transactions.
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with synthetic transaction data.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    logger.info(
        "generating_synthetic_data",
        n_samples=n_samples,
        n_fraud=n_fraud,
        fraud_ratio=fraud_ratio,
    )

    # Generate customer IDs (some customers have more transactions)
    n_customers = n_samples // 20
    customer_ids = rng.choice(n_customers, size=n_samples, replace=True)

    # Generate timestamps over 30 days
    base_timestamp = pd.Timestamp("2024-01-01")
    time_offsets = pd.to_timedelta(rng.uniform(0, 30 * 24 * 3600, size=n_samples), unit="s")
    timestamps = base_timestamp + time_offsets

    # Generate transaction amounts (log-normal distribution)
    legit_amounts = rng.lognormal(mean=3.5, sigma=1.2, size=n_legit)
    fraud_amounts = rng.lognormal(mean=5.0, sigma=1.5, size=n_fraud)
    amounts = np.concatenate([legit_amounts, fraud_amounts])

    # Merchant categories
    categories = [
        "grocery",
        "gas_station",
        "restaurant",
        "online_shopping",
        "entertainment",
        "travel",
        "healthcare",
        "utilities",
    ]
    category_probs_legit = [0.25, 0.15, 0.20, 0.15, 0.10, 0.05, 0.05, 0.05]
    category_probs_fraud = [0.05, 0.05, 0.05, 0.40, 0.10, 0.20, 0.05, 0.10]

    legit_categories = rng.choice(categories, size=n_legit, p=category_probs_legit)
    fraud_categories = rng.choice(categories, size=n_fraud, p=category_probs_fraud)
    merchant_categories = np.concatenate([legit_categories, fraud_categories])

    # Distance from home (km)
    legit_distance = rng.exponential(scale=5.0, size=n_legit)
    fraud_distance = rng.exponential(scale=50.0, size=n_fraud)
    distances = np.concatenate([legit_distance, fraud_distance])

    # Labels
    labels = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

    # Shuffle
    shuffle_idx = rng.permutation(n_samples)

    df = pd.DataFrame(
        {
            "transaction_id": [f"txn_{i:08d}" for i in range(n_samples)],
            "customer_id": customer_ids[shuffle_idx],
            "timestamp": timestamps[shuffle_idx],
            "amount": amounts[shuffle_idx],
            "merchant_category": merchant_categories[shuffle_idx],
            "distance_from_home": distances[shuffle_idx],
            "is_fraud": labels[shuffle_idx].astype(int),
        }
    )

    # Add latitude/longitude (simplified)
    df["merchant_lat"] = rng.uniform(25.0, 48.0, size=n_samples)
    df["merchant_lon"] = rng.uniform(-125.0, -70.0, size=n_samples)
    df["home_lat"] = df["merchant_lat"] + rng.normal(0, 0.1, size=n_samples)
    df["home_lon"] = df["merchant_lon"] + rng.normal(0, 0.1, size=n_samples)

    logger.info(
        "synthetic_data_generated",
        shape=df.shape,
        fraud_count=int(df["is_fraud"].sum()),
        fraud_pct=float(df["is_fraud"].mean() * 100),
    )

    return df.sort_values("timestamp").reset_index(drop=True)


def download_kaggle_dataset(output_dir: Path) -> Path:
    """Download the Kaggle Credit Card Fraud Detection dataset.

    Requires kaggle API credentials to be configured.

    Args:
        output_dir: Directory to save the downloaded dataset.

    Returns:
        Path to the downloaded CSV file.
    """
    try:
        import kaggle  # type: ignore[import-untyped]

        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "mlg-ulb/creditcardfraud",
            path=str(output_dir),
            unzip=True,
        )
        logger.info("kaggle_dataset_downloaded", output_dir=str(output_dir))
        return output_dir / "creditcard.csv"
    except ImportError:
        logger.warning("kaggle_not_installed", msg="Using synthetic data instead")
        raise
    except Exception as e:
        logger.error("kaggle_download_failed", error=str(e))
        raise


def make_dataset(
    source: str = "synthetic",
    output_dir: Optional[Path] = None,
    n_samples: int = 100_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create or download the dataset based on the specified source.

    Args:
        source: Data source - 'synthetic', 'kaggle', or path to existing CSV.
        output_dir: Directory to save the raw data.
        n_samples: Number of samples for synthetic data.
        random_state: Random seed.

    Returns:
        Raw transaction DataFrame.
    """
    if output_dir is None:
        output_dir = Path(__file__).parents[2] / "data" / "raw"

    output_dir.mkdir(parents=True, exist_ok=True)

    if source == "synthetic":
        df = generate_synthetic_data(n_samples=n_samples, random_state=random_state)
    elif source == "kaggle":
        csv_path = download_kaggle_dataset(output_dir)
        df = pd.read_csv(csv_path)
    elif Path(source).exists():
        df = pd.read_csv(source)
        logger.info("loaded_existing_data", path=source, shape=df.shape)
    else:
        raise ValueError(f"Unknown data source: {source}")

    # Save raw data
    output_path = output_dir / "transactions.parquet"
    df.to_parquet(output_path, index=False)
    logger.info("dataset_saved", path=str(output_path), shape=df.shape)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = make_dataset(source="synthetic", n_samples=100_000)
    print(f"Dataset created: {df.shape}")
    print(f"Fraud ratio: {df['is_fraud'].mean():.4f}")
