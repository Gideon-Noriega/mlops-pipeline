"""Feature store interface for managing and serving features.

Provides an abstraction layer for feature storage and retrieval,
supporting both local file-based storage and remote feature stores.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


class FeatureStore(ABC):
    """Abstract interface for a feature store.

    Provides methods for storing, retrieving, and managing feature sets.
    """

    @abstractmethod
    def save_features(
        self,
        features: pd.DataFrame,
        feature_set_name: str,
        version: str | None = None,
    ) -> str:
        """Save a feature set to the store.

        Args:
            features: DataFrame of features.
            feature_set_name: Name of the feature set.
            version: Optional version identifier.

        Returns:
            Version identifier of the saved features.
        """
        ...

    @abstractmethod
    def load_features(
        self,
        feature_set_name: str,
        version: str | None = None,
    ) -> pd.DataFrame:
        """Load a feature set from the store.

        Args:
            feature_set_name: Name of the feature set.
            version: Specific version to load. Defaults to latest.

        Returns:
            Feature DataFrame.
        """
        ...

    @abstractmethod
    def list_versions(self, feature_set_name: str) -> list[str]:
        """List available versions of a feature set.

        Args:
            feature_set_name: Name of the feature set.

        Returns:
            List of version identifiers.
        """
        ...

    @abstractmethod
    def get_metadata(self, feature_set_name: str, version: str | None = None) -> dict[str, Any]:
        """Get metadata about a feature set version.

        Args:
            feature_set_name: Name of the feature set.
            version: Specific version. Defaults to latest.

        Returns:
            Metadata dictionary.
        """
        ...


class LocalFeatureStore(FeatureStore):
    """File-based local feature store implementation.

    Stores features as parquet files with JSON metadata in a structured
    directory hierarchy.

    Attributes:
        base_path: Root directory for feature storage.
    """

    def __init__(self, base_path: Path | str | None = None) -> None:
        """Initialize the local feature store.

        Args:
            base_path: Root directory for storage. Defaults to data/features/.
        """
        if base_path is None:
            base_path = Path(__file__).parents[2] / "data" / "features"
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save_features(
        self,
        features: pd.DataFrame,
        feature_set_name: str,
        version: str | None = None,
    ) -> str:
        """Save features to local parquet file.

        Args:
            features: Feature DataFrame.
            feature_set_name: Name identifier.
            version: Version string. Auto-generated if None.

        Returns:
            Version identifier.
        """
        if version is None:
            version = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

        feature_dir = self.base_path / feature_set_name / version
        feature_dir.mkdir(parents=True, exist_ok=True)

        # Save data
        data_path = feature_dir / "features.parquet"
        features.to_parquet(data_path, index=False)

        # Save metadata
        metadata = {
            "feature_set_name": feature_set_name,
            "version": version,
            "n_rows": len(features),
            "n_columns": len(features.columns),
            "columns": features.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in features.dtypes.items()},
            "created_at": pd.Timestamp.now().isoformat(),
        }
        metadata_path = feature_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            "features_saved",
            feature_set=feature_set_name,
            version=version,
            shape=features.shape,
        )

        return version

    def load_features(
        self,
        feature_set_name: str,
        version: str | None = None,
    ) -> pd.DataFrame:
        """Load features from local parquet file.

        Args:
            feature_set_name: Name identifier.
            version: Specific version. Loads latest if None.

        Returns:
            Feature DataFrame.
        """
        if version is None:
            versions = self.list_versions(feature_set_name)
            if not versions:
                raise FileNotFoundError(f"No versions found for feature set: {feature_set_name}")
            version = versions[-1]  # Latest

        data_path = self.base_path / feature_set_name / version / "features.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"Feature file not found: {data_path}")

        df = pd.read_parquet(data_path)
        logger.info(
            "features_loaded",
            feature_set=feature_set_name,
            version=version,
            shape=df.shape,
        )
        return df

    def list_versions(self, feature_set_name: str) -> list[str]:
        """List available versions sorted chronologically.

        Args:
            feature_set_name: Name identifier.

        Returns:
            Sorted list of version strings.
        """
        feature_dir = self.base_path / feature_set_name
        if not feature_dir.exists():
            return []

        versions = sorted(
            [d.name for d in feature_dir.iterdir() if d.is_dir() and (d / "features.parquet").exists()]
        )
        return versions

    def get_metadata(self, feature_set_name: str, version: str | None = None) -> dict[str, Any]:
        """Get metadata for a feature set version.

        Args:
            feature_set_name: Name identifier.
            version: Specific version. Uses latest if None.

        Returns:
            Metadata dictionary.
        """
        if version is None:
            versions = self.list_versions(feature_set_name)
            if not versions:
                return {"error": f"No versions found for: {feature_set_name}"}
            version = versions[-1]

        metadata_path = self.base_path / feature_set_name / version / "metadata.json"
        if not metadata_path.exists():
            return {"error": f"Metadata not found for {feature_set_name}/{version}"}

        with open(metadata_path) as f:
            return json.load(f)

    def delete_version(self, feature_set_name: str, version: str) -> bool:
        """Delete a specific feature set version.

        Args:
            feature_set_name: Name identifier.
            version: Version to delete.

        Returns:
            True if deleted successfully.
        """
        import shutil

        version_dir = self.base_path / feature_set_name / version
        if version_dir.exists():
            shutil.rmtree(version_dir)
            logger.info("feature_version_deleted", feature_set=feature_set_name, version=version)
            return True
        return False
