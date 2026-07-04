from __future__ import annotations

import logging
from typing import Any

import hdbscan
import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


class ReviewClusterer:
    """Clusters review embeddings using HDBSCAN or K-Means."""

    def __init__(
        self,
        algorithm: str = "hdbscan",
        min_cluster_size: int = 5,
        n_clusters: int | None = None,
    ):
        """
        Args:
            algorithm: Clustering algorithm ('hdbscan' or 'kmeans').
            min_cluster_size: Minimum cluster size for HDBSCAN.
            n_clusters: Number of clusters for K-Means (if None, uses heuristic).
        """
        self.algorithm = algorithm
        self.min_cluster_size = min_cluster_size
        self.n_clusters = n_clusters

    def cluster(self, embeddings: list[list[float]]) -> list[int]:
        """
        Cluster embeddings and return cluster labels.

        Args:
            embeddings: List of embedding vectors.

        Returns:
            List of cluster labels (-1 indicates noise/outlier for HDBSCAN).
        """
        if not embeddings:
            return []

        embeddings_array = np.array(embeddings)

        if self.algorithm == "hdbscan":
            return self._cluster_hdbscan(embeddings_array)
        elif self.algorithm == "kmeans":
            return self._cluster_kmeans(embeddings_array)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

    def _cluster_hdbscan(self, embeddings: np.ndarray) -> list[int]:
        """Cluster using HDBSCAN."""
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(embeddings)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        logger.info(f"HDBSCAN: Found {n_clusters} clusters, {n_noise} noise points")
        
        return labels.tolist()

    def _cluster_kmeans(self, embeddings: np.ndarray) -> list[int]:
        """Cluster using K-Means."""
        n_samples = len(embeddings)
        
        # Heuristic: use sqrt(n/2) clusters if not specified
        if self.n_clusters is None:
            self.n_clusters = max(2, int(np.sqrt(n_samples / 2)))
        
        # Cap n_clusters to number of samples
        self.n_clusters = min(self.n_clusters, n_samples)
        
        clusterer = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10,
        )
        labels = clusterer.fit_predict(embeddings)
        
        logger.info(f"K-Means: Created {self.n_clusters} clusters")
        
        return labels.tolist()
