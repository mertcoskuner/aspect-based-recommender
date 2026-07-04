"""
Feature builder for the hierarchical-aspect-cluster pipeline.

Instead of the original raw-aspect vocabulary, this module creates per-product
feature vectors over *aspect clusters* discovered by hierarchical clustering.

Each product is represented as:
    v(p) = [cluster_0_pos, cluster_0_neg, cluster_0_neu,
            cluster_1_pos, cluster_1_neg, cluster_1_neu, ...]

Optionally a rating column can be appended.
"""

import json
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from src.clustering.aspect_hierarchical import (
    aggregate_profiles_by_cluster,
    build_cluster_sentiment_vectors,
)


def build_aspect_cluster_features(
    aspect_profiles: dict,
    aspect_to_cluster: dict[str, int],
    avg_ratings: dict[str, float] | None = None,
    with_rating: bool = True,
    rating_weight: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """
    Build per-product feature matrix using aspect-cluster sentiment ratios.

    Parameters
    ----------
    aspect_profiles : dict
        {product_id: {aspect_term: {sentiment: count}}}
    aspect_to_cluster : dict[str, int]
        Mapping from raw aspect term to cluster label (1-indexed).
    avg_ratings : dict[str, float] | None
        Optional average rating per product (0-5 scale).
    with_rating : bool
        Whether to append a (standardised) rating column.
    rating_weight : float
        Block weight for the rating column after standardisation.

    Returns
    -------
    feature_matrix : np.ndarray
    product_ids : list[str]
    """
    clustered_profiles = aggregate_profiles_by_cluster(aspect_profiles, aspect_to_cluster)
    n_clusters = max(aspect_to_cluster.values())  # labels are 1-indexed
    matrix, product_ids = build_cluster_sentiment_vectors(clustered_profiles, n_clusters)

    # Standardise sentiment block
    matrix = StandardScaler().fit_transform(matrix)

    if with_rating and avg_ratings:
        rating_col = np.array(
            [avg_ratings.get(pid, 3.0) / 5.0 for pid in product_ids],
            dtype=np.float32,
        ).reshape(-1, 1)
        rating_scaled = StandardScaler().fit_transform(rating_col) * rating_weight
        matrix = np.hstack([matrix, rating_scaled]).astype(np.float32)

    return matrix, product_ids


def save_aspect_cluster_features(
    matrix: np.ndarray,
    product_ids: list[str],
    path: Path,
) -> None:
    """Persist matrix and aligned product IDs."""
    np.save(path, matrix)
    ids_path = path.with_suffix(".json")
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(product_ids, f)


def load_aspect_cluster_features(path: Path) -> tuple[np.ndarray, list[str]]:
    """Load persisted matrix and aligned product IDs."""
    matrix = np.load(path)
    ids_path = path.with_suffix(".json")
    with open(ids_path, "r", encoding="utf-8") as f:
        product_ids = json.load(f)
    return matrix, product_ids
