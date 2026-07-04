"""
Recommender that operates on aspect-cluster sentiment vectors.

The input feature matrix is expected to be the output of
src.features.aspect_cluster_features.build_aspect_cluster_features:
each row = [cluster_0_pos, cluster_0_neg, cluster_0_neu, ...] (plus optional rating).

Two strategies are provided:
  1. Global cosine similarity over aspect-cluster vectors.
  2. Cluster-constrained similarity (if product-level clustering was applied
     on top of aspect-cluster vectors — optional).
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as _cosine_similarity


def recommend_aspect_clusters(
    query_product_id: str,
    feature_matrix: np.ndarray,
    product_ids: list[str],
    top_n: int = 5,
    cluster_labels: np.ndarray | None = None,
) -> list[str]:
    """
    Return top-N most similar products based on aspect-cluster sentiment vectors.

    If cluster_labels is provided, similarity is restricted to products that
    share the same cluster label as the query product (analogous to the
    original cluster-constrained recommender, but clusters may come from any
    algorithm, e.g. hierarchical clustering on aspect-cluster vectors).

    Parameters
    ----------
    query_product_id : str
    feature_matrix : np.ndarray, shape (n_products, n_features)
    product_ids : list[str]
    top_n : int
    cluster_labels : np.ndarray | None
        Optional (n_products,) integer cluster assignments.

    Returns
    -------
    list[str]
        Top-N recommended product IDs, sorted by descending similarity.
    """
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}
    if query_product_id not in pid_to_idx:
        raise ValueError(f"Product '{query_product_id}' not found in feature matrix.")

    query_idx = pid_to_idx[query_product_id]
    query_vec = feature_matrix[[query_idx]]  # shape (1, n_features)

    # Candidate selection
    if cluster_labels is not None:
        query_cluster = cluster_labels[query_idx]
        if query_cluster == -1:
            candidate_mask = np.ones(len(product_ids), dtype=bool)
        else:
            candidate_mask = cluster_labels == query_cluster
    else:
        candidate_mask = np.ones(len(product_ids), dtype=bool)

    candidate_mask[query_idx] = False
    candidate_indices = np.where(candidate_mask)[0]

    if len(candidate_indices) == 0:
        # fallback to global pool
        candidate_mask = np.ones(len(product_ids), dtype=bool)
        candidate_mask[query_idx] = False
        candidate_indices = np.where(candidate_mask)[0]

    candidate_vecs = feature_matrix[candidate_indices]
    sims = _cosine_similarity(query_vec, candidate_vecs)[0]

    top_k = min(top_n, len(sims))
    top_local = np.argpartition(sims, -top_k)[-top_k:]
    top_local_sorted = top_local[np.argsort(sims[top_local])[::-1]]

    return [product_ids[candidate_indices[i]] for i in top_local_sorted]


def recommend_aspect_clusters_global(
    query_product_id: str,
    feature_matrix: np.ndarray,
    product_ids: list[str],
    top_n: int = 5,
) -> list[str]:
    """
    Global cosine-similarity baseline over aspect-cluster vectors.
    No cluster constraint; purely content-based on sentiment ratios.
    """
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}
    if query_product_id not in pid_to_idx:
        raise ValueError(f"Product '{query_product_id}' not found in feature matrix.")

    query_idx = pid_to_idx[query_product_id]
    query_vec = feature_matrix[[query_idx]]

    sims = _cosine_similarity(query_vec, feature_matrix)[0]
    sims[query_idx] = -1.0  # exclude self

    top_k = min(top_n, len(sims))
    top_local = np.argpartition(sims, -top_k)[-top_k:]
    top_local_sorted = top_local[np.argsort(sims[top_local])[::-1]]

    return [product_ids[i] for i in top_local_sorted]


def cluster_label_summary(
    cluster_labels: np.ndarray,
    product_ids: list[str],
) -> dict[int, list[str]]:
    """
    Utility: map each cluster label to the list of product IDs it contains.
    """
    summary: dict[int, list[str]] = {}
    for idx, label in enumerate(cluster_labels):
        summary.setdefault(int(label), []).append(product_ids[idx])
    return summary
