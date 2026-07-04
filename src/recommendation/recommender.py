"""
Content-based product recommendation.
Strategy: cosine similarity over feature vectors,
          restricted to within-cluster neighbours (clustering constraint).
          Falls back to global similarity for noise points (cluster label == -1).

Input:  feature matrix, cluster labels, product metadata
Output: ranked list of top-N similar products
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as _cosine_similarity


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Compute full (n_products, n_products) cosine similarity matrix."""
    return _cosine_similarity(X).astype(np.float32)


def recommend(
    query_product_id: str,
    feature_matrix: np.ndarray,
    cluster_labels: np.ndarray,
    product_ids: list[str],
    top_n: int,
) -> list[str]:
    """
    Return top_n most similar products to query_product_id.

    Similarity is computed within the same cluster.  If the query product is
    a HDBSCAN noise point (label == -1) or has no in-cluster neighbours,
    the constraint is relaxed and similarity is computed globally.

    Parameters
    ----------
    query_product_id : product ID that must exist in product_ids
    feature_matrix   : (n_products, n_features) scaled feature matrix
    cluster_labels   : (n_products,) integer cluster assignments
    product_ids      : list of product IDs, row-aligned with feature_matrix
    top_n            : number of recommendations to return

    Returns
    -------
    List of product IDs sorted by descending similarity (query excluded).
    """
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}

    if query_product_id not in pid_to_idx:
        raise ValueError(f"Product '{query_product_id}' not found in feature matrix.")

    query_idx = pid_to_idx[query_product_id]
    query_vec = feature_matrix[[query_idx]]          # shape (1, n_features)
    query_cluster = cluster_labels[query_idx]

    # Candidate selection: within-cluster, unless query is noise
    if query_cluster == -1:
        candidate_mask = np.ones(len(product_ids), dtype=bool)
    else:
        candidate_mask = cluster_labels == query_cluster

    # Exclude the query itself
    candidate_mask[query_idx] = False
    candidate_indices = np.where(candidate_mask)[0]

    if len(candidate_indices) == 0:
        # No neighbours in cluster → fall back to global pool
        candidate_mask = np.ones(len(product_ids), dtype=bool)
        candidate_mask[query_idx] = False
        candidate_indices = np.where(candidate_mask)[0]

    candidate_vecs = feature_matrix[candidate_indices]
    sims = _cosine_similarity(query_vec, candidate_vecs)[0]   # shape (n_candidates,)

    top_k = min(top_n, len(sims))
    top_local = np.argpartition(sims, -top_k)[-top_k:]
    top_local_sorted = top_local[np.argsort(sims[top_local])[::-1]]

    return [product_ids[candidate_indices[i]] for i in top_local_sorted]


def recommend_global(
    query_product_id: str,
    feature_matrix: np.ndarray,
    product_ids: list[str],
    top_n: int,
) -> list[str]:
    """
    Global cosine similarity baseline — no cluster constraint.

    Use to compare against the cluster-constrained recommend() to quantify
    the value of the clustering step.

    Returns
    -------
    List of product IDs sorted by descending cosine similarity (query excluded).
    """
    pid_to_idx = {pid: i for i, pid in enumerate(product_ids)}

    if query_product_id not in pid_to_idx:
        raise ValueError(f"Product '{query_product_id}' not found in feature matrix.")

    query_idx = pid_to_idx[query_product_id]
    query_vec = feature_matrix[[query_idx]]

    candidate_mask = np.ones(len(product_ids), dtype=bool)
    candidate_mask[query_idx] = False
    candidate_indices = np.where(candidate_mask)[0]

    sims = _cosine_similarity(query_vec, feature_matrix[candidate_indices])[0]
    top_k = min(top_n, len(sims))
    top_local = np.argpartition(sims, -top_k)[-top_k:]
    top_local_sorted = top_local[np.argsort(sims[top_local])[::-1]]

    return [product_ids[candidate_indices[i]] for i in top_local_sorted]


def aspect_overlap(
    query_product_id: str,
    rec_product_id: str,
    aspect_profiles: dict,
) -> float:
    """
    Jaccard similarity of aspect keys shared between two products.

    Returns a value in [0, 1]; higher means the two products share more
    discussed aspects (e.g. both reviewed for battery, camera, price).
    Useful as a diversity / relevance metric alongside cosine similarity.
    """
    q_aspects = set(aspect_profiles.get(query_product_id, {}).keys())
    r_aspects = set(aspect_profiles.get(rec_product_id, {}).keys())
    union = q_aspects | r_aspects
    if not union:
        return 0.0
    return len(q_aspects & r_aspects) / len(union)
