"""
Product clustering over feature vectors.
Algorithms: K-Means (sklearn) and HDBSCAN
Evaluation : silhouette coefficient, saved to data/results/clustering_metrics.json

Input:  feature matrix  np.ndarray  (n_products, n_features)
Output: cluster label array (n_products,)
"""

import json
import numpy as np
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import hdbscan
from umap import UMAP


_UMAP_N_COMPONENTS = 10
_UMAP_N_NEIGHBORS  = 15
_UMAP_MIN_DIST     = 0.1
_RANDOM_STATE      = 42


def _reduce(X: np.ndarray) -> np.ndarray:
    """UMAP dimensionality reduction before clustering."""
    return UMAP(
        n_components=_UMAP_N_COMPONENTS,
        n_neighbors=_UMAP_N_NEIGHBORS,
        min_dist=_UMAP_MIN_DIST,
        metric="cosine",
        random_state=_RANDOM_STATE,
    ).fit_transform(X)


def run_kmeans(X_red: np.ndarray, k: int) -> np.ndarray:
    """K-Means on already-reduced features. Returns label array (n_products,)."""
    model = KMeans(n_clusters=k, random_state=_RANDOM_STATE, n_init=10)
    return model.fit_predict(X_red)


def run_hdbscan(X_red: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """HDBSCAN on already-reduced features. Returns label array (-1 = noise)."""
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        core_dist_n_jobs=-1,
    )
    return model.fit_predict(X_red)


def silhouette(X_red: np.ndarray, labels: np.ndarray) -> float:
    """
    Silhouette coefficient on already-reduced features.
    HDBSCAN noise points (label == -1) are excluded before scoring.
    Returns 0.0 if fewer than 2 non-noise clusters exist.
    """
    mask = labels != -1
    X_clean, labels_clean = X_red[mask], labels[mask]

    if len(set(labels_clean)) < 2:
        return 0.0

    sample_size = min(len(X_clean), 5000)
    return float(
        silhouette_score(X_clean, labels_clean, sample_size=sample_size, random_state=_RANDOM_STATE)
    )


def compare_and_save(
    X: np.ndarray,
    kmeans_k: int,
    hdbscan_min: int,
    out_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Run K-Means and HDBSCAN on UMAP-reduced features, compute silhouette for each,
    persist per-run labels and metrics JSON.

    Reduction is done once so both algorithms share the same embedding.

    Returns
    -------
    best_labels  : np.ndarray   label array from the algorithm with higher silhouette
    km_labels    : np.ndarray   K-Means label array
    hdb_labels   : np.ndarray   HDBSCAN label array
    metrics      : dict         {kmeans_silhouette, hdbscan_silhouette, ...}
    """
    X_red = _reduce(X)

    km_labels  = run_kmeans(X_red, kmeans_k)
    hdb_labels = run_hdbscan(X_red, hdbscan_min)

    km_sil  = silhouette(X_red, km_labels)
    hdb_sil = silhouette(X_red, hdb_labels)

    n_hdb_clusters = len(set(hdb_labels) - {-1})
    n_noise = int((hdb_labels == -1).sum())

    metrics = {
        "kmeans_silhouette":   round(km_sil, 6),
        "hdbscan_silhouette":  round(hdb_sil, 6),
        "kmeans_n_clusters":   kmeans_k,
        "hdbscan_n_clusters":  n_hdb_clusters,
        "hdbscan_noise_count": n_noise,
        "best_algorithm":      "kmeans" if km_sil >= hdb_sil else "hdbscan",
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save per-run label arrays (never overwrite canonical files from other runs)
    np.save(out_path.parent / f"kmeans_labels_k{kmeans_k}.npy", km_labels)
    np.save(out_path.parent / f"hdbscan_labels_mcs{hdbscan_min}.npy", hdb_labels)

    best_labels = km_labels if km_sil >= hdb_sil else hdb_labels
    return best_labels, km_labels, hdb_labels, metrics
