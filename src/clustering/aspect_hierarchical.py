"""Hierarchical clustering of ABSA-extracted aspects."""

import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer

DEFAULT_SBERT_MODEL = "all-MiniLM-L6-v2"


def embed_aspects(
    aspect_terms: list[str],
    model_name: str = DEFAULT_SBERT_MODEL,
) -> np.ndarray:
    """Encode a list of aspect term strings into dense embeddings.

    Returns np.ndarray, shape (n_aspects, embedding_dim).
    """
    model = SentenceTransformer(model_name)
    return model.encode(aspect_terms, show_progress_bar=True, convert_to_numpy=True)


def hierarchical_linkage(
    embeddings: np.ndarray,
    method: str = "ward",
    metric: str = "cosine",
) -> np.ndarray:
    """Return the scipy linkage matrix, shape ``(n_samples - 1, 4)``, of the aspect
    embeddings.
    """
    if method == "ward" and metric != "euclidean":
        method = "average"
    return linkage(embeddings, method=method, metric=metric)


def find_optimal_cut(
    linkage_matrix: np.ndarray,
    embeddings: np.ndarray,
    max_clusters: int = 20,
    min_clusters: int = 2,
    metric: str = "cosine",
) -> tuple[int, float]:
    """Pick the cluster count in ``[min_clusters, max_clusters]`` with the best
    silhouette.

    Returns ``(best_k, best_score)``.
    """
    best_score = -1.0
    best_k = min_clusters

    for k in range(min_clusters, max_clusters + 1):
        labels = fcluster(linkage_matrix, k, criterion="maxclust")
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            continue
        try:
            score = silhouette_score(embeddings, labels, metric=metric)
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_k = k

    return best_k, best_score


def cut_dendrogram(
    linkage_matrix: np.ndarray,
    n_clusters: int | None = None,
    distance_threshold: float | None = None,
) -> np.ndarray:
    """Cut the dendrogram into flat clusters; returns 1-indexed labels of shape
    ``(n_samples,)``.
    """
    if n_clusters is not None:
        return fcluster(linkage_matrix, n_clusters, criterion="maxclust")
    if distance_threshold is not None:
        return fcluster(linkage_matrix, distance_threshold, criterion="distance")
    raise ValueError("Either n_clusters or distance_threshold must be provided.")


def map_aspects_to_clusters(
    aspect_terms: list[str],
    labels: np.ndarray,
) -> dict[str, int]:
    """Build a dict mapping each aspect string to its cluster label.

    Labels are returned as-is (scipy fcluster returns 1-indexed ints).
    """
    return {aspect: int(label) for aspect, label in zip(aspect_terms, labels)}


def aggregate_profiles_by_cluster(
    aspect_profiles: dict[str, dict[str, dict[str, int]]],
    aspect_to_cluster: dict[str, int],
) -> dict[str, dict[int, dict[str, int]]]:
    """Aggregate per-product aspect profiles into per-product aspect-cluster profiles.

    For each product, sentiment counts of raw aspects belonging to the same cluster are
    summed.

    Returns dict : {product_id: {cluster_label: {sentiment: count}}}.
    """
    clustered_profiles: dict[str, dict[int, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0})
    )

    for pid, aspects in aspect_profiles.items():
        for aspect, counts in aspects.items():
            if aspect not in aspect_to_cluster:
                continue
            cluster_id = aspect_to_cluster[aspect]
            for sent, cnt in counts.items():
                clustered_profiles[pid][cluster_id][sent] += cnt

    return {pid: dict(clusters) for pid, clusters in clustered_profiles.items()}


def build_cluster_sentiment_vectors(
    clustered_profiles: dict[str, dict[int, dict[str, int]]],
    n_clusters: int,
) -> tuple[np.ndarray, list[str]]:
    """Build a fixed-size matrix (n_products, n_clusters * 3).

    Each cluster occupies three columns: [pos_ratio, neg_ratio, neu_ratio]. Missing
    clusters are left as zeros.

    Returns ``(matrix, product_ids)``.
    """
    product_ids = sorted(clustered_profiles.keys())
    matrix = np.zeros((len(product_ids), n_clusters * 3), dtype=np.float32)

    for i, pid in enumerate(product_ids):
        for cid, counts in clustered_profiles[pid].items():
            col_base = (cid - 1) * 3
            total = counts["positive"] + counts["negative"] + counts["neutral"]
            if total == 0:
                continue
            matrix[i, col_base] = counts["positive"] / total
            matrix[i, col_base + 1] = counts["negative"] / total
            matrix[i, col_base + 2] = counts["neutral"] / total

    return matrix, product_ids


def save_aspect_clustering(
    aspect_to_cluster: dict[str, int],
    linkage_matrix: np.ndarray,
    best_k: int,
    best_silhouette: float,
    out_dir: Path,
) -> None:
    """Persist aspect-to-cluster mapping, linkage matrix, and chosen hyper-params."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "aspect_to_cluster.json", "w", encoding="utf-8") as f:
        json.dump(aspect_to_cluster, f, indent=2, ensure_ascii=False)

    np.save(out_dir / "linkage_matrix.npy", linkage_matrix)

    meta = {"best_k": best_k, "best_silhouette": round(best_silhouette, 6)}
    with open(out_dir / "hierarchical_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_aspect_clustering(
    out_dir: Path,
) -> tuple[dict[str, int], np.ndarray, dict[str, Any]]:
    """Load persisted aspect clustering artefacts."""
    with open(out_dir / "aspect_to_cluster.json", "r", encoding="utf-8") as f:
        aspect_to_cluster = json.load(f)
    linkage_matrix = np.load(out_dir / "linkage_matrix.npy")
    with open(out_dir / "hierarchical_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return aspect_to_cluster, linkage_matrix, meta
