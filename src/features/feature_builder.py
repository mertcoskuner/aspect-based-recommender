"""Builds the per-product feature vector: v(p) = [topic_distribution | aspect_sentiments
| avg_rating].
"""

import json
import numpy as np
from collections import Counter
from pathlib import Path
from sklearn.preprocessing import StandardScaler


def _build_vocab_tfidf(
    aspect_profiles: dict,
    vocab_size: int,
    min_df: int = 5,
    max_df_frac: float = 0.80,
) -> list[str]:
    """Select aspect vocabulary using TF-IDF weighting."""
    n_products = len(aspect_profiles)
    doc_freq: Counter = Counter()
    term_counts: Counter = Counter()

    for profile in aspect_profiles.values():
        doc_freq.update(profile.keys())
        for aspect, counts in profile.items():
            term_counts[aspect] += (
                counts["positive"] + counts["negative"] + counts["neutral"]
            )

    idf = {
        aspect: np.log(n_products / df)
        for aspect, df in doc_freq.items()
        if df >= min_df and df / n_products <= max_df_frac
    }

    tfidf_score = {a: term_counts[a] * idf[a] for a in idf}
    return sorted(tfidf_score, key=tfidf_score.get, reverse=True)[:vocab_size]


def encode_aspect_sentiments(aspect_profiles: dict, vocab: list[str]) -> np.ndarray:
    """Encode per-product aspect profiles into a fixed-size matrix."""
    product_ids = sorted(aspect_profiles.keys())
    vocab_idx = {a: i for i, a in enumerate(vocab)}
    matrix = np.zeros((len(product_ids), len(vocab) * 3), dtype=np.float32)

    for row, pid in enumerate(product_ids):
        for aspect, counts in aspect_profiles[pid].items():
            if aspect not in vocab_idx:
                continue
            total = counts["positive"] + counts["negative"] + counts["neutral"]
            if total == 0:
                continue
            col = vocab_idx[aspect] * 3
            matrix[row, col] = counts["positive"] / total
            matrix[row, col + 1] = counts["negative"] / total
            matrix[row, col + 2] = counts["neutral"] / total

    return matrix


def build(
    topic_distributions: np.ndarray,
    aspect_profiles: dict,
    avg_ratings: dict,
    product_ids_per_review: list[str],
    vocab_size: int = 100,
    min_reviews: int = 2,
    topic_weight: float = 1.0,
    aspect_weight: float = 2.0,
    rating_weight: float = 0.5,
) -> tuple[np.ndarray, list[str]]:
    """Build the block-weighted per-product feature matrix.

    Returns ``(feature_matrix, product_ids)``; the matrix has ``n_topics + vocab_size *
    3 + 1`` columns.
    """
    review_counts: Counter = Counter(product_ids_per_review)
    target_pids = sorted(
        pid for pid in aspect_profiles if review_counts.get(pid, 0) >= min_reviews
    )
    pid_set = set(target_pids)

    pid_to_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(product_ids_per_review):
        if pid in pid_set:
            pid_to_indices.setdefault(pid, []).append(idx)

    topic_agg = np.array(
        [topic_distributions[pid_to_indices[pid]].mean(axis=0) for pid in target_pids],
        dtype=np.float32,
    )

    vocab = _build_vocab_tfidf(
        {pid: aspect_profiles[pid] for pid in target_pids},
        vocab_size,
    )
    aspect_enc = encode_aspect_sentiments(
        {pid: aspect_profiles[pid] for pid in target_pids},
        vocab,
    )

    rating_col = np.array(
        [avg_ratings.get(pid, 3.0) / 5.0 for pid in target_pids],
        dtype=np.float32,
    ).reshape(-1, 1)

    topic_scaled = StandardScaler().fit_transform(topic_agg)
    aspect_scaled = StandardScaler().fit_transform(aspect_enc)
    rating_scaled = StandardScaler().fit_transform(rating_col)

    feature_matrix = np.hstack(
        [
            topic_scaled * topic_weight,
            aspect_scaled * aspect_weight,
            rating_scaled * rating_weight,
        ]
    ).astype(np.float32)

    return feature_matrix, target_pids


def save(matrix: np.ndarray, product_ids: list[str], path: Path) -> None:
    np.save(path, matrix)
    ids_path = path.with_suffix(".json")
    with open(ids_path, "w") as f:
        json.dump(product_ids, f)


def load(path: Path) -> tuple[np.ndarray, list[str]]:
    matrix = np.load(path)
    ids_path = path.with_suffix(".json")
    with open(ids_path) as f:
        product_ids = json.load(f)
    return matrix, product_ids
