"""
BERTopic topic modeling.
Pipeline: sentence-transformers → UMAP → HDBSCAN → c-TF-IDF
Input:  clean review texts (str)
Output: (model, topic assignments, doc-topic distributions)
        coherence: gensim Cv (falls back to proxy if gensim unavailable)
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN


def train(texts: list[str], min_topic_size: int) -> tuple[Any, list[int]]:
    """
    Fit BERTopic and return (model, topic_labels).
    Topic label -1 means outlier (no assigned topic).
    """
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        language="english",
        calculate_probabilities=True,
        verbose=True,
    )

    topics, _ = model.fit_transform(texts)
    return model, topics


def get_topic_distributions(model: Any, texts: list[str]) -> np.ndarray:
    """
    Return approximate per-document topic probability matrix.
    Shape: (n_docs, n_topics).  Outlier topic (-1) is excluded.
    """
    topic_distr, _ = model.approximate_distribution(texts, batch_size=256)
    return np.array(topic_distr)


def get_top_words(model: Any, n_words: int = 10) -> dict[int, list[str]]:
    """Return {topic_id: [word, ...]} for all topics except -1."""
    return {
        topic_id: [word for word, _ in words[:n_words]]
        for topic_id, words in model.get_topics().items()
        if topic_id != -1
    }


def evaluate_coherence(model: Any, texts: list[str]) -> float:
    """
    Gensim Cv coherence for BERTopic topics.
    Falls back to a proxy overlap score if gensim is unavailable or raises.
    """
    top_words_dict = get_top_words(model, n_words=10)
    if not top_words_dict:
        return 0.0
    top_words = list(top_words_dict.values())
    token_lists = [t.split() for t in texts]
    try:
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel
        dictionary = Dictionary(token_lists)
        cm = CoherenceModel(
            topics=top_words,
            texts=token_lists,
            dictionary=dictionary,
            coherence="c_v",
        )
        return float(cm.get_coherence())
    except Exception:
        token_sets = [set(t.split()) for t in texts]
        scores = [
            sum(1 for ts in token_sets if set(words) & ts) / max(len(token_sets), 1)
            for words in top_words
        ]
        return float(np.mean(scores))


def save_results(model: Any, topic_dist: np.ndarray,
                 coherence: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "bertopic_topic_dist.npy", topic_dist)
    top_words = get_top_words(model)
    with open(out_dir / "bertopic_topics.json", "w") as f:
        json.dump({"topics": top_words, "coherence": coherence}, f, indent=2)
    model.save(str(out_dir / "bertopic_model"))
