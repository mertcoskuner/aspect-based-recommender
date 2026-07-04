"""
LDA topic modeling via sklearn LatentDirichletAllocation.
Input:  token lists (list of list of str)
Output: (model, vectorizer, doc-topic matrix)
        coherence: gensim Cv (falls back to proxy if gensim unavailable)
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


def build_corpus(token_lists: list[list[str]]) -> tuple[Any, Any]:
    """
    Fit a CountVectorizer on token lists.
    Returns (document-term matrix, fitted vectorizer).
    """
    docs = [" ".join(tokens) for tokens in token_lists]
    vectorizer = CountVectorizer(max_df=0.95, min_df=5, max_features=10_000)
    dtm = vectorizer.fit_transform(docs)
    return dtm, vectorizer


def train(corpus: Any, vectorizer: Any, n_topics: int) -> Any:
    """Fit LDA and return the trained model."""
    model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=20,
        learning_method="online",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(corpus)
    return model


def get_topic_distributions(model: Any, corpus: Any) -> np.ndarray:
    """Return doc-topic distribution matrix, shape (n_docs, n_topics)."""
    return model.transform(corpus)


def get_top_words(model: Any, vectorizer: Any, n_words: int = 10) -> list[list[str]]:
    """Return top-n words per topic."""
    vocab = np.array(vectorizer.get_feature_names_out())
    return [vocab[topic.argsort()[-n_words:][::-1]].tolist()
            for topic in model.components_]


def evaluate_coherence(model: Any, token_lists: list[list[str]], vectorizer: Any) -> float:
    """
    Gensim Cv coherence for LDA topics.
    Falls back to a proxy overlap score if gensim is unavailable or raises.
    """
    top_words = get_top_words(model, vectorizer, n_words=10)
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
        token_sets = [set(tokens) for tokens in token_lists]
        scores = [
            sum(1 for ts in token_sets if set(words) & ts) / max(len(token_sets), 1)
            for words in top_words
        ]
        return float(np.mean(scores))


def save_results(model: Any, vectorizer: Any, topic_dist: np.ndarray,
                 coherence: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "lda_topic_dist.npy", topic_dist)
    top_words = get_top_words(model, vectorizer)
    with open(out_dir / "lda_topics.json", "w") as f:
        json.dump({"topics": top_words, "coherence": coherence}, f, indent=2)
