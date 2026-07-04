"""
Text preprocessing pipeline.
Input:  raw review DataFrame  (columns: product_id, rating, review_text, ...)
Output: processed DataFrame   (adds: clean_text, tokens)

Steps: lowercase → strip HTML/URLs/non-alpha → tokenize → remove stopwords → lemmatize
"""

import re

import nltk
import pandas as pd
import spacy

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

STOP_WORDS = set(stopwords.words("english"))

_HTML_RE  = re.compile(r"<[^>]+>")
_URL_RE   = re.compile(r"https?://\S+|www\.\S+")
_ALPHA_RE = re.compile(r"[^a-z\s']")
_SPACE_RE = re.compile(r"\s+")


def clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _ALPHA_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def lemmatize(tokens: list[str]) -> list[str]:
    doc = nlp(" ".join(tokens))
    return [t.lemma_ for t in doc if not t.is_space and len(t.lemma_) > 1]


def _lemmatize_batch(texts: list[str]) -> list[list[str]]:
    results = []
    for doc in nlp.pipe(texts, batch_size=256):
        results.append([t.lemma_ for t in doc if not t.is_space and len(t.lemma_) > 1])
    return results


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["clean_text"] = df["review_text"].apply(clean)
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)

    tokens_no_stop = [
        remove_stopwords(tokenize(t)) for t in df["clean_text"]
    ]

    joined = [" ".join(t) for t in tokens_no_stop]
    df["tokens"] = _lemmatize_batch(joined)

    return df
