"""
Aspect-Based Sentiment Analysis using InstructABSA.

Model : kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined (T5-based seq2seq)
Task  : Joint — extracts aspect terms AND sentiment polarity in one pass

Input  : review text strings
Output : list of (aspect_term, sentiment_label) tuples per review
         e.g. [("battery life", "positive"), ("keyboard", "negative")]

Output format from the model: "battery life:positive, keyboard:negative"
Special case — no aspect found: "noaspectterm:none"
"""

import re
from collections import defaultdict
from typing import Any

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

SENTIMENT_LABELS = {"positive", "negative", "neutral"}
BATCH_SIZE = 32

INSTRUCTION = (
    "Definition: The output will be the aspects (both implicit and explicit) "
    "and the aspects sentiment polarity. In cases where there are no aspects "
    "the output should be noaspectterm:none.\n"
    "Positive Example 1-\n"
    "input: With the great variety on the menu , there is something for everyone .\n"
    "output: menu:positive, variety:positive\n"
    "Positive Example 2-\n"
    "input: The battery life is amazing and lasts all day .\n"
    "output: battery life:positive\n"
    "Negative Example 1-\n"
    "input: The screen resolution is terrible and hurts my eyes .\n"
    "output: screen resolution:negative\n"
    "Negative Example 2-\n"
    "input: Keyboard is stiff and uncomfortable to type on .\n"
    "output: keyboard:negative\n"
    "Neutral Example 1-\n"
    "input: The device comes with a standard charger in the box .\n"
    "output: charger:neutral\n"
    "Neutral Example 2-\n"
    "input: The phone has a headphone jack .\n"
    "output: headphone jack:neutral\n"
    "Now complete the following example-\n"
    "input: "
)


def load_model(model_name: str) -> tuple[Any, Any]:
    """Load InstructABSA (T5-based seq2seq) model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _build_prompt(text: str) -> str:
    return INSTRUCTION + text + "\noutput:"


def _parse_output(output_text: str) -> list[tuple[str, str]]:
    """
    Parse model output string into (aspect, sentiment) tuples.
    Expected format: "aspect1:sentiment1, aspect2:sentiment2"
    """
    tuples: list[tuple[str, str]] = []
    for chunk in output_text.split(","):
        chunk = chunk.strip()
        if not chunk or chunk.startswith("noaspectterm"):
            continue
        if ":" not in chunk:
            continue
        aspect, _, sentiment = chunk.rpartition(":")
        aspect = aspect.strip()
        sentiment = sentiment.strip().lower()
        # normalise label variants
        if sentiment.startswith("pos"):
            sentiment = "positive"
        elif sentiment.startswith("neg"):
            sentiment = "negative"
        elif sentiment.startswith("neu"):
            sentiment = "neutral"
        if aspect and sentiment in SENTIMENT_LABELS:
            tuples.append((aspect, sentiment))
    return tuples


def extract_tuples(text: str, model: Any, tokenizer: Any) -> list[tuple[str, str]]:
    """Run inference on a single review and return (aspect, sentiment) tuples."""
    device = next(model.parameters()).device
    prompt = _build_prompt(text)
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=512).to(device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=128)
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return _parse_output(output_text)


def extract_tuples_batch(
    texts: list[str], model: Any, tokenizer: Any
) -> list[list[tuple[str, str]]]:
    """
    Batch inference — faster than calling extract_tuples in a loop.
    Returns a list of tuple-lists, one per input text.
    """
    device = next(model.parameters()).device
    all_results: list[list[tuple[str, str]]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        prompts = [_build_prompt(t) for t in batch]
        inputs = tokenizer(prompts, return_tensors="pt", truncation=True,
                           max_length=512, padding=True).to(device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=128)
        decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        all_results.extend(_parse_output(d) for d in decoded)

    return all_results


def aggregate_by_product(
    df: pd.DataFrame,
) -> dict[str, dict[str, dict[str, int]]]:
    """
    Aggregate per-review tuples into per-product aspect profiles.

    Returns:
        {
          product_id: {
            aspect_term: {"positive": int, "negative": int, "neutral": int}
          }
        }
    """
    profiles: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0})
    )
    for _, row in df.iterrows():
        pid = str(row["product_id"])
        for aspect, sentiment in row.get("absa_tuples", []):
            profiles[pid][aspect][sentiment] += 1

    return {pid: dict(aspects) for pid, aspects in profiles.items()}
