"""
Downloads the Amazon Reviews 2023 — Cell Phones & Accessories category
from Hugging Face and saves a clean CSV to data/raw/.

Source : McAuley-Lab/Amazon-Reviews-2023
File   : raw/review_categories/Cell_Phones_and_Accessories.jsonl

Output columns saved to CSV:
    product_id   — parent_asin (groups colour/size variants)
    rating       — 1.0 – 5.0
    review_title — title of the review
    review_text  — body text of the review
    verified     — verified_purchase flag
    timestamp    — unix timestamp

Usage:
    python -m src.scraper.amazon_scraper
    python -m src.scraper.amazon_scraper --sample 100000
"""
import argparse
import json
import gzip
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from config import DATA_RAW

DATASET_REPO  = "McAuley-Lab/Amazon-Reviews-2023"
JSONL_PATH    = "raw/review_categories/Cell_Phones_and_Accessories.jsonl"
OUTPUT_FILE   = DATA_RAW / "cell_phones_reviews.csv"

KEEP_COLS = {
    "parent_asin":       "product_id",
    "rating":            "rating",
    "title":             "review_title",
    "text":              "review_text",
    "verified_purchase": "verified",
    "timestamp":         "timestamp",
}


def _open(path: str):
    """Open plain or gzip-compressed file transparently."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def download(sample: int | None = None) -> pd.DataFrame:
    """
    Download the JSONL review file and return a DataFrame.
    Pass sample=N to stop after N rows (memory-efficient for large files).
    """
    print(f"Downloading {JSONL_PATH} from HuggingFace Hub...")
    local_path = hf_hub_download(
        repo_id=DATASET_REPO,
        filename=JSONL_PATH,
        repo_type="dataset",
    )
    print(f"Reading {local_path} ...")

    records: list[dict] = []
    with _open(local_path) as f:
        for i, line in enumerate(f):
            if sample is not None and i >= sample:
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append({new: obj.get(old) for old, new in KEEP_COLS.items()})
            if (i + 1) % 100_000 == 0:
                print(f"  {i + 1:,} rows read...")

    df = pd.DataFrame(records)
    df = df[df["review_text"].notna() & (df["review_text"].str.strip() != "")]
    return df.reset_index(drop=True)


def save(df: pd.DataFrame, path: Path = OUTPUT_FILE) -> None:
    """Persist the DataFrame to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} reviews → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Amazon Cell Phones reviews")
    parser.add_argument("--sample", type=int, default=None,
                        help="Limit to first N rows (omit for full dataset)")
    args = parser.parse_args()

    df = download(sample=args.sample)
    save(df)
