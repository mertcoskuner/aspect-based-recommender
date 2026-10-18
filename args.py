"""Command-line options of the review-mining pipeline."""

import argparse

from src.params.pipeline_params import (
    DATA_PROCESSED,
    HDBSCAN_MIN_CLUSTER_SIZE,
    KMEANS_K,
    LDA_N_TOPICS,
    TOP_N_RECOMMENDATIONS,
)


def args_parser():
    parser = argparse.ArgumentParser(
        description="Aspect-Sentiment Review Mining and Recommendation Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["pipeline", "analyze"],
        default="pipeline",
        help="Run the pipeline or regenerate the sweep figures.",
    )
    parser.add_argument(
        "--dataset",
        default=str(DATA_PROCESSED / "reviews_processed.csv"),
        help="Path to raw reviews CSV (default: processed CSV)",
    )
    parser.add_argument(
        "--start-stage",
        type=int,
        default=1,
        choices=range(1, 8),
        metavar="N",
        help="Start from stage N (1-7). "
        "Stages before N must have already produced their outputs.",
    )
    parser.add_argument(
        "--end-stage",
        type=int,
        default=7,
        choices=range(1, 8),
        metavar="N",
        help="Stop after stage N (default: 7 = run all).",
    )
    parser.add_argument(
        "--query", help="Product ID to get recommendations for (stage 7)"
    )
    parser.add_argument(
        "--topic-model", choices=["lda", "bertopic", "both"], default="both"
    )
    parser.add_argument(
        "--pipeline",
        choices=["standard", "hierarchical"],
        default="standard",
        help="Pipeline variant to run (default: standard)",
    )
    parser.add_argument(
        "--kmeans-k",
        type=int,
        default=None,
        help=f"Override KMEANS_K (config default: {KMEANS_K})",
    )
    parser.add_argument(
        "--hdbscan-min",
        type=int,
        default=None,
        help=f"Override HDBSCAN_MIN_CLUSTER_SIZE (config default: {HDBSCAN_MIN_CLUSTER_SIZE})",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help=f"Override TOP_N_RECOMMENDATIONS (config default: {TOP_N_RECOMMENDATIONS})",
    )
    parser.add_argument(
        "--lda-n-topics",
        type=int,
        default=None,
        help=f"Override LDA_N_TOPICS (config default: {LDA_N_TOPICS})",
    )
    return parser.parse_args()
