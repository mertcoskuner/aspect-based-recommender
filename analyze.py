"""Analysis runner: regenerate the sweep figures and print the result summary."""

import json

import numpy as np

from src.features.feature_builder import load as load_features
from src.params.pipeline_params import (
    DATA_PROCESSED,
    FEATURE_MATRIX,
    HDBSCAN_LABELS,
    KMEANS_LABELS,
)
from src.utils.plot_helper import (
    FIGURES,
    analyze_hierarchical_results,
    load_clustering_metrics,
    load_lda_coherence,
    plot_cluster_sizes,
    plot_hdbscan_nclusters,
    plot_lda_coherence,
    plot_review_distribution,
    plot_silhouette_vs_k,
    plot_silhouette_vs_mcs,
    plot_summary_heatmap,
    plot_top_aspects,
    plot_umap_scatter,
    print_summary,
)


def run_analysis(args) -> None:
    """Write every sweep figure under ``results/figures`` and print the summary."""
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    records = load_clustering_metrics()
    lda_records = load_lda_coherence()
    print(f"  {len(records)} clustering runs, {len(lda_records)} LDA coherence runs")

    feature_matrix, product_ids = load_features(FEATURE_MATRIX)
    km_labels = np.load(KMEANS_LABELS)
    hdb_labels = np.load(HDBSCAN_LABELS)
    with open(DATA_PROCESSED / "aspect_profiles.json") as f:
        aspect_profiles = json.load(f)
    reviews_csv = DATA_PROCESSED / "reviews_processed.csv"
    print(f"  feature matrix: {feature_matrix.shape}")

    print("\nGenerating figures...")
    plot_silhouette_vs_k(records)
    plot_silhouette_vs_mcs(records)
    plot_summary_heatmap(records)
    plot_lda_coherence(lda_records)
    plot_hdbscan_nclusters(records)
    plot_umap_scatter(feature_matrix, km_labels, hdb_labels)
    plot_cluster_sizes(km_labels)
    plot_top_aspects(aspect_profiles)
    plot_review_distribution(reviews_csv)
    analyze_hierarchical_results()

    print_summary(records, lda_records)
    print(f"\nAll figures saved to: {FIGURES}")
