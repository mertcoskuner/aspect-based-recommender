"""
End-to-end pipeline runner.

Usage (full pipeline):
    python main.py --dataset data/raw/cell_phones_reviews.csv

Usage (skip already-computed stages 1-4):
    python main.py --start-stage 5

Usage (single-product recommendation demo):
    python main.py --start-stage 7 --query B09XYZ123

Usage (topic model selection):
    python main.py --dataset data/raw/cell_phones_reviews.csv --topic-model lda

Usage (LDA n_topics coherence sweep, stops after stage 4):
    python main.py --start-stage 4 --end-stage 4 --topic-model lda --lda-n-topics 50
"""
import argparse
import json
import numpy as np
import pandas as pd

from config import (
    DATA_PROCESSED, DATA_RESULTS,
    ABSA_MODEL_NAME,
    LDA_N_TOPICS, BERTOPIC_MIN_TOPIC_SIZE,
    KMEANS_K, HDBSCAN_MIN_CLUSTER_SIZE,
    TOP_N_RECOMMENDATIONS,
    MIN_REVIEWS_PER_PRODUCT,
    TOPIC_WEIGHT, ASPECT_WEIGHT, RATING_WEIGHT,
    FEATURE_MATRIX, CLUSTERING_METRICS, KMEANS_LABELS, HDBSCAN_LABELS,
    HIERARCHICAL_SBERT_MODEL, HIERARCHICAL_LINKAGE_METHOD,
    HIERARCHICAL_DISTANCE_METRIC, HIERARCHICAL_MIN_CLUSTERS,
    HIERARCHICAL_MAX_CLUSTERS, HIERARCHICAL_RATING_WEIGHT,
)
from src.features.feature_builder import build as build_features, save as save_features, load as load_features
from src.clustering.clustering import compare_and_save
from src.recommendation.recommender import recommend, recommend_global


def parse_args():
    parser = argparse.ArgumentParser(description="Aspect-Sentiment Review Mining and Recommendation Pipeline")
    parser.add_argument("--dataset", default=str(DATA_PROCESSED / "reviews_processed.csv"),
                        help="Path to raw reviews CSV (default: processed CSV)")
    parser.add_argument("--start-stage", type=int, default=1, choices=range(1, 8),
                        metavar="N", help="Start from stage N (1-7). "
                        "Stages before N must have already produced their outputs.")
    parser.add_argument("--end-stage", type=int, default=7, choices=range(1, 8),
                        metavar="N", help="Stop after stage N (default: 7 = run all).")
    parser.add_argument("--query", help="Product ID to get recommendations for (stage 7)")
    parser.add_argument("--topic-model", choices=["lda", "bertopic", "both"], default="both")
    parser.add_argument("--pipeline", choices=["standard", "hierarchical"], default="standard",
                        help="Pipeline variant to run (default: standard)")
    # Config overrides (sweep experiments)
    parser.add_argument("--kmeans-k",    type=int, default=None,
                        help=f"Override KMEANS_K (config default: {KMEANS_K})")
    parser.add_argument("--hdbscan-min", type=int, default=None,
                        help=f"Override HDBSCAN_MIN_CLUSTER_SIZE (config default: {HDBSCAN_MIN_CLUSTER_SIZE})")
    parser.add_argument("--top-n",       type=int, default=None,
                        help=f"Override TOP_N_RECOMMENDATIONS (config default: {TOP_N_RECOMMENDATIONS})")
    parser.add_argument("--lda-n-topics", type=int, default=None,
                        help=f"Override LDA_N_TOPICS (config default: {LDA_N_TOPICS})")
    return parser.parse_args()


def run(args):
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    DATA_RESULTS.mkdir(parents=True, exist_ok=True)

    if args.pipeline == "hierarchical":
        return _run_hierarchical(args)

    # ── Standard pipeline below ─────────────────────────────────────────────
    # Apply CLI overrides on top of config defaults
    kmeans_k      = args.kmeans_k      if args.kmeans_k      else KMEANS_K
    hdbscan_min   = args.hdbscan_min   if args.hdbscan_min   else HDBSCAN_MIN_CLUSTER_SIZE
    top_n         = args.top_n         if args.top_n         else TOP_N_RECOMMENDATIONS
    lda_n_topics  = args.lda_n_topics  if args.lda_n_topics  else LDA_N_TOPICS

    start = args.start_stage
    end   = args.end_stage
    df = None
    aspect_profiles = None
    topic_dist = None
    feature_matrix = None
    product_ids = None
    cluster_labels = None

    # ── Stage 1: Load data ──────────────────────────────────────────────────
    if start <= 1 <= end:
        print("[1/7] Loading dataset...")
        from src.preprocessing.text_processor import preprocess
        raw_df = pd.read_csv(args.dataset)
        df = preprocess(raw_df)
        save_df = df.copy()
        save_df["tokens"] = df["tokens"].apply(lambda t: " ".join(t))
        save_df.to_csv(DATA_PROCESSED / "reviews_processed.csv", index=False)
    else:
        print(f"[1/7] Skipped (start-stage={start})")

    # ── Stage 2: Preprocessing (already merged into stage 1) ───────────────
    if start <= 2 <= end:
        print("[2/7] Preprocessing complete (merged with stage 1).")
    else:
        print(f"[2/7] Skipped (start-stage={start})")

    # ── Stage 3: ABSA ───────────────────────────────────────────────────────
    if start <= 3 <= end:
        print("[3/7] Running ABSA (InstructABSA)...")
        from src.absa.instruct_absa import load_model, extract_tuples_batch, aggregate_by_product
        if df is None:
            df = pd.read_csv(DATA_PROCESSED / "reviews_processed.csv")
            df["tokens"] = df["tokens"].fillna("").apply(str.split)
        model, tokenizer = load_model(ABSA_MODEL_NAME)
        df["absa_tuples"] = extract_tuples_batch(df["clean_text"].tolist(), model, tokenizer)
        aspect_profiles = aggregate_by_product(df)
        with open(DATA_PROCESSED / "aspect_profiles.json", "w") as f:
            json.dump(aspect_profiles, f)
    else:
        print(f"[3/7] Skipped — loading aspect_profiles.json from disk")
        with open(DATA_PROCESSED / "aspect_profiles.json") as f:
            aspect_profiles = json.load(f)

    if end < 4:
        print("\nPipeline complete.")
        return

    # ── Stage 4: Topic modeling ─────────────────────────────────────────────
    if start <= 4 <= end:
        print("[4/7] Topic modeling...")
        from src.topic_modeling.lda_model import (build_corpus, train as lda_train,
            get_topic_distributions as lda_distributions, evaluate_coherence as lda_coherence)
        from src.topic_modeling.bertopic_model import (train as bertopic_train,
            get_topic_distributions as bertopic_distributions, evaluate_coherence as bertopic_coherence)

        if df is None:
            df = pd.read_csv(DATA_PROCESSED / "reviews_processed.csv")
            df["tokens"] = df["tokens"].fillna("").apply(str.split)

        texts       = df["clean_text"].fillna("").tolist()
        token_lists = df["tokens"].tolist()

        if args.topic_model in ("lda", "both"):
            corpus, vectorizer = build_corpus(token_lists)
            lda_model = lda_train(corpus, vectorizer, lda_n_topics)
            topic_dist = lda_distributions(lda_model, corpus)
            coh = lda_coherence(lda_model, token_lists, vectorizer)
            print(f"  LDA coherence (n_topics={lda_n_topics}): {coh:.4f}")
            # Save per-run coherence for LDA n_topics sweep analysis
            DATA_RESULTS.mkdir(parents=True, exist_ok=True)
            with open(DATA_RESULTS / f"lda_coherence_n{lda_n_topics}.json", "w") as f:
                json.dump({"n_topics": lda_n_topics, "coherence": round(coh, 6)}, f)

        if args.topic_model in ("bertopic", "both"):
            bt_model, _ = bertopic_train(texts, BERTOPIC_MIN_TOPIC_SIZE)
            topic_dist   = bertopic_distributions(bt_model, texts)
            print(f"  BERTopic coherence: {bertopic_coherence(bt_model, texts):.4f}")
        if topic_dist is not None:
            np.save(DATA_RESULTS / "topic_dist_final.npy", topic_dist)
    else:
        print(f"[4/7] Skipped — loading topic_dist_final.npy from disk")
        topic_dist = np.load(DATA_RESULTS / "topic_dist_final.npy")

    if end < 5:
        print("\nPipeline complete.")
        return

    # ── Stage 5: Feature vectors ─────────────────────────────────────────────
    if start <= 5 <= end:
        print("[5/7] Building feature vectors...")
        if df is None:
            df = pd.read_csv(DATA_PROCESSED / "reviews_processed.csv")
        avg_ratings = df.groupby("product_id")["rating"].mean().to_dict()
        feature_matrix, product_ids = build_features(
            topic_dist, aspect_profiles, avg_ratings,
            product_ids_per_review=df["product_id"].tolist(),
            min_reviews=MIN_REVIEWS_PER_PRODUCT,
            topic_weight=TOPIC_WEIGHT,
            aspect_weight=ASPECT_WEIGHT,
            rating_weight=RATING_WEIGHT,
        )
        save_features(feature_matrix, product_ids, FEATURE_MATRIX)
        print(f"  Feature matrix: {feature_matrix.shape}")
    else:
        print(f"[5/7] Skipped — loading feature_matrix.npy from disk")
        feature_matrix, product_ids = load_features(FEATURE_MATRIX)

    if end < 6:
        print("\nPipeline complete.")
        return

    # ── Stage 6: Clustering ──────────────────────────────────────────────────
    if start <= 6 <= end:
        print(f"[6/7] Clustering  (kmeans_k={kmeans_k}, hdbscan_min={hdbscan_min})...")
        # Per-run metrics file so sweeps don't overwrite each other
        metrics_path = DATA_RESULTS / f"clustering_metrics_k{kmeans_k}_mcs{hdbscan_min}.json"
        cluster_labels, km_labels, hdb_labels, metrics = compare_and_save(
            feature_matrix, kmeans_k, hdbscan_min, metrics_path
        )
        # Overwrite the canonical files only when using config defaults
        if kmeans_k == KMEANS_K and hdbscan_min == HDBSCAN_MIN_CLUSTER_SIZE:
            import shutil
            shutil.copy(metrics_path, CLUSTERING_METRICS)
            np.save(KMEANS_LABELS,  km_labels)
            np.save(HDBSCAN_LABELS, hdb_labels)
        print(f"  K-Means  silhouette : {metrics['kmeans_silhouette']:.4f}"
              f"  ({metrics['kmeans_n_clusters']} clusters)")
        print(f"  HDBSCAN  silhouette : {metrics['hdbscan_silhouette']:.4f}"
              f"  ({metrics['hdbscan_n_clusters']} clusters,"
              f"  {metrics['hdbscan_noise_count']} noise)")
        print(f"  Best algorithm: {metrics['best_algorithm'].upper()}")
    else:
        print(f"[6/7] Skipped — loading cluster labels from disk")
        cluster_labels = np.load(KMEANS_LABELS)

    if end < 7:
        print("\nPipeline complete.")
        return

    # ── Stage 7: Recommendation ──────────────────────────────────────────────
    print("[7/7] Recommendation...")
    if args.query:
        recs        = recommend(args.query, feature_matrix, cluster_labels, product_ids, top_n)
        recs_global = recommend_global(args.query, feature_matrix, product_ids, top_n)
        print(f"  Top {top_n} cluster-constrained recommendations for '{args.query}':")
        for i, pid in enumerate(recs, 1):
            print(f"    {i}. {pid}")
        print(f"  Top {top_n} global baseline recommendations for '{args.query}':")
        for i, pid in enumerate(recs_global, 1):
            print(f"    {i}. {pid}")
    else:
        rich = [pid for pid in product_ids if len(aspect_profiles.get(pid, {})) >= 3]
        if rich:
            demo = rich[0]
            recs        = recommend(demo, feature_matrix, cluster_labels, product_ids, top_n)
            recs_global = recommend_global(demo, feature_matrix, product_ids, top_n)
            print(f"  Demo query '{demo}': {recs}")
            print(f"  Global baseline:     {recs_global}")

    print("\nPipeline complete.")


def _run_hierarchical(args):
    """
    Alternative pipeline: ABSA -> Hierarchical Aspect Clustering ->
    Aspect-Cluster Sentiment Features -> Recommendation.
    """
    top_n = args.top_n if args.top_n else TOP_N_RECOMMENDATIONS
    start = args.start_stage
    end   = args.end_stage
    df = None
    aspect_profiles = None

    # ── Stage 1: Load data ──────────────────────────────────────────────────
    if start <= 1 <= end:
        print("[1/7] Loading dataset...")
        from src.preprocessing.text_processor import preprocess
        raw_df = pd.read_csv(args.dataset)
        df = preprocess(raw_df)
        save_df = df.copy()
        save_df["tokens"] = df["tokens"].apply(lambda t: " ".join(t))
        save_df.to_csv(DATA_PROCESSED / "reviews_processed.csv", index=False)
    else:
        print(f"[1/7] Skipped (start-stage={start})")

    # ── Stage 2: Preprocessing (merged into stage 1) ────────────────────────
    if start <= 2 <= end:
        print("[2/7] Preprocessing complete (merged with stage 1).")
    else:
        print(f"[2/7] Skipped (start-stage={start})")

    # ── Stage 3: ABSA ───────────────────────────────────────────────────────
    if start <= 3 <= end:
        print("[3/7] Running ABSA (InstructABSA)...")
        from src.absa.instruct_absa import load_model, extract_tuples_batch, aggregate_by_product
        if df is None:
            df = pd.read_csv(DATA_PROCESSED / "reviews_processed.csv")
            df["tokens"] = df["tokens"].fillna("").apply(str.split)
        model, tokenizer = load_model(ABSA_MODEL_NAME)
        df["absa_tuples"] = extract_tuples_batch(df["clean_text"].tolist(), model, tokenizer)
        aspect_profiles = aggregate_by_product(df)
        # Persist raw aspect profiles for later stages
        import json as _json
        with open(DATA_PROCESSED / "aspect_profiles.json", "w") as f:
            _json.dump(aspect_profiles, f)
    else:
        print(f"[3/7] Skipped — loading aspect_profiles.json from disk")
        import json as _json
        with open(DATA_PROCESSED / "aspect_profiles.json") as f:
            aspect_profiles = _json.load(f)

    if end < 4:
        print("\nHierarchical pipeline complete.")
        return

    # ── Stage 4: Hierarchical Aspect Clustering ─────────────────────────────
    if start <= 4 <= end:
        print("[4/7] Hierarchical aspect clustering...")
        from src.clustering.aspect_hierarchical import (
            embed_aspects, hierarchical_linkage, find_optimal_cut,
            cut_dendrogram, map_aspects_to_clusters,
            save_aspect_clustering,
        )

        unique_aspects = sorted({a for prof in aspect_profiles.values() for a in prof})
        print(f"  Unique aspects: {len(unique_aspects)}")

        embeddings = embed_aspects(unique_aspects, model_name=HIERARCHICAL_SBERT_MODEL)
        Z = hierarchical_linkage(
            embeddings, method=HIERARCHICAL_LINKAGE_METHOD, metric=HIERARCHICAL_DISTANCE_METRIC
        )
        best_k, best_sil = find_optimal_cut(
            Z, embeddings,
            min_clusters=HIERARCHICAL_MIN_CLUSTERS,
            max_clusters=HIERARCHICAL_MAX_CLUSTERS,
            metric=HIERARCHICAL_DISTANCE_METRIC,
        )
        labels = cut_dendrogram(Z, n_clusters=best_k)
        aspect_to_cluster = map_aspects_to_clusters(unique_aspects, labels)

        save_aspect_clustering(
            aspect_to_cluster, Z, best_k, best_sil,
            out_dir=DATA_RESULTS / "hierarchical_aspect_clustering",
        )
        print(f"  Best k={best_k}, silhouette={best_sil:.4f}")
    else:
        print(f"[4/7] Skipped — loading aspect clustering from disk")
        from src.clustering.aspect_hierarchical import load_aspect_clustering
        aspect_to_cluster, _, _ = load_aspect_clustering(
            DATA_RESULTS / "hierarchical_aspect_clustering"
        )
        best_k = max(aspect_to_cluster.values())

    if end < 5:
        print("\nHierarchical pipeline complete.")
        return

    # ── Stage 5: Aspect-Cluster Sentiment Feature Vectors ───────────────────
    if start <= 5 <= end:
        print("[5/7] Building aspect-cluster sentiment feature vectors...")
        if df is None:
            df = pd.read_csv(DATA_PROCESSED / "reviews_processed.csv")
        avg_ratings = df.groupby("product_id")["rating"].mean().to_dict()

        from src.features.aspect_cluster_features import (
            build_aspect_cluster_features, save_aspect_cluster_features,
        )
        feature_matrix, product_ids = build_aspect_cluster_features(
            aspect_profiles, aspect_to_cluster,
            avg_ratings=avg_ratings,
            with_rating=True,
            rating_weight=HIERARCHICAL_RATING_WEIGHT,
        )
        save_aspect_cluster_features(
            feature_matrix, product_ids,
            path=DATA_PROCESSED / "aspect_cluster_feature_matrix.npy",
        )
        print(f"  Feature matrix: {feature_matrix.shape}")
    else:
        print(f"[5/7] Skipped — loading aspect-cluster feature matrix from disk")
        from src.features.aspect_cluster_features import load_aspect_cluster_features
        feature_matrix, product_ids = load_aspect_cluster_features(
            DATA_PROCESSED / "aspect_cluster_feature_matrix.npy"
        )

    if end < 6:
        print("\nHierarchical pipeline complete.")
        return

    # ── Stage 6: Optional product-level clustering on aspect-cluster features ─
    if start <= 6 <= end:
        print("[6/7] Product-level clustering on aspect-cluster features...")
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        # Simple K-Means on the aspect-cluster feature matrix
        k = HIERARCHICAL_MAX_CLUSTERS  # heuristic; could be tuned
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = km.fit_predict(feature_matrix)
        sil = silhouette_score(feature_matrix, cluster_labels, sample_size=min(len(feature_matrix), 5000))
        np.save(DATA_RESULTS / "hierarchical_product_labels.npy", cluster_labels)
        print(f"  K-Means silhouette: {sil:.4f} ({k} clusters)")
    else:
        print(f"[6/7] Skipped — loading product cluster labels from disk")
        cluster_labels = np.load(DATA_RESULTS / "hierarchical_product_labels.npy")

    if end < 7:
        print("\nHierarchical pipeline complete.")
        return

    # ── Stage 7: Recommendation ─────────────────────────────────────────────
    print("[7/7] Recommendation (aspect-cluster sentiment similarity)...")
    from src.recommendation.aspect_cluster_recommender import (
        recommend_aspect_clusters, recommend_aspect_clusters_global,
    )
    if args.query:
        recs = recommend_aspect_clusters(
            args.query, feature_matrix, product_ids, top_n, cluster_labels=cluster_labels
        )
        recs_global = recommend_aspect_clusters_global(
            args.query, feature_matrix, product_ids, top_n
        )
        print(f"  Top {top_n} cluster-constrained recommendations for '{args.query}':")
        for i, pid in enumerate(recs, 1):
            print(f"    {i}. {pid}")
        print(f"  Top {top_n} global baseline recommendations for '{args.query}':")
        for i, pid in enumerate(recs_global, 1):
            print(f"    {i}. {pid}")
    else:
        rich = [pid for pid in product_ids if len(aspect_profiles.get(pid, {})) >= 3]
        if rich:
            demo = rich[0]
            recs = recommend_aspect_clusters(
                demo, feature_matrix, product_ids, top_n, cluster_labels=cluster_labels
            )
            recs_global = recommend_aspect_clusters_global(
                demo, feature_matrix, product_ids, top_n
            )
            print(f"  Demo query '{demo}': {recs}")
            print(f"  Global baseline:     {recs_global}")

    print("\nHierarchical pipeline complete.")


if __name__ == "__main__":
    run(parse_args())
