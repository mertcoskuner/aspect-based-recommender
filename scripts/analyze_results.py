"""
Sweep result analysis and figure generation.

Reads all per-run metric files produced by the SLURM experiment sweep and
saves publication-ready figures to data/results/figures/.

Usage:
    python scripts/analyze_results.py
"""

import json
import glob
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

ROOT    = Path(__file__).parent.parent
RESULTS = ROOT / "data" / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings(
    "ignore",
    message="n_jobs value 1 overridden to 1 by setting random_state.*",
    category=UserWarning,
)

STYLE = {
    "kmeans":  dict(color="#2196F3", marker="o", linewidth=2, markersize=6),
    "hdbscan": dict(color="#FF5722", marker="s", linewidth=2, markersize=6),
    "lda":     dict(color="#4CAF50", marker="^", linewidth=2, markersize=7),
}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_clustering_metrics():
    """Return list of dicts from all clustering_metrics_k*_mcs*.json files."""
    records = []
    for path in glob.glob(str(RESULTS / "clustering_metrics_k*_mcs*.json")):
        p = Path(path)
        stem = p.stem  # e.g. clustering_metrics_k8_mcs5
        parts = stem.split("_")
        k   = int(parts[-2][1:])    # k8  → 8
        mcs = int(parts[-1][3:])    # mcs5 → 5
        with open(p) as f:
            m = json.load(f)
        m["k"] = k
        m["mcs"] = mcs
        records.append(m)
    return records


def load_lda_coherence():
    """Return list of {n_topics, coherence} dicts."""
    records = []
    for path in glob.glob(str(RESULTS / "lda_coherence_n*.json")):
        with open(path) as f:
            records.append(json.load(f))
    return sorted(records, key=lambda r: r["n_topics"])


# ── Figure 1: Silhouette vs K (K-Means sweep, mcs=5) ─────────────────────────

def plot_silhouette_vs_k(records):
    rows = sorted(
        [r for r in records if r["mcs"] == 5],
        key=lambda r: r["k"],
    )
    if not rows:
        print("  [skip] no mcs=5 records found")
        return

    ks  = [r["k"] for r in rows]
    km  = [r["kmeans_silhouette"]  for r in rows]
    hdb = [r["hdbscan_silhouette"] for r in rows]

    best_k  = ks[int(np.argmax(km))]
    best_km = max(km)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ks, km,  label="K-Means",  **STYLE["kmeans"])
    ax.plot(ks, hdb, label="HDBSCAN",  **STYLE["hdbscan"])
    ax.axvline(best_k, color="#2196F3", linestyle="--", alpha=0.5,
               label=f"Best K-Means k={best_k} ({best_km:.3f})")

    ax.set_xlabel("Number of clusters  k", fontsize=12)
    ax.set_ylabel("Silhouette coefficient", fontsize=12)
    ax.set_title("Clustering quality vs. number of clusters  (HDBSCAN min_cluster_size=5)", fontsize=12)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES / "silhouette_vs_k.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 2: Silhouette vs min_cluster_size (HDBSCAN sweep, k=8) ────────────

def plot_silhouette_vs_mcs(records):
    rows = sorted(
        [r for r in records if r["k"] == 8],
        key=lambda r: r["mcs"],
    )
    if not rows:
        print("  [skip] no k=8 records found")
        return

    mcss = [r["mcs"] for r in rows]
    km   = [r["kmeans_silhouette"]  for r in rows]
    hdb  = [r["hdbscan_silhouette"] for r in rows]
    noise = [r["hdbscan_noise_count"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    ax1.plot(mcss, km,  label="K-Means (k=8)", **STYLE["kmeans"])
    ax1.plot(mcss, hdb, label="HDBSCAN",        **STYLE["hdbscan"])
    ax1.set_ylabel("Silhouette coefficient", fontsize=11)
    ax1.set_title("HDBSCAN sensitivity to min_cluster_size  (K-Means k=8 for reference)", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.bar(mcss, noise, color="#FF5722", alpha=0.7, width=3)
    ax2.set_xlabel("HDBSCAN min_cluster_size", fontsize=11)
    ax2.set_ylabel("Noise point count", fontsize=11)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    out = FIGURES / "silhouette_vs_mcs.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 3: Best algorithm summary table ────────────────────────────────────

def plot_summary_heatmap(records):
    rows = sorted(
        [r for r in records if r["mcs"] == 5],
        key=lambda r: r["k"],
    )
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ks       = [r["k"]                  for r in rows]
    km_sil   = [r["kmeans_silhouette"]  for r in rows]
    hdb_sil  = [r["hdbscan_silhouette"] for r in rows]
    best_alg = [r["best_algorithm"]     for r in rows]

    x = np.arange(len(ks))
    w = 0.35
    bars_km  = ax.bar(x - w/2, km_sil,  w, label="K-Means",  color="#2196F3", alpha=0.85)
    bars_hdb = ax.bar(x + w/2, hdb_sil, w, label="HDBSCAN",  color="#FF5722", alpha=0.85)

    for bar, alg in zip(bars_km, best_alg):
        if alg == "kmeans":
            bar.set_edgecolor("gold")
            bar.set_linewidth(2)
    for bar, alg in zip(bars_hdb, best_alg):
        if alg == "hdbscan":
            bar.set_edgecolor("gold")
            bar.set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set_xlabel("k", fontsize=12)
    ax.set_ylabel("Silhouette coefficient", fontsize=12)
    ax.set_title("K-Means vs HDBSCAN silhouette  (gold border = best per k)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIGURES / "algorithm_comparison.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 4: LDA coherence vs n_topics ──────────────────────────────────────

def plot_lda_coherence(lda_records):
    if not lda_records:
        print("  [skip] no LDA coherence files found")
        return

    ns  = [r["n_topics"]  for r in lda_records]
    coh = [r["coherence"] for r in lda_records]

    best_idx = int(np.argmax(coh))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ns, coh, **STYLE["lda"], label="LDA Cv coherence")
    ax.scatter([ns[best_idx]], [coh[best_idx]], color="gold", s=100, zorder=5,
               label=f"Best: n={ns[best_idx]} ({coh[best_idx]:.3f})")

    ax.set_xlabel("Number of topics", fontsize=12)
    ax.set_ylabel("Cv coherence", fontsize=12)
    ax.set_title("LDA topic coherence vs. number of topics", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES / "lda_coherence_vs_ntopics.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 5: HDBSCAN cluster count vs mcs ───────────────────────────────────

def plot_hdbscan_nclusters(records):
    rows = sorted(
        [r for r in records if r["k"] == 8],
        key=lambda r: r["mcs"],
    )
    if not rows:
        return

    mcss     = [r["mcs"]                for r in rows]
    n_clust  = [r["hdbscan_n_clusters"] for r in rows]
    noise    = [r["hdbscan_noise_count"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax2 = ax.twinx()

    ax.plot(mcss, n_clust, **STYLE["hdbscan"], label="# clusters (left)")
    ax2.plot(mcss, noise, color="#9C27B0", marker="D", linewidth=2, markersize=6,
             linestyle="--", label="# noise pts (right)")

    ax.set_xlabel("HDBSCAN min_cluster_size", fontsize=12)
    ax.set_ylabel("Number of clusters", fontsize=12, color="#FF5722")
    ax2.set_ylabel("Noise point count", fontsize=12, color="#9C27B0")
    ax.set_title("HDBSCAN: cluster count and noise vs. min_cluster_size", fontsize=12)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = FIGURES / "hdbscan_clusters_vs_mcs.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 6: UMAP 2D scatter coloured by cluster ────────────────────────────

def plot_umap_scatter(feature_matrix, km_labels, hdb_labels):
    from umap import UMAP
    print("  running UMAP 2D projection (this may take ~30s)...")
    X2 = UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
              metric="cosine", random_state=42).fit_transform(feature_matrix)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # K-Means
    n_km = len(set(km_labels))
    cmap_km = plt.get_cmap("tab20", n_km)
    for c in sorted(set(km_labels)):
        mask = km_labels == c
        ax1.scatter(X2[mask, 0], X2[mask, 1], s=8, alpha=0.6,
                    color=cmap_km(c), label=f"C{c}")
    ax1.set_title(f"K-Means  (k={n_km})", fontsize=12)
    ax1.set_xlabel("UMAP-1"); ax1.set_ylabel("UMAP-2")
    ax1.axis("off")

    # HDBSCAN
    n_hdb = len(set(hdb_labels) - {-1})
    cmap_hdb = plt.get_cmap("tab20", n_hdb)
    noise_mask = hdb_labels == -1
    ax2.scatter(X2[noise_mask, 0], X2[noise_mask, 1], s=5, alpha=0.2,
                color="lightgrey", label="noise")
    label_map = {c: i for i, c in enumerate(sorted(set(hdb_labels) - {-1}))}
    for c in sorted(set(hdb_labels) - {-1}):
        mask = hdb_labels == c
        ax2.scatter(X2[mask, 0], X2[mask, 1], s=8, alpha=0.7,
                    color=cmap_hdb(label_map[c]))
    ax2.set_title(f"HDBSCAN  ({n_hdb} clusters, "
                  f"{noise_mask.sum()} noise = {noise_mask.mean()*100:.1f}%)", fontsize=12)
    ax2.set_xlabel("UMAP-1"); ax2.set_ylabel("UMAP-2")
    ax2.axis("off")

    fig.suptitle("UMAP 2D projection of product feature vectors", fontsize=13, y=1.01)
    fig.tight_layout()
    out = FIGURES / "umap_scatter.pdf"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 7: K-Means cluster size distribution ───────────────────────────────

def plot_cluster_sizes(km_labels):
    from collections import Counter
    counts = Counter(km_labels)
    ks = sorted(counts.keys())
    sizes = [counts[c] for c in ks]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([f"C{c}" for c in ks], sizes, color="#2196F3", alpha=0.85, edgecolor="white")
    for bar, s in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(s), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Number of products", fontsize=12)
    ax.set_title(f"K-Means cluster size distribution  (k={len(ks)})", fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIGURES / "cluster_sizes_kmeans.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 8: Top-20 aspects by TF-IDF score ─────────────────────────────────

def plot_top_aspects(aspect_profiles):
    import math
    from collections import Counter
    n_products = len(aspect_profiles)
    doc_freq: Counter = Counter()
    term_counts: Counter = Counter()
    for profile in aspect_profiles.values():
        doc_freq.update(profile.keys())
        for asp, cnts in profile.items():
            term_counts[asp] += cnts["positive"] + cnts["negative"] + cnts["neutral"]

    idf = {a: math.log(n_products / df)
           for a, df in doc_freq.items()
           if df >= 5 and df / n_products <= 0.80}
    tfidf = {a: term_counts[a] * idf[a] for a in idf}
    top = sorted(tfidf, key=tfidf.get, reverse=True)[:20]
    scores = [tfidf[a] for a in top]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(top))
    ax.barh(y, scores, color="#4CAF50", alpha=0.85, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(top, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("TF-IDF score", fontsize=12)
    ax.set_title("Top-20 aspect terms by TF-IDF weight", fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    out = FIGURES / "top_aspects_tfidf.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Figure 9: Reviews-per-product histogram ───────────────────────────────────

def plot_review_distribution(reviews_csv):
    import pandas as pd
    df = pd.read_csv(reviews_csv)
    counts = df.groupby("product_id").size()

    fig, ax = plt.subplots(figsize=(8, 4))
    max_count = int(counts.max())
    fixed = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 50]
    bins = sorted(set(fixed + [max_count + 1]))
    ax.hist(counts, bins=bins, color="#9C27B0", alpha=0.80, edgecolor="white", log=True)
    ax.axvline(2, color="#F44336", linestyle="--", linewidth=2,
               label="min_reviews filter (≥2)")
    ax.set_xlabel("Reviews per product", fontsize=12)
    ax.set_ylabel("Number of products (log scale)", fontsize=12)
    ax.set_title("Review count distribution per product", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIGURES / "review_distribution.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


# ── Hierarchical pipeline figures ─────────────────────────────────────────────

def load_hierarchical_results():
    """Load hierarchical pipeline artefacts if they exist."""
    hier_dir = RESULTS / "hierarchical_aspect_clustering"
    meta_path = hier_dir / "hierarchical_meta.json"
    aspect_map_path = hier_dir / "aspect_to_cluster.json"
    feature_path = ROOT / "data" / "processed" / "aspect_cluster_feature_matrix.npy"
    product_ids_path = feature_path.with_suffix(".json")
    product_labels_path = RESULTS / "hierarchical_product_labels.npy"

    required = [meta_path, aspect_map_path, feature_path, product_ids_path, product_labels_path]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("\n=== Hierarchical pipeline ===")
        print("  [skip] missing artefacts:")
        for p in missing:
            print(f"    {p.relative_to(ROOT)}")
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(aspect_map_path, "r", encoding="utf-8") as f:
        aspect_to_cluster = json.load(f)
    with open(product_ids_path, "r", encoding="utf-8") as f:
        product_ids = json.load(f)

    return {
        "meta": meta,
        "aspect_to_cluster": aspect_to_cluster,
        "feature_matrix": np.load(feature_path),
        "product_ids": product_ids,
        "product_labels": np.load(product_labels_path),
    }


def plot_hierarchical_aspect_cluster_sizes(hier):
    from collections import Counter

    counts = Counter(hier["aspect_to_cluster"].values())
    cluster_ids = sorted(counts, key=lambda cid: int(cid))
    sizes = [counts[cid] for cid in cluster_ids]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([str(cid) for cid in cluster_ids], sizes, color="#607D8B", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Aspect cluster", fontsize=12)
    ax.set_ylabel("Number of raw aspects", fontsize=12)
    ax.set_title("Hierarchical aspect-cluster size distribution", fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIGURES / "hierarchical_aspect_cluster_sizes.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


def plot_hierarchical_product_cluster_sizes(hier):
    from collections import Counter

    counts = Counter(hier["product_labels"])
    cluster_ids = sorted(counts)
    sizes = [counts[cid] for cid in cluster_ids]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([f"C{cid}" for cid in cluster_ids], sizes, color="#795548", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Product cluster", fontsize=12)
    ax.set_ylabel("Number of products", fontsize=12)
    ax.set_title("Hierarchical pipeline product-cluster size distribution", fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = FIGURES / "hierarchical_product_cluster_sizes.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


def plot_hierarchical_feature_umap(hier):
    from umap import UMAP

    print("  running hierarchical UMAP 2D projection...")
    X = hier["feature_matrix"]
    labels = hier["product_labels"]
    X2 = UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
              metric="cosine", random_state=42).fit_transform(X)

    fig, ax = plt.subplots(figsize=(7, 5))
    cluster_ids = sorted(set(labels))
    cmap = plt.get_cmap("tab20", len(cluster_ids))
    for i, cid in enumerate(cluster_ids):
        mask = labels == cid
        ax.scatter(X2[mask, 0], X2[mask, 1], s=8, alpha=0.65,
                   color=cmap(i), label=f"C{cid}")
    ax.set_title("UMAP projection of hierarchical aspect-cluster features", fontsize=12)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.axis("off")
    fig.tight_layout()
    out = FIGURES / "hierarchical_umap_scatter.pdf"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out.name}")


def plot_hierarchical_top_aspects(hier, top_n=30):
    from collections import defaultdict

    grouped = defaultdict(list)
    for aspect, cid in hier["aspect_to_cluster"].items():
        grouped[int(cid)].append(aspect)

    rows = []
    for cid, aspects in grouped.items():
        rows.append((cid, len(aspects), ", ".join(sorted(aspects)[:5])))
    rows = sorted(rows, key=lambda r: r[1], reverse=True)[:top_n]

    labels = [f"C{cid}: {examples}" for cid, _, examples in rows]
    sizes = [size for _, size, _ in rows]

    fig, ax = plt.subplots(figsize=(11, max(5, len(rows) * 0.28)))
    y = np.arange(len(rows))
    ax.barh(y, sizes, color="#009688", alpha=0.85, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Number of raw aspects", fontsize=12)
    ax.set_title("Largest hierarchical aspect clusters with example terms", fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    out = FIGURES / "hierarchical_top_aspect_clusters.pdf"
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  saved: {out.name}")


def print_hierarchical_summary(hier):
    meta = hier["meta"]
    aspect_clusters = set(hier["aspect_to_cluster"].values())
    product_clusters = set(hier["product_labels"])

    print("\n=== Hierarchical pipeline summary ===")
    print(f"Aspect clustering best_k:        {meta.get('best_k')}")
    print(f"Aspect clustering silhouette:    {meta.get('best_silhouette')}")
    print(f"Raw aspects clustered:           {len(hier['aspect_to_cluster'])}")
    print(f"Aspect clusters:                 {len(aspect_clusters)}")
    print(f"Aspect-cluster feature matrix:   {hier['feature_matrix'].shape}")
    print(f"Product clusters:                {len(product_clusters)}")


def analyze_hierarchical_results():
    hier = load_hierarchical_results()
    if hier is None:
        return

    print("\nGenerating hierarchical pipeline figures...")
    plot_hierarchical_aspect_cluster_sizes(hier)
    plot_hierarchical_product_cluster_sizes(hier)
    plot_hierarchical_feature_umap(hier)
    plot_hierarchical_top_aspects(hier)
    print_hierarchical_summary(hier)


# ── Console summary ───────────────────────────────────────────────────────────

def print_summary(records, lda_records):
    print("\n=== K-Means sweep (mcs=5) ===")
    rows = sorted([r for r in records if r["mcs"] == 5], key=lambda r: r["k"])
    print(f"{'k':>4}  {'KM sil':>8}  {'HDB sil':>8}  {'Best':>8}  {'HDB clusters':>13}  {'Noise':>6}")
    for r in rows:
        print(f"{r['k']:>4}  {r['kmeans_silhouette']:>8.4f}  {r['hdbscan_silhouette']:>8.4f}"
              f"  {r['best_algorithm']:>8}  {r['hdbscan_n_clusters']:>13}  {r['hdbscan_noise_count']:>6}")

    print("\n=== HDBSCAN sweep (k=8) ===")
    rows = sorted([r for r in records if r["k"] == 8], key=lambda r: r["mcs"])
    print(f"{'mcs':>5}  {'KM sil':>8}  {'HDB sil':>8}  {'HDB clusters':>13}  {'Noise':>6}")
    for r in rows:
        print(f"{r['mcs']:>5}  {r['kmeans_silhouette']:>8.4f}  {r['hdbscan_silhouette']:>8.4f}"
              f"  {r['hdbscan_n_clusters']:>13}  {r['hdbscan_noise_count']:>6}")

    if lda_records:
        print("\n=== LDA coherence sweep ===")
        print(f"{'n_topics':>9}  {'coherence':>10}")
        for r in lda_records:
            print(f"{r['n_topics']:>9}  {r['coherence']:>10.4f}")

    # Overall best
    all_km = [(r["k"], r["kmeans_silhouette"]) for r in records]
    best_k, best_sil = max(all_km, key=lambda x: x[1])
    print(f"\nBest K-Means: k={best_k}, silhouette={best_sil:.4f}")

    hdb_rows = [r for r in records if r["hdbscan_n_clusters"] >= 2]
    if hdb_rows:
        best_hdb = max(hdb_rows, key=lambda r: r["hdbscan_silhouette"])
        print(f"Best HDBSCAN: k={best_hdb['k']}, mcs={best_hdb['mcs']}, "
              f"silhouette={best_hdb['hdbscan_silhouette']:.4f}, "
              f"clusters={best_hdb['hdbscan_n_clusters']}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json, sys
    sys.path.insert(0, str(ROOT))
    from src.features.feature_builder import load as load_features
    from config import FEATURE_MATRIX, KMEANS_LABELS, HDBSCAN_LABELS, DATA_PROCESSED

    print("Loading results...")
    records     = load_clustering_metrics()
    lda_records = load_lda_coherence()
    print(f"  {len(records)} clustering runs, {len(lda_records)} LDA coherence runs")

    feature_matrix, product_ids = load_features(FEATURE_MATRIX)
    km_labels  = np.load(KMEANS_LABELS)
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
