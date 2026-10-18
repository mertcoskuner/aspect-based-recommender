# Aspect-Sentiment Review Recommender

Content-based product recommendation from Amazon reviews using instruction-tuned ABSA, LDA/BERTopic topic modeling, and hierarchical meta-aspect clustering.

![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

This project mines Amazon product reviews to build a per-product opinion profile and recommends similar products from review text alone, without any user interaction history. It combines aspect-based sentiment analysis, topic modeling, feature fusion, and clustering, and reports the clustering quality from a systematic hyperparameter sweep.

<p align="center">
  <img src="results/figures/hierarchical_dendrogram.png" alt="Hierarchical clustering dendrogram of SBERT aspect embeddings" width="80%">
</p>
<p align="center"><em>Ward-linkage dendrogram over 4,865 SBERT-embedded aspect terms; the silhouette-selected cut yields 15 meta-aspects.</em></p>

## Headline results

| Stage | Method | Metric | Value |
| --- | --- | --- | --- |
| Product clustering | K-Means (k=8) | Silhouette | 0.306 |
| Product clustering | HDBSCAN (min_cluster_size=5) | Silhouette | **0.611** (53 clusters, 250/825 noise) |
| Topic model | LDA (n_topics=200) | c_v coherence | 0.475 |
| Topic model | BERTopic (136 topics) | c_v coherence | 0.386 |
| Meta-aspect clustering | Ward (k=15) | Silhouette | 0.022 (weak, see discussion) |

<p align="center">
  <img src="results/figures/umap_scatter.png" alt="UMAP projection of product feature vectors colored by cluster" width="48%">
  <img src="results/figures/silhouette_vs_k.png" alt="Silhouette score versus number of K-Means clusters" width="48%">
</p>

<p align="center">
  <img src="results/figures/lda_coherence_vs_ntopics.png" alt="LDA c_v coherence versus number of topics" width="48%">
  <img src="results/figures/algorithm_comparison.png" alt="K-Means versus HDBSCAN silhouette comparison" width="48%">
</p>

HDBSCAN reaches a much higher silhouette than K-Means, but the comparison is not apples-to-apples: HDBSCAN's score is computed only over the points it assigns to clusters, excluding the 250 reviews it labels as noise, whereas the K-Means score covers all 825 products. As an honest robustness check, `results/fair_silhouette.json` re-scores K-Means both on the full data and on HDBSCAN's non-noise subset across k = 2..30. On that same non-noise subset K-Means climbs from 0.32 (k=8) to about 0.51 (k=30), so a large part of HDBSCAN's apparent advantage comes from discarding hard-to-cluster points rather than from a fundamentally better partition. Treat the 0.611 headline number with that caveat in mind.

## Overview

Classic collaborative-filtering recommenders need a user-item interaction matrix. This project asks a narrower question: given only the free-text reviews of a set of products, can we represent each product well enough to recommend similar ones? The representation is built entirely from what reviewers say and how they feel about specific aspects (battery, screen, price, and so on), so it works for cold-start catalogs where no click or purchase history exists.

## Pipeline architecture

### Standard pipeline

```
Raw Reviews
    │
    ▼
[1] Preprocessing        tokenize · remove stopwords · lemmatize
    │
    ▼
[2] ABSA                 InstructABSA (T5) → (aspect, sentiment) tuples per review
    │
    ▼
[3] Topic Modeling       LDA  vs  BERTopic  (coherence comparison)
    │
    ▼
[4] Feature Vectors      v(p) = [ topic_distribution | aspect_sentiments | avg_rating ]
    │
    ▼
[5] Clustering           K-Means  vs  HDBSCAN  (over UMAP-reduced features, silhouette selection)
    │
    ▼
[6] Recommendation       cosine similarity · within-cluster constraint · global baseline
```

Per stage:

- **Preprocessing** (`src/preprocessing/`): spaCy + NLTK tokenization, stopword removal, and lemmatization.
- **ABSA** (`src/absa/`): the instruction-tuned InstructABSA T5 model (`kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined`) extracts `(aspect, sentiment)` tuples per review, which are aggregated into per-product sentiment ratios.
- **Topic modeling** (`src/topic_modeling/`): scikit-learn LDA and BERTopic are trained and compared by c_v coherence.
- **Feature fusion** (`src/features/`): each product becomes a weighted concatenation of its topic distribution, TF-IDF-selected aspect-sentiment ratios, and average rating.
- **Clustering** (`src/clustering/`): features are reduced with UMAP (cosine metric) and clustered by K-Means and HDBSCAN, with model selection by silhouette.
- **Recommendation** (`src/recommendation/`): cosine similarity with an optional within-cluster constraint and noise-point fallback, plus an unconstrained global baseline.

### Alternative pipeline: hierarchical meta-aspect clustering

An alternative representation skips topic modeling and instead groups the raw extracted aspects into semantic meta-aspects, then represents each product by its sentiment distribution over those meta-aspects.

```
Raw Reviews
    │
    ▼
[1] Preprocessing        (same as above)
    │
    ▼
[2] ABSA                 (same as above)  → aspect_profiles
    │
    ▼
[3] Aspect Embedding     sentence-transformers (all-MiniLM-L6-v2)
    │
    ▼
[4] Hierarchical Clustering  Ward / average linkage → dendrogram
    │
    ▼
[5] Cut Dendrogram       silhouette-driven optimal k → meta-aspects
    │
    ▼
[6] Sentiment Vectors    v(p) = [cluster_0_pos, cluster_0_neg, cluster_0_neu, ...]
    │
    ▼
[7] Recommendation       cosine similarity over aspect-cluster sentiment vectors
```

**Motivation and honest result.** ABSA extracts 4,865 distinct aspect strings, many of which are near-synonyms ("battery", "battery life", "charge"). Embedding them with SBERT and clustering with Ward linkage collapses them into 15 meta-aspects, which makes the per-product vectors denser and more comparable. However, the aspect-level silhouette at the selected cut is only **0.022**, meaning the aspect embeddings do not form well-separated clusters. In practice the dendrogram cut acts as a soft dimensionality reduction rather than a discovery of crisp semantic groups. The downstream product-level clustering on these vectors is more reasonable (k=30, silhouette 0.237 over 6,636 products), but this pipeline should be read as an exploratory alternative, not a stronger method than the standard one.

<p align="center">
  <img src="results/figures/hierarchical_meta_aspect_sizes.png" alt="Sizes of the 15 hierarchical meta-aspect clusters" width="60%">
</p>

## Dataset

Reviews come from the [McAuley-Lab Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset on the Hugging Face Hub (the Cell Phones and Accessories category by default). The loader in `src/scraper/amazon_scraper.py` downloads a sample directly from the Hub; it does not scrape Amazon. Each review provides the product id (`parent_asin`), star rating, and review text, which are the only fields this pipeline uses.

```bash
python -m src.scraper.amazon_scraper --sample 10000
```

Please cite the dataset (Hou et al., 2024) if you use it.

## Installation

```bash
pip install -r requirements.txt          # includes the en_core_web_sm spaCy model
python -m nltk.downloader stopwords wordnet
```

Python 3.12 is required. A GPU is recommended for the ABSA and SBERT stages but not mandatory.

## Usage

```bash
# Full standard pipeline on a reviews CSV
python main.py --dataset data/raw/reviews.csv

# Get recommendations for a specific product id
python main.py --dataset data/raw/reviews.csv --query B09XYZ123

# Choose the topic model
python main.py --dataset data/raw/reviews.csv --topic-model lda
python main.py --dataset data/raw/reviews.csv --topic-model bertopic
python main.py --dataset data/raw/reviews.csv --topic-model both

# Alternative hierarchical meta-aspect pipeline
python main.py --pipeline hierarchical --dataset data/raw/reviews.csv --query B09XYZ123
```

The pipeline supports stage-based resumption. Intermediate artifacts are written to `data/processed/` and `results/`, so you can rerun a subset of stages:

```bash
# Skip stages 1-4 and start from feature building
python main.py --start-stage 5

# Run only the LDA coherence stage for one n_topics value
python main.py --start-stage 4 --end-stage 4 --topic-model lda --lda-n-topics 100
```

## Reproducing the experiments

Hyperparameters (K-Means k, HDBSCAN min cluster size, LDA n_topics) were swept as a SLURM job array. Each array task reads one argument line and writes a per-run metrics file so parallel runs do not clobber each other.

```bash
# SLURM cluster (edit partition / environment activation in the script first)
sbatch scripts/run_experiments.sh
TASK_FILE=scripts/hierarchical_experiments_tasks.txt sbatch scripts/run_experiments.sh
```

`run_experiments.sh` is parameterized with `$SLURM_SUBMIT_DIR` and relative paths; adjust the `--partition`, `--gres`, and environment-activation lines for your site. The task argument lists live in `scripts/experiments_tasks.txt` and `scripts/hierarchical_experiments_tasks.txt`.

If you do not have a cluster, `notebooks/colab.ipynb` runs the same task files sequentially in Google Colab, and the seven stage notebooks in `notebooks/` walk through the pipeline interactively.

Once the sweep artifacts exist under `results/`, regenerate every figure with:

```bash
python main.py --mode analyze
```

Consolidated sweep results are also provided as CSVs: `results/clustering_sweep_summary.csv` and `results/lda_coherence_sweep.csv`.

## Repository structure

```
├── main.py                  # Entry point: --mode pipeline (default) | analyze
├── args.py                  # args_parser(): every command-line option
├── pipeline.py              # Standard and hierarchical pipeline runners (stage resumption)
├── analyze.py               # Regenerates the sweep figures and summary
├── requirements.txt         # Dependencies (Python 3.12)
│
├── results/                 # Metrics JSONs, sweep CSVs, and figures/
├── notebooks/               # colab.ipynb runner + 01_eda … 07_hierarchical_aspect_pipeline
├── scripts/
│   ├── run_experiments.sh   # SLURM job-array sweep driver
│   └── *_tasks.txt          # Sweep argument lists
│
└── src/
    ├── params/              # Paths, model names, hyperparameter defaults
    ├── scraper/             # Amazon-Reviews-2023 downloader (Hugging Face)
    ├── preprocessing/       # Text cleaning
    ├── absa/                # InstructABSA wrapper
    ├── topic_modeling/      # LDA and BERTopic
    ├── features/            # Feature fusion + aspect-cluster features
    ├── clustering/          # K-Means, HDBSCAN, hierarchical aspect clustering
    ├── recommendation/      # Cosine-similarity recommenders
    └── utils/               # Sweep-result loaders and figures
```

## Limitations and future work

- **No held-out evaluation of the recommendation task.** Quality is measured only by clustering silhouette and qualitative demos. There is no precision@k, no relevance judgments, and no held-out interaction data, so silhouette is a proxy, not a measure of recommendation usefulness.
- **The silhouette comparison is metric-sensitive.** As discussed above, HDBSCAN's high score partly reflects discarding noise points; see `fair_silhouette.json` for the fair re-comparison.
- **The hierarchical meta-aspect clustering is weak** (aspect silhouette 0.022) and is best read as exploratory dimensionality reduction.
- **ABSA output is noisy.** InstructABSA occasionally emits redundant or malformed aspect strings, which propagate into the aspect vocabulary and the meta-aspect clusters.
- **Single category, sampled data.** Results are reported on a 10k-review sample of one product category and may not transfer to others.

Natural next steps: collect held-out purchase or click data to compute ranking metrics, deduplicate ABSA aspects before clustering, and compare against a simple TF-IDF or full-text embedding baseline.

## Contributors and acknowledgments

This project originated as a graduate data-mining course project at Sabancı University and was built by a three-person team. Roughly half the codebase (the pipeline runner, the sweep infrastructure, and the standard pipeline) is the work of Mert Coskuner; the remainder was contributed jointly by the group.

The dataset is the McAuley-Lab Amazon-Reviews-2023 collection. The ABSA model is InstructABSA, and sentence embeddings use sentence-transformers.

## References

- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952. (Amazon-Reviews-2023 dataset.)
- Scaria, K., Gupta, H., Goyal, S., Sawant, S. A., Mishra, S., & Baral, C. (2023). *InstructABSA: Instruction Learning for Aspect Based Sentiment Analysis.* arXiv:2302.08624.
- Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure.* arXiv:2203.05794.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- McInnes, L., Healy, J., & Astels, S. (2017). *hdbscan: Hierarchical density based clustering.* Journal of Open Source Software, 2(11), 205.
- McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426.

## License

Released under the [MIT License](LICENSE).
