from pathlib import Path

ROOT = Path(__file__).parent

# Data paths
DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_RESULTS   = ROOT / "data" / "results"

# ABSA
ABSA_MODEL_NAME = "kevinscaria/joint_tk-instruct-base-def-pos-neg-neut-combined"

# Topic modeling
LDA_N_TOPICS            = 136
LDA_N_TOPICS_SWEEP      = [50, 80, 100, 136, 200]
BERTOPIC_MIN_TOPIC_SIZE = 10

# Clustering
KMEANS_K                 = 8
KMEANS_K_MAX             = 30
HDBSCAN_MIN_CLUSTER_SIZE = 5

# Feature engineering
ASPECT_VOCAB_SIZE        = 100
MIN_REVIEWS_PER_PRODUCT  = 2
TOPIC_WEIGHT             = 1.0
ASPECT_WEIGHT            = 2.0
RATING_WEIGHT            = 0.5

# Recommendation
TOP_N_RECOMMENDATIONS = 5

# Hierarchical aspect-clustering (alternative pipeline)
HIERARCHICAL_SBERT_MODEL   = "all-MiniLM-L6-v2"
HIERARCHICAL_LINKAGE_METHOD = "ward"
HIERARCHICAL_DISTANCE_METRIC = "euclidean"
HIERARCHICAL_MIN_CLUSTERS  = 2
HIERARCHICAL_MAX_CLUSTERS  = 20
HIERARCHICAL_RATING_WEIGHT = 0.5

# Derived file paths
FEATURE_MATRIX     = DATA_PROCESSED / "feature_matrix.npy"
CLUSTERING_METRICS = DATA_RESULTS   / "clustering_metrics.json"
KMEANS_LABELS      = DATA_RESULTS   / "kmeans_labels.npy"
HDBSCAN_LABELS     = DATA_RESULTS   / "hdbscan_labels.npy"
