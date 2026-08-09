SEED = 42
K = 6
ALPHA = 0.25
TEST_FRAC = 0.10
VAL_FRAC = 0.15
N_SEEDS = 50
REAL_DATASETS = ["Vickers", "CElegans", "CKM", "LondonTransport", "Kapferer"]
SYNTHETIC_DATASETS = [
    "SBM-Random-Mixed", "SBM-Random-Dense", "SBM-Random-Sparse",
    "SBM-PowerLaw-Mixed", "SBM-PowerLaw-Dense", "SBM-PowerLaw-Sparse",
]
# Layers with entirely disjoint node populations -- no node correspondence,
# so the naive node-level candidate cannot be computed; only baseline and
# Gram-transfer candidates exist. The regime CLC-NMF's design targets.
HETEROGENEOUS_DATASETS = [
    "SBM-Hetero-Random-Mixed", "SBM-Hetero-Random-Dense", "SBM-Hetero-Random-Sparse",
    "SBM-Hetero-PowerLaw-Mixed", "SBM-Hetero-PowerLaw-Dense", "SBM-Hetero-PowerLaw-Sparse",
]
DATASETS = REAL_DATASETS + SYNTHETIC_DATASETS + HETEROGENEOUS_DATASETS
# node2vec/deepwalk are implemented (methods/node2vec.py, methods/deepwalk.py)
# but excluded from the main sweep: their pure-Python walk+skip-gram training
# takes >2 minutes for a single fit on a ~370-node layer, making a 50-seed
# sweep across all datasets computationally infeasible within the paper's
# review timeline. Kept in the registry for future use.
METHODS = ["std_nmf", "clc_nmf", "cn", "jaccard", "aa"]
K_GRID = [2, 4, 6, 8, 10, 12]
ALPHA_GRID = [0.1, 0.25, 0.5, 0.75, 1.0]