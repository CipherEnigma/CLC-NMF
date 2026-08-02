import numpy as np


def score_jaccard(A):
    """Jaccard Index link prediction score matrix."""
    inter = A @ A
    deg = A.sum(axis=1)
    union = deg[:, None] + deg[None, :] - inter
    return inter / (union + 1e-10)
