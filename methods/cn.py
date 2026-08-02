import numpy as np


def score_common_neighbors(A):
    """Common Neighbors (CN) link prediction score matrix."""
    return A @ A
