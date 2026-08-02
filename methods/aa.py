import numpy as np


def score_adamic_adar(A):
    """Adamic-Adar (AA) link prediction score matrix."""
    deg = A.sum(axis=1)
    w = 1.0 / (np.log(deg + 1e-10) + 1e-10)
    w[~np.isfinite(w)] = 0
    return A @ np.diag(w) @ A
