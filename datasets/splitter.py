import numpy as np


def train_test_split_graph(A, test_frac=0.10, rng=None):
    """Splits an adjacency matrix A into train graph and test edge pairs.

    Parameters
    ----------
    A : np.ndarray
        Symmetric binary adjacency matrix.
    test_frac : float, default=0.10
        Fraction of positive edges to sample for test set.
    rng : np.random.Generator, optional
        Numpy random generator instance for reproducibility.

    Returns
    -------
    tr : np.ndarray
        Training adjacency matrix with test edges zeroed out.
    te : np.ndarray
        Array of shape (n_test, 2) containing held-out test edge coordinates.
    """
    if rng is None:
        rng = np.random.default_rng()
    pos = np.argwhere(np.triu(A, 1) == 1)
    nt = max(1, int(len(pos) * test_frac))
    idx = rng.choice(len(pos), nt, replace=False)
    te = pos[idx]
    tr = A.copy()
    for u, v in te:
        tr[u, v] = tr[v, u] = 0
    return tr, te
