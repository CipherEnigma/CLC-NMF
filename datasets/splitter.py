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


def train_val_test_split_graph(A, test_frac=0.10, val_frac=0.15, rng=None):
    """Splits an adjacency matrix into train / validation / test edge sets.

    Test edges are held out first (never seen by the gate); validation edges
    are then held out from what remains, for the gate's accept/reject
    decision. `val_frac` is the fraction of the *training* graph's edges
    (i.e. after test removal), matching the paper's protocol (Table 1).

    Parameters
    ----------
    A : np.ndarray
        Symmetric binary adjacency matrix.
    test_frac : float, default=0.10
        Fraction of all positive edges held out for final test evaluation.
    val_frac : float, default=0.15
        Fraction of the remaining (post-test) training edges held out for
        gate validation.
    rng : np.random.Generator, optional

    Returns
    -------
    tr : np.ndarray
        Training adjacency matrix with both validation and test edges zeroed out.
    val : np.ndarray
        Array of shape (n_val, 2) containing held-out validation edge coordinates.
    te : np.ndarray
        Array of shape (n_test, 2) containing held-out test edge coordinates.
    """
    if rng is None:
        rng = np.random.default_rng()
    tr_plus_val, te = train_test_split_graph(A, test_frac=test_frac, rng=rng)
    tr, val = train_test_split_graph(tr_plus_val, test_frac=val_frac, rng=rng)
    return tr, val, te
