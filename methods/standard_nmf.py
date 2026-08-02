import numpy as np
from sklearn.decomposition import NMF


def fit_nmf(A, k=6, seed=42):
    """Fits Standard NMF model on adjacency matrix A and returns factor matrix U.

    Parameters
    ----------
    A : np.ndarray
        Adjacency matrix.
    k : int, default=6
        Number of latent components.
    seed : int, default=42
        Random state seed.

    Returns
    -------
    U : np.ndarray
        Latent component matrix of shape (n_nodes, k).
    """
    return NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=1000).fit_transform(A)


class StandardNMF:
    """Wrapper class for Standard NMF link prediction method."""

    def __init__(self, k=6, seed=42):
        self.k = k
        self.seed = seed

    def fit_predict(self, A):
        """Fits NMF and returns reconstructed adjacency/score matrix U @ U.T."""
        U = fit_nmf(A, k=self.k, seed=self.seed)
        return U @ U.T
