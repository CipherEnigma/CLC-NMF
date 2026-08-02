import numpy as np


def reliability_weight(A_train, U):
    """Computes density-independent layer reliability based on reconstruction error.

    Parameters
    ----------
    A_train : np.ndarray
        Training graph adjacency matrix of shape (n_nodes, n_nodes).
    U : np.ndarray
        Learned latent factor matrix of shape (n_nodes, k).

    Returns
    -------
    rel : float
        Reliability score equal to inverse relative Frobenius error.
    """
    err = np.linalg.norm(A_train - U @ U.T, 'fro') / (np.linalg.norm(A_train, 'fro') + 1e-10)
    return 1.0 / (err + 1e-10)
