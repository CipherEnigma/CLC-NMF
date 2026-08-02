import numpy as np


def gram_matching_transfer(U, G_new, eps=1e-10):
    """Transfers factor matrix U to match target Gram matrix G_new.

    Parameters
    ----------
    U : np.ndarray
        Source factor matrix of shape (n_nodes, k).
    G_new : np.ndarray
        Target Gram matrix of shape (k, k).
    eps : float, default=1e-10
        Small numerical stability threshold for square root inversion.

    Returns
    -------
    U_new : np.ndarray
        Transformed non-negative factor matrix of shape (n_nodes, k).
    """
    G = U.T @ U
    vg, Vg = np.linalg.eigh(G)
    vg = np.maximum(vg, 0)
    Gis = Vg @ np.diag(np.where(vg > eps, 1 / np.sqrt(vg), 0)) @ Vg.T
    vn, Vn = np.linalg.eigh(G_new)
    vn = np.maximum(vn, 0)
    Gns = Vn @ np.diag(np.sqrt(vn)) @ Vn.T
    return np.maximum(U @ (Gis @ Gns), 0)
