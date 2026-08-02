import numpy as np
from scipy.optimize import linear_sum_assignment


def align_to_reference(U_ref, U_other, eps=1e-10):
    """Aligns factor matrix U_other to U_ref using factor column cosine similarity.

    Parameters
    ----------
    U_ref : np.ndarray
        Reference factor matrix of shape (n_nodes, k).
    U_other : np.ndarray
        Matrix to align of shape (n_nodes, k).
    eps : float, default=1e-10
        Epsilon for division stability.

    Returns
    -------
    U_aligned : np.ndarray
        Column-permuted version of U_other.
    """
    U_r = U_ref / (np.linalg.norm(U_ref, axis=0, keepdims=True) + eps)
    U_o = U_other / (np.linalg.norm(U_other, axis=0, keepdims=True) + eps)
    _, col_ind = linear_sum_assignment(-(U_r.T @ U_o))
    return U_other[:, col_ind]


def align_gram_cosine(G_ref, G_other, U_other, eps=1e-10):
    """Aligns matrix U_other based on normalized Gram matrix cosine similarity.

    Parameters
    ----------
    G_ref : np.ndarray
        Reference Gram matrix U_ref.T @ U_ref of shape (k, k).
    G_other : np.ndarray
        Target layer Gram matrix U_other.T @ U_other of shape (k, k).
    U_other : np.ndarray
        Target layer factor matrix of shape (n_nodes, k).
    eps : float, default=1e-10
        Numerical tolerance.

    Returns
    -------
    U_aligned : np.ndarray
        Column-permuted version of U_other.
    """
    a = G_ref / (np.linalg.norm(G_ref, axis=1, keepdims=True) + eps)
    b = G_other / (np.linalg.norm(G_other, axis=1, keepdims=True) + eps)
    _, col_ind = linear_sum_assignment(-(a @ b.T))
    return U_other[:, col_ind]


def structural_community_fingerprint(G, U, A):
    """Extracts 4D structural community descriptors [size, int_density, ext_conn, centrality]."""
    k = U.shape[1]
    n = U.shape[0]
    assignments = U / (U.sum(axis=1, keepdims=True) + 1e-10)

    fps = []
    for c in range(k):
        w = assignments[:, c]
        size_frac = w.sum() / n

        if w.sum() > 0:
            int_density = (w[:, None] * A * w[None, :]).sum() / (w.sum()**2 + 1e-10)
            ext_conn = (w[:, None] * A * (1 - w[None, :])).sum() / (w.sum() * (1 - w).sum() + 1e-10)
            gram_diag = G[c, c] / (G.trace() + 1e-10)
        else:
            int_density = ext_conn = gram_diag = 0.0

        fps.append([size_frac, int_density, ext_conn, gram_diag])

    return np.array(fps)


def hetero_community_align(G_ref, U_ref, A_ref, G_other, U_other, A_other):
    """Aligns communities across heterogeneous layers with different node sets."""
    fp_ref = structural_community_fingerprint(G_ref, U_ref, A_ref)
    fp_other = structural_community_fingerprint(G_other, U_other, A_other)

    fp_r = fp_ref / (np.linalg.norm(fp_ref, axis=1, keepdims=True) + 1e-10)
    fp_o = fp_other / (np.linalg.norm(fp_other, axis=1, keepdims=True) + 1e-10)
    sim = fp_r @ fp_o.T
    _, col_ind = linear_sum_assignment(-sim)
    return col_ind
