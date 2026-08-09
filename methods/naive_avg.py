import numpy as np
from methods.standard_nmf import fit_nmf


def fit_naive_avg(train_layers, alpha=0.25, k=6, seed=42):
    """Naive cross-layer baseline: blends each layer's own predicted score
    matrix with the unweighted average of every *other* layer's score
    matrix. No reliability weighting, no community alignment, no gate --
    the simplest thing one would try first to use inter-layer information,
    used to show CLC-NMF's more careful mechanism beats the obvious naive
    alternative rather than being the only cross-layer method evaluated.

    Parameters
    ----------
    train_layers : list of np.ndarray
        Per-layer training adjacency matrices, all same node-set shape.
    alpha : float, default=0.25
        Blend weight, matching CLC-NMF's coupling coefficient for a fair
        comparison.
    k : int, default=6
        Number of latent components for the underlying NMF fit.
    seed : int, default=42
        Random seed for NMF factorization.

    Returns
    -------
    blended_scores : list of np.ndarray
        Naively-blended score matrices, one per layer.
    base_scores : list of np.ndarray
        Standard NMF uncoupled baseline score matrices (for reference).
    """
    Us = [fit_nmf(t, k=k, seed=seed) for t in train_layers]
    scores = [U @ U.T for U in Us]
    n_layers = len(scores)

    blended_scores = []
    for i in range(n_layers):
        others = [scores[j] for j in range(n_layers) if j != i]
        if not others:
            blended_scores.append(scores[i])
            continue
        avg_other = sum(others) / len(others)
        blended_scores.append((1 - alpha) * scores[i] + alpha * avg_other)

    return blended_scores, scores
