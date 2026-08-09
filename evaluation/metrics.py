import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def evaluate(A_full, te, scores, seed=0):
    """Evaluates link prediction scores against ground truth full graph.

    Negative pairs are sampled only among nodes that are active (have at
    least one edge) somewhere in the full layer graph. Permanently isolated
    nodes are excluded from candidacy entirely: including them would flood
    the score matrix with a massive mass of trivial, exactly-tied zero
    entries (a real issue on sparse layers where most nodes are inactive),
    which makes ROC-AUC numerically unstable to infinitesimal floating-point
    differences between otherwise-equivalent score matrices, and isn't a
    meaningful prediction question in the first place.

    Parameters
    ----------
    A_full : np.ndarray
        Full ground-truth adjacency matrix.
    te : np.ndarray or list of tuples
        Test edge tuples/coordinates (positive test set).
    scores : np.ndarray
        Predicted edge score matrix of shape (n_nodes, n_nodes).
    seed : int, default=0
        Random seed for negative edge sampling.

    Returns
    -------
    auc : float
        ROC-AUC score.
    ap : float
        Average Precision score.
    """
    rng = np.random.default_rng(seed)
    active = np.where(A_full.sum(axis=1) > 0)[0]
    pos = [scores[u, v] for u, v in te]
    neg = []
    max_attempts = 10000 * max(len(pos), 1)
    attempts = 0
    while len(neg) < len(pos) and attempts < max_attempts:
        attempts += 1
        u, v = rng.choice(active, size=2, replace=False)
        if A_full[u, v] == 0:
            neg.append(scores[u, v])
    yt = [1] * len(pos) + [0] * len(neg)
    ys = pos + neg
    return roc_auc_score(yt, ys), average_precision_score(yt, ys)
