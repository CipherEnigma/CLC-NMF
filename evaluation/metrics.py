import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def evaluate(A_full, te, scores, seed=0):
    """Evaluates link prediction scores against ground truth full graph.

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
    pos = [scores[u, v] for u, v in te]
    neg = []
    while len(neg) < len(pos):
        u, v = rng.integers(0, A_full.shape[0], size=2)
        if u != v and A_full[u, v] == 0:
            neg.append(scores[u, v])
    yt = [1] * len(pos) + [0] * len(neg)
    ys = pos + neg
    return roc_auc_score(yt, ys), average_precision_score(yt, ys)
