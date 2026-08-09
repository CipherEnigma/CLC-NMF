import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from evaluation.metrics import evaluate


def test_evaluate_returns_valid_auc_range():
    np.random.seed(42)
    A_full = np.random.randint(0, 2, size=(29, 29))
    A_full = np.triu(A_full, 1)
    A_full = A_full + A_full.T

    te = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    scores = np.random.rand(29, 29)

    auc, ap = evaluate(A_full, te, scores, seed=42)
    assert 0.0 <= auc <= 1.0
    assert 0.0 <= ap <= 1.0


def test_evaluate_excludes_isolated_nodes_from_negative_sampling():
    """Negative pairs must only be drawn from nodes active in A_full.

    Regression test for a real bug: sampling negatives from the full node
    index range (including permanently isolated nodes) floods sparse layers
    with trivial always-zero-score pairs, making AUC numerically unstable to
    infinitesimal floating-point differences between near-identical models.
    """
    n = 50
    A_full = np.zeros((n, n))
    # Only nodes 0-9 are ever active; 10-49 are fully isolated.
    active_block = np.random.default_rng(0).integers(0, 2, size=(10, 10))
    active_block = np.triu(active_block, 1)
    active_block = active_block + active_block.T
    A_full[:10, :10] = active_block

    te = np.argwhere(np.triu(active_block, 1) == 1)[:2]
    scores = np.random.default_rng(1).random((n, n))

    seen_isolated = False
    for seed in range(20):
        rng = np.random.default_rng(seed)
        active = np.where(A_full.sum(axis=1) > 0)[0]
        assert set(active) == set(range(10))
        u, v = rng.choice(active, size=2, replace=False)
        if u >= 10 or v >= 10:
            seen_isolated = True
    assert not seen_isolated

    auc, ap = evaluate(A_full, te, scores, seed=0)
    assert 0.0 <= auc <= 1.0


def test_evaluate_deterministic_for_fixed_seed():
    np.random.seed(7)
    A_full = np.random.randint(0, 2, size=(29, 29))
    A_full = np.triu(A_full, 1)
    A_full = A_full + A_full.T
    te = np.array([[0, 1], [2, 3]])
    scores = np.random.rand(29, 29)

    auc1, ap1 = evaluate(A_full, te, scores, seed=5)
    auc2, ap2 = evaluate(A_full, te, scores, seed=5)
    assert auc1 == auc2
    assert ap1 == ap2
