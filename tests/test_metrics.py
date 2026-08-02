import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluation.metrics import evaluate as new_evaluate

# Reference evaluate function directly from latest.py L37-L44
def reference_old_evaluate(A_full, te, scores, seed=0):
    rng=np.random.default_rng(seed)
    pos=[scores[u,v] for u,v in te]; neg=[]
    while len(neg)<len(pos):
        u,v=rng.integers(0,A_full.shape[0],size=2)
        if u!=v and A_full[u,v]==0: neg.append(scores[u,v])
    yt=[1]*len(pos)+[0]*len(neg); ys=pos+neg
    return roc_auc_score(yt,ys), average_precision_score(yt,ys)


def test_metrics_equivalence():
    np.random.seed(42)
    A_full = np.random.randint(0, 2, size=(29, 29))
    A_full = np.triu(A_full, 1)
    A_full = A_full + A_full.T

    # Dummy test edges & score matrix
    te = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    scores = np.random.rand(29, 29)

    auc_old, ap_old = reference_old_evaluate(A_full, te, scores, seed=42)
    auc_new, ap_new = new_evaluate(A_full, te, scores, seed=42)

    assert auc_old == auc_new, f"AUC mismatch: {auc_old} vs {auc_new}"
    assert ap_old == ap_new, f"AP mismatch: {ap_old} vs {ap_new}"
    print("SUCCESS: evaluation.metrics.evaluate is 100% equivalent to notebook implementation!")


if __name__ == "__main__":
    test_metrics_equivalence()
