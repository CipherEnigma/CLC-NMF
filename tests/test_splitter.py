import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from datasets.splitter import train_test_split_graph as new_split

# Reference implementation directly from latest.py L17-L24
def reference_old_split(A, test_frac=0.10, rng=None):
    if rng is None: rng = np.random.default_rng()
    pos = np.argwhere(np.triu(A,1)==1)
    nt  = max(1, int(len(pos)*test_frac))
    idx = rng.choice(len(pos), nt, replace=False)
    te  = pos[idx]; tr = A.copy()
    for u,v in te: tr[u,v]=tr[v,u]=0
    return tr, te


def test_splitter_equivalence():
    np.random.seed(42)
    # Vickers-sized synthetic matrix (29x29)
    A = np.random.randint(0, 2, size=(29, 29))
    A = np.triu(A, 1)
    A = A + A.T  # Symmetric adjacency matrix

    rng1 = np.random.default_rng(12345)
    tr_old, te_old = reference_old_split(A, test_frac=0.10, rng=rng1)

    rng2 = np.random.default_rng(12345)
    tr_new, te_new = new_split(A, test_frac=0.10, rng=rng2)

    np.testing.assert_array_equal(tr_old, tr_new)
    np.testing.assert_array_equal(te_old, te_new)
    print("SUCCESS: datasets.splitter.train_test_split_graph is 100% equivalent to original notebook implementation!")


if __name__ == "__main__":
    test_splitter_equivalence()
