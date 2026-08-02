import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from methods.cn import score_common_neighbors as new_cn
from methods.jaccard import score_jaccard as new_jaccard
from methods.aa import score_adamic_adar as new_aa

# Reference functions from latest.py L328-L344
def reference_cn(A): return A @ A

def reference_jaccard(A):
    inter = A @ A
    deg = A.sum(axis=1)
    union = deg[:,None] + deg[None,:] - inter
    return inter / (union + 1e-10)

def reference_aa(A):
    deg = A.sum(axis=1)
    w = 1.0 / (np.log(deg + 1e-10) + 1e-10)
    w[~np.isfinite(w)] = 0
    return A @ np.diag(w) @ A


def test_similarity_equivalence():
    np.random.seed(42)
    A = np.random.randint(0, 2, size=(29, 29))
    A = np.triu(A, 1)
    A = A + A.T

    # CN test
    cn_old = reference_cn(A)
    cn_new = new_cn(A)
    np.testing.assert_array_equal(cn_old, cn_new)

    # Jaccard test
    jac_old = reference_jaccard(A)
    jac_new = new_jaccard(A)
    np.testing.assert_array_almost_equal(jac_old, jac_new, decimal=12)

    # AA test
    aa_old = reference_aa(A)
    aa_new = new_aa(A)
    np.testing.assert_array_almost_equal(aa_old, aa_new, decimal=12)

    print("SUCCESS: methods similarity baselines (CN, Jaccard, AA) are 100% equivalent!")


if __name__ == "__main__":
    test_similarity_equivalence()
