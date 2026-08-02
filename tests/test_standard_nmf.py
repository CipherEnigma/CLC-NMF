import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from sklearn.decomposition import NMF
from methods.standard_nmf import fit_nmf as new_fit_nmf

# Reference fit_nmf directly from latest.py L26-L27
def reference_fit_nmf(A, k=6, seed=42):
    return NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=1000).fit_transform(A)


def test_standard_nmf_equivalence():
    np.random.seed(42)
    A = np.random.rand(29, 29)
    A = np.triu(A, 1)
    A = A + A.T

    U_old = reference_fit_nmf(A, k=5, seed=42)
    U_new = new_fit_nmf(A, k=5, seed=42)

    np.testing.assert_array_almost_equal(U_old, U_new, decimal=12)
    print("SUCCESS: methods.standard_nmf.fit_nmf is 100% numerically equivalent!")


if __name__ == "__main__":
    test_standard_nmf_equivalence()
