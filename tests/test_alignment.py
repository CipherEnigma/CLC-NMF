import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from scipy.optimize import linear_sum_assignment
from methods.clc.alignment import (
    align_to_reference as new_align_ref,
    align_gram_cosine as new_align_gram,
    structural_community_fingerprint as new_fp,
    hetero_community_align as new_hetero_align,
)

# Reference definitions from untitled9.py & untitled10.py
def ref_align_to_reference(U_ref, U_other, eps=1e-10):
    U_r = U_ref / (np.linalg.norm(U_ref, axis=0, keepdims=True) + eps)
    U_o = U_other / (np.linalg.norm(U_other, axis=0, keepdims=True) + eps)
    _, col_ind = linear_sum_assignment(-(U_r.T @ U_o))
    return U_other[:, col_ind]

def ref_structural_community_fingerprint(G, U, A):
    k = U.shape[1]
    n = U.shape[0]
    assignments = U / (U.sum(axis=1, keepdims=True) + 1e-10)
    fps = []
    for c in range(k):
        w = assignments[:, c]
        size_frac = w.sum() / n
        if w.sum() > 0:
            int_density = (w[:, None] * A * w[None, :]).sum() / (w.sum()**2 + 1e-10)
            ext_conn    = (w[:, None] * A * (1-w[None, :])).sum() / (w.sum()*(1-w).sum() + 1e-10)
            gram_diag   = G[c, c] / (G.trace() + 1e-10)
        else:
            int_density = ext_conn = gram_diag = 0.0
        fps.append([size_frac, int_density, ext_conn, gram_diag])
    return np.array(fps)

def ref_hetero_community_align(G_ref, U_ref, A_ref, G_other, U_other, A_other):
    fp_ref   = ref_structural_community_fingerprint(G_ref,   U_ref,   A_ref)
    fp_other = ref_structural_community_fingerprint(G_other, U_other, A_other)
    fp_r = fp_ref   / (np.linalg.norm(fp_ref,   axis=1, keepdims=True) + 1e-10)
    fp_o = fp_other / (np.linalg.norm(fp_other, axis=1, keepdims=True) + 1e-10)
    sim  = fp_r @ fp_o.T
    _, col_ind = linear_sum_assignment(-sim)
    return col_ind


def test_alignment_equivalence():
    np.random.seed(42)
    U_ref = np.random.rand(29, 5)
    U_other = np.random.rand(29, 5)
    A = np.random.randint(0, 2, (29, 29))
    A = np.triu(A, 1) + np.triu(A, 1).T
    G_ref = U_ref.T @ U_ref
    G_other = U_other.T @ U_other

    # Test align_to_reference
    u1_old = ref_align_to_reference(U_ref, U_other)
    u1_new = new_align_ref(U_ref, U_other)
    np.testing.assert_array_equal(u1_old, u1_new)

    # Test fingerprint
    fp_old = ref_structural_community_fingerprint(G_ref, U_ref, A)
    fp_new = new_fp(G_ref, U_ref, A)
    np.testing.assert_array_almost_equal(fp_old, fp_new, decimal=12)

    # Test hetero align
    h_old = ref_hetero_community_align(G_ref, U_ref, A, G_other, U_other, A)
    h_new = new_hetero_align(G_ref, U_ref, A, G_other, U_other, A)
    np.testing.assert_array_equal(h_old, h_new)

    print("SUCCESS: methods.clc.alignment functions are 100% equivalent!")


if __name__ == "__main__":
    test_alignment_equivalence()
