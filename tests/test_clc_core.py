import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from methods.clc.transfer import gram_matching_transfer as new_transfer
from methods.clc.reliability import reliability_weight as new_reliability

# Reference implementations directly from latest.py L29-L35 & L46-L48
def reference_gram_matching_transfer(U, G_new, eps=1e-10):
    G=U.T@U
    vg,Vg=np.linalg.eigh(G); vg=np.maximum(vg,0)
    Gis=Vg@np.diag(np.where(vg>eps,1/np.sqrt(vg),0))@Vg.T
    vn,Vn=np.linalg.eigh(G_new); vn=np.maximum(vn,0)
    Gns=Vn@np.diag(np.sqrt(vn))@Vn.T
    return np.maximum(U@(Gis@Gns),0)

def reference_reliability_weight(A_train, U):
    err=np.linalg.norm(A_train-U@U.T,'fro')/(np.linalg.norm(A_train,'fro')+1e-10)
    return 1.0/(err+1e-10)


def test_clc_core_equivalence():
    np.random.seed(42)
    A_train = np.random.rand(29, 29)
    A_train = (A_train + A_train.T) / 2.0
    U = np.random.rand(29, 6)
    G_new = np.random.rand(6, 6)
    G_new = G_new.T @ G_new  # Symmetric positive semi-definite target Gram matrix

    # Test reliability_weight
    r_old = reference_reliability_weight(A_train, U)
    r_new = new_reliability(A_train, U)
    assert abs(r_old - r_new) < 1e-12, f"Reliability mismatch: {r_old} vs {r_new}"

    # Test gram_matching_transfer
    U_trans_old = reference_gram_matching_transfer(U, G_new)
    U_trans_new = new_transfer(U, G_new)
    np.testing.assert_array_almost_equal(U_trans_old, U_trans_new, decimal=12)

    print("SUCCESS: methods.clc transfer and reliability modules are 100% equivalent!")


if __name__ == "__main__":
    test_clc_core_equivalence()
