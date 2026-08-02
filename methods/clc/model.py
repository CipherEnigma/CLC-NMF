import numpy as np
from methods.standard_nmf import fit_nmf
from methods.clc.transfer import gram_matching_transfer
from methods.clc.reliability import reliability_weight
from methods.clc.alignment import align_gram_cosine
from methods.clc.gating import validation_gate, compatibility_gate, density_gate


def fit_clc_nmf(train_layers, k=6, alpha=0.25, seed=42, gating_mode="reliability"):
    """Fits CLC-NMF across a list of training graph adjacency matrices.

    Parameters
    ----------
    train_layers : list of np.ndarray
        List of training adjacency matrices (same node set).
    k : int, default=6
        Number of latent components.
    alpha : float, default=0.25
        Coupling parameter in [0, 1].
    seed : int, default=42
        Random seed for NMF factorization.
    gating_mode : str, default="reliability"
        Gating strategy: "reliability", "density", or "none".

    Returns
    -------
    predicted_scores : list of np.ndarray
        Predicted link prediction score matrices for each layer.
    base_scores : list of np.ndarray
        Standard NMF uncoupled baseline score matrices.
    """
    n_layers = len(train_layers)
    Us = [fit_nmf(t, k=k, seed=seed) for t in train_layers]
    trains = train_layers

    # Calculate reliabilities and density
    rel = [reliability_weight(trains[i], Us[i]) for i in range(n_layers)]
    w = np.array(rel) / sum(rel)
    ref = int(np.argmax(rel))

    # Gram-based row alignment
    Gr = [U.T @ U for U in Us]
    Ual = []
    for i, U in enumerate(Us):
        if i == ref:
            Ual.append(U)
        else:
            Ual.append(align_gram_cosine(Gr[ref], Gr[i], U))

    dens = [t.sum() / (t.shape[0] ** 2) for t in trains]
    Gn = [Ual[i].T @ Ual[i] / (dens[i] + 1e-10) for i in range(n_layers)]
    Gsh = sum(wi * G for wi, G in zip(w, Gn))
    mrel = np.mean(rel)

    predicted_scores = []
    base_scores = []

    for i in range(n_layers):
        U = Ual[i]
        A_base = Us[i] @ Us[i].T
        base_scores.append(A_base)

        if gating_mode == "reliability":
            eff = alpha if rel[i] < mrel else 0.0
        elif gating_mode == "density":
            eff = density_gate(dens[i], max(dens), alpha=alpha)
        else:
            eff = alpha

        if eff == 0.0:
            A_clc = A_base
        else:
            Gnew = (1 - eff) * Gn[i] + eff * Gsh
            sc = np.linalg.norm(U.T @ U, "fro") / (np.linalg.norm(Gnew, "fro") + 1e-10)
            Un = gram_matching_transfer(U, Gnew * sc)
            A_clc = Un @ Un.T

        predicted_scores.append(A_clc)

    return predicted_scores, base_scores


class CLCNMF:
    """CLC-NMF model interface."""

    def __init__(self, k=6, alpha=0.25, seed=42, gating_mode="reliability"):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.gating_mode = gating_mode

    def fit_predict(self, train_layers):
        clc_scores, _ = fit_clc_nmf(
            train_layers,
            k=self.k,
            alpha=self.alpha,
            seed=self.seed,
            gating_mode=self.gating_mode,
        )
        return clc_scores
