import numpy as np
from methods.standard_nmf import fit_nmf
from methods.clc.transfer import gram_matching_transfer
from methods.clc.reliability import reliability_weight
from methods.clc.alignment import align_gram_cosine
from methods.clc.gating import multi_candidate_gate, density_gate


def fit_clc_nmf(train_layers, full_layers=None, val_edges=None, k=6, alpha=0.25, seed=42,
                 gating_mode="validation", node_correspondence=None):
    """Fits CLC-NMF across a list of training graph adjacency matrices.

    Parameters
    ----------
    train_layers : list of np.ndarray
        Per-layer training adjacency matrices (validation and test edges
        already removed). Layers may have different node-set sizes
        (heterogeneous multiplex networks); the Gram-geometry transfer is
        node-invariant and needs no correspondence.
    full_layers : list of np.ndarray, optional
        Per-layer full (ground-truth) adjacency matrices, required when
        gating_mode='validation' to score candidates on held-out validation
        edges via evaluate().
    val_edges : list of np.ndarray, optional
        Per-layer held-out validation edge coordinates, required when
        gating_mode='validation'.
    k : int, default=6
        Number of latent components.
    alpha : float, default=0.25
        Coupling parameter in [0, 1], used both for the Gram blend and the
        naive node-level blend weight.
    seed : int, default=42
        Random seed for NMF factorization.
    node_correspondence : bool, optional
        Whether layers genuinely share the same node identities (real
        multiplex correspondence), decided by the caller from dataset
        identity -- never inferred from matching array shapes, since several
        heterogeneous synthetic conditions generate same-sized but entirely
        disjoint populations, which shape-matching would misclassify as
        corresponding. If left as None, falls back to shape-matching for
        backward compatibility with callers that don't pass it explicitly
        (safe only when every such caller's layers are known real multiplex
        data, where shape and identity happen to coincide).
    gating_mode : str, default="validation"
        Gating strategy:
        - "validation": per layer, empirically selects the best-performing
          candidate on held-out validation AUC (Algorithm 1, generalised).
          Candidates are: no-transfer baseline, Gram-geometry transfer, and
          -- only when `node_correspondence` is True -- a naive node-level
          score blend and a combination of the two. When layers have
          heterogeneous node sets, only the baseline and Gram-transfer
          candidates exist, and the method reduces to the original
          node-correspondence-free mechanism. Requires full_layers and
          val_edges.
        - "reliability": ablation-only heuristic that transfers (Gram-only)
          whenever a layer's reliability is below the mean reliability,
          regardless of measured benefit (reproduces the paper's
          "Reliability, no gate" ablation row).
        - "density": ablation-only heuristic gate keyed on edge density
          instead of reliability (reproduces the "Density-weighted, no
          gate" ablation row).
        - "none": Gram-transfer is always applied (no gate at all).

    Returns
    -------
    predicted_scores : list of np.ndarray
        Predicted link prediction score matrices for each layer.
    base_scores : list of np.ndarray
        Standard NMF uncoupled baseline score matrices.
    selected : list of str or bool
        Which candidate the gate selected per layer ("baseline", "gram",
        "naive", or "combined") when gating_mode='validation'; otherwise a
        bool indicating whether Gram-transfer was applied.
    """
    if gating_mode == "validation" and (full_layers is None or val_edges is None):
        raise ValueError("gating_mode='validation' requires both full_layers and val_edges")

    n_layers = len(train_layers)
    Us = [fit_nmf(t, k=k, seed=seed) for t in train_layers]
    trains = train_layers

    rel = [reliability_weight(trains[i], Us[i]) for i in range(n_layers)]
    w = np.array(rel) / sum(rel)
    ref = int(np.argmax(rel))
    mrel = np.mean(rel)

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

    # Node correspondence must come from dataset identity (passed in by the
    # caller), not from matching shapes -- same-sized layers can still be
    # entirely disjoint populations (see docstring). Shape-matching is kept
    # only as a fallback for callers that don't pass this explicitly.
    if node_correspondence is None:
        node_correspondence = len(set(t.shape[0] for t in trains)) == 1
    if gating_mode == "validation" and node_correspondence:
        raw_scores = [U @ U.T for U in Us]

    predicted_scores = []
    base_scores = []
    selected = []

    for i in range(n_layers):
        U = Ual[i]
        A_base = Us[i] @ Us[i].T
        base_scores.append(A_base)

        Gnew = (1 - alpha) * Gn[i] + alpha * Gsh
        sc = np.linalg.norm(U.T @ U, "fro") / (np.linalg.norm(Gnew, "fro") + 1e-10)
        Un = gram_matching_transfer(U, Gnew * sc)
        A_gram = Un @ Un.T

        if gating_mode == "validation":
            candidates = {"baseline": A_base, "gram": A_gram}
            if node_correspondence:
                others = [raw_scores[j] for j in range(n_layers) if j != i]
                if others:
                    avg_other = sum(others) / len(others)
                    A_naive = (1 - alpha) * raw_scores[i] + alpha * avg_other
                    candidates["naive"] = A_naive
                    candidates["combined"] = 0.5 * A_gram + 0.5 * A_naive
            best_name, A_final = multi_candidate_gate(
                full_layers[i], val_edges[i], candidates, seed=seed * 7 + i
            )
            selected.append(best_name)
        elif gating_mode == "density":
            eff = density_gate(dens[i], max(dens), alpha=alpha)
            A_final = A_gram if eff > 0 else A_base
            selected.append(eff > 0)
        elif gating_mode == "reliability":
            coupled = rel[i] < mrel
            A_final = A_gram if coupled else A_base
            selected.append(coupled)
        else:
            A_final = A_gram
            selected.append(True)

        predicted_scores.append(A_final)

    return predicted_scores, base_scores, selected


class CLCNMF:
    """CLC-NMF model interface."""

    def __init__(self, k=6, alpha=0.25, seed=42, gating_mode="validation"):
        self.k = k
        self.alpha = alpha
        self.seed = seed
        self.gating_mode = gating_mode

    def fit_predict(self, train_layers, full_layers=None, val_edges=None):
        clc_scores, _, _ = fit_clc_nmf(
            train_layers,
            full_layers=full_layers,
            val_edges=val_edges,
            k=self.k,
            alpha=self.alpha,
            seed=self.seed,
            gating_mode=self.gating_mode,
        )
        return clc_scores
