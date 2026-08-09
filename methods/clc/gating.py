import numpy as np
from evaluation.metrics import evaluate


def density_gate(density, max_density, alpha=0.25, threshold_factor=0.5):
    """Density-based coupling gate: couples layers with density below threshold_factor * max_density."""
    return alpha if density < threshold_factor * max_density else 0.0


def compatibility_gate(Gn_i, Gsh, rel_i, mean_rel, alpha=0.25, compat_thresh=0.5):
    """Cosine similarity compatibility gate between individual Gram matrix and shared Gram matrix."""
    gi = Gn_i.flatten()
    gs = Gsh.flatten()
    compat = (gi @ gs) / (np.linalg.norm(gi) * np.linalg.norm(gs) + 1e-10)
    eff = alpha if (rel_i < mean_rel and compat > compat_thresh) else 0.0
    return eff, compat


def validation_gate(A_full, val_edges, A_base, A_clc, seed=0):
    """Validation-based gate: accepts CLC predictions only if validation AUC improves over baseline."""
    vb, _ = evaluate(A_full, val_edges, A_base, seed=seed)
    vc, _ = evaluate(A_full, val_edges, A_clc, seed=seed)
    use_clc = vc > vb
    return (A_clc if use_clc else A_base), use_clc


def multi_candidate_gate(A_full, val_edges, candidates, seed=0):
    """Multi-candidate empirical model selection: evaluates every candidate's
    held-out validation AUC and returns the name and score matrix of the
    best-performing one. Generalises `validation_gate` from a binary
    accept/reject decision to a selection among any number of candidate
    hypotheses (e.g. no-transfer baseline, Gram-geometry transfer, a
    node-level naive blend when node correspondence is available, or a
    combination) -- the same held-out empirical model-selection principle,
    widened.

    Parameters
    ----------
    A_full : np.ndarray
        Full ground-truth adjacency matrix, for correct negative sampling.
    val_edges : np.ndarray
        Held-out validation edge coordinates.
    candidates : dict[str, np.ndarray]
        Mapping from candidate name to its predicted score matrix. Should
        always include a "baseline" (no-transfer) entry, so the gate can
        never do worse than not transferring at all.
    seed : int, default=0

    Returns
    -------
    best_name : str
    best_scores : np.ndarray
    """
    aucs = {}
    for name, scores in candidates.items():
        auc, _ = evaluate(A_full, val_edges, scores, seed=seed)
        aucs[name] = auc
    best_name = max(aucs, key=aucs.get)
    return best_name, candidates[best_name]
