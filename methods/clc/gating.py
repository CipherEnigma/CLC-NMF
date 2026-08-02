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
