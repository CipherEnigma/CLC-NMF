import numpy as np
from scipy.stats import wilcoxon


def significance_stars(p):
    """Formats a p-value into standard significance stars."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."


def paired_wilcoxon_test(scores_a, scores_b):
    """Performs paired Wilcoxon signed-rank test and returns (p_value, stars_string)."""
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    if np.allclose(scores_a, scores_b):
        return 1.0, "uncoupled"

    _, p = wilcoxon(scores_a, scores_b)
    return p, significance_stars(p)


def benjamini_hochberg(p_values, alpha=0.05):
    """Benjamini-Hochberg FDR correction for a family of p-values.

    Parameters
    ----------
    p_values : sequence of float
        Raw p-values across all tests in the family (e.g. every layer-level
        CLC-NMF vs. Standard-NMF comparison reported together).
    alpha : float, default=0.05
        Target false discovery rate.

    Returns
    -------
    rejected : np.ndarray of bool
        Whether each hypothesis is significant after correction, in the
        original input order.
    adjusted_p : np.ndarray of float
        BH-adjusted p-values (q-values), in the original input order.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]

    adjusted_sorted = ranked * n / (np.arange(1, n + 1))
    # enforce monotonicity (running minimum from the largest p-value down)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted_p = np.empty(n)
    adjusted_p[order] = adjusted_sorted
    rejected = adjusted_p <= alpha
    return rejected, adjusted_p
