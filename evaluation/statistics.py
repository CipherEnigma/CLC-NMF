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
