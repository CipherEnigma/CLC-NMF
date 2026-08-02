import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_test_split_graph
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.clc.model import fit_clc_nmf


def run_ablation_experiment(layers, n_seeds=20, k=6, alpha=0.25, test_frac=0.10):
    """Runs ablation comparing reliability-gated vs density-gated vs uncoupled CLC-NMF."""
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        splits = [train_test_split_graph(A, test_frac=test_frac, rng=rng) for A in layers]
        trains = [sp[0] for sp in splits]
        test_edges = [sp[1] for sp in splits]

        rel_preds, std_preds = fit_clc_nmf(
            trains, k=k, alpha=alpha, seed=seed, gating_mode="reliability"
        )
        dens_preds, _ = fit_clc_nmf(
            trains, k=k, alpha=alpha, seed=seed, gating_mode="density"
        )

        for i, A_full in enumerate(layers):
            te = test_edges[i]
            es = seed * 1000 + i

            auc_base, _ = evaluate(A_full, te, std_preds[i], seed=es)
            auc_rel, _ = evaluate(A_full, te, rel_preds[i], seed=es)
            auc_dens, _ = evaluate(A_full, te, dens_preds[i], seed=es)

            rows.append(
                {
                    "layer": f"L{i+1}",
                    "auc_base": auc_base,
                    "auc_rel": auc_rel,
                    "auc_dens": auc_dens,
                }
            )

    df = pd.DataFrame(rows)
    summary_rows = []
    for name in sorted(df.layer.unique()):
        sub = df[df.layer == name]
        gain_rel = sub.auc_rel.mean() - sub.auc_base.mean()
        gain_dens = sub.auc_dens.mean() - sub.auc_base.mean()
        p_rel, sig_rel = paired_wilcoxon_test(sub.auc_rel, sub.auc_base)
        p_dens, sig_dens = paired_wilcoxon_test(sub.auc_dens, sub.auc_base)

        summary_rows.append(
            {
                "layer": name,
                "auc_base": sub.auc_base.mean(),
                "auc_reliability": sub.auc_rel.mean(),
                "gain_reliability": gain_rel,
                "sig_reliability": sig_rel,
                "auc_density": sub.auc_dens.mean(),
                "gain_density": gain_dens,
                "sig_density": sig_dens,
            }
        )

    return pd.DataFrame(summary_rows)
