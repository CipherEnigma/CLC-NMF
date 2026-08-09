import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_val_test_split_graph
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.clc.model import fit_clc_nmf


def run_alpha_sweep(layers, alpha_grid=[0.1, 0.25, 0.5, 0.75, 1.0], n_seeds=20, k=5,
                     test_frac=0.10, val_frac=0.15):
    """Runs parameter sensitivity sweep over coupling parameter alpha, using
    the full method (reliability weighting + real validation gate)."""
    sweep_results = []

    for alpha in alpha_grid:
        rows = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            splits = [train_val_test_split_graph(A, test_frac=test_frac, val_frac=val_frac, rng=rng)
                      for A in layers]
            trains = [sp[0] for sp in splits]
            val_edges = [sp[1] for sp in splits]
            test_edges = [sp[2] for sp in splits]

            clc_preds, std_preds, _ = fit_clc_nmf(
                trains, full_layers=layers, val_edges=val_edges,
                k=k, alpha=alpha, seed=seed, gating_mode="validation",
            )

            for i, A_full in enumerate(layers):
                te = test_edges[i]
                es = seed * 1000 + i
                auc_base, _ = evaluate(A_full, te, std_preds[i], seed=es)
                auc_clc, _ = evaluate(A_full, te, clc_preds[i], seed=es)
                rows.append({"layer": f"L{i+1}", "auc_base": auc_base, "auc_clc": auc_clc})

        df = pd.DataFrame(rows)
        for name in sorted(df.layer.unique()):
            sub = df[df.layer == name]
            gain = sub.auc_clc.mean() - sub.auc_base.mean()
            p, sig = paired_wilcoxon_test(sub.auc_clc, sub.auc_base)
            sweep_results.append(
                {
                    "alpha": alpha,
                    "layer": name,
                    "auc_base": sub.auc_base.mean(),
                    "auc_clc": sub.auc_clc.mean(),
                    "gain": gain,
                    "p_val": p,
                    "sig": sig,
                }
            )

    return pd.DataFrame(sweep_results)
