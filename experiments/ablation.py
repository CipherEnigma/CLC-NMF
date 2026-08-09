import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_val_test_split_graph
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.clc.model import fit_clc_nmf


def run_ablation_experiment(layers, n_seeds=20, k=6, alpha=0.25, test_frac=0.10, val_frac=0.15):
    """Runs the paper's ablation: no-transfer baseline vs. density-gated (no
    gate) vs. reliability-gated (no gate) vs. the full method (reliability
    weighting + real validation gate)."""
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        splits = [train_val_test_split_graph(A, test_frac=test_frac, val_frac=val_frac, rng=rng)
                  for A in layers]
        trains = [sp[0] for sp in splits]
        val_edges = [sp[1] for sp in splits]
        test_edges = [sp[2] for sp in splits]

        dens_preds, std_preds, _ = fit_clc_nmf(
            trains, k=k, alpha=alpha, seed=seed, gating_mode="density"
        )
        rel_preds, _, _ = fit_clc_nmf(
            trains, k=k, alpha=alpha, seed=seed, gating_mode="reliability"
        )
        full_preds, _, selected = fit_clc_nmf(
            trains, full_layers=layers, val_edges=val_edges,
            k=k, alpha=alpha, seed=seed, gating_mode="validation",
        )
        coupled = [s != "baseline" for s in selected]

        for i, A_full in enumerate(layers):
            te = test_edges[i]
            es = seed * 1000 + i

            auc_base, _ = evaluate(A_full, te, std_preds[i], seed=es)
            auc_dens, _ = evaluate(A_full, te, dens_preds[i], seed=es)
            auc_rel, _ = evaluate(A_full, te, rel_preds[i], seed=es)
            auc_full, _ = evaluate(A_full, te, full_preds[i], seed=es)

            rows.append(
                {
                    "layer": f"L{i+1}",
                    "auc_base": auc_base,
                    "auc_dens": auc_dens,
                    "auc_rel": auc_rel,
                    "auc_full": auc_full,
                    "coupled_full": coupled[i],
                }
            )

    df = pd.DataFrame(rows)
    summary_rows = []
    for name in sorted(df.layer.unique()):
        sub = df[df.layer == name]
        gain_dens = sub.auc_dens.mean() - sub.auc_base.mean()
        gain_rel = sub.auc_rel.mean() - sub.auc_base.mean()
        gain_full = sub.auc_full.mean() - sub.auc_base.mean()
        p_dens, sig_dens = paired_wilcoxon_test(sub.auc_dens, sub.auc_base)
        p_rel, sig_rel = paired_wilcoxon_test(sub.auc_rel, sub.auc_base)
        p_full, sig_full = paired_wilcoxon_test(sub.auc_full, sub.auc_base)

        summary_rows.append(
            {
                "layer": name,
                "auc_base": sub.auc_base.mean(),
                "auc_density_no_gate": sub.auc_dens.mean(),
                "gain_density_no_gate": gain_dens,
                "sig_density_no_gate": sig_dens,
                "auc_reliability_no_gate": sub.auc_rel.mean(),
                "gain_reliability_no_gate": gain_rel,
                "sig_reliability_no_gate": sig_rel,
                "auc_full": sub.auc_full.mean(),
                "gain_full": gain_full,
                "sig_full": sig_full,
                "coupling_rate_full": sub.coupled_full.mean(),
            }
        )

    return pd.DataFrame(summary_rows)
