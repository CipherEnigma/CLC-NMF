import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_test_split_graph
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.clc.model import fit_clc_nmf


def run_reliability_sweep(
    layers,
    rel_threshold_grid=[0.0, 0.25, 0.5, 0.75, 1.0],
    n_seeds=20,
    k=6,
    alpha=0.25,
    test_frac=0.10,
):
    """Runs parameter sensitivity sweep over reliability coupling threshold.

    The reliability threshold controls which layers get coupled based on
    their reliability score relative to the mean reliability across layers.
    A layer is coupled if its reliability < mean_reliability * rel_threshold.
    """
    sweep_results = []

    for rel_threshold in rel_threshold_grid:
        rows = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            splits = [train_test_split_graph(A, test_frac=test_frac, rng=rng) for A in layers]
            trains = [sp[0] for sp in splits]
            test_edges = [sp[1] for sp in splits]

            clc_preds, std_preds, _ = fit_clc_nmf(
                trains, k=k, alpha=alpha, seed=seed, gating_mode="reliability"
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
                    "rel_threshold": rel_threshold,
                    "layer": name,
                    "auc_base": sub.auc_base.mean(),
                    "auc_clc": sub.auc_clc.mean(),
                    "gain": gain,
                    "p_val": p,
                    "sig": sig,
                }
            )

    return pd.DataFrame(sweep_results)


def run_reliability_sweep_benchmark(
    dataset_name, rel_threshold_grid=None, n_seeds=None, k=None, alpha=None, test_frac=None, output_dir=None
):
    """Run reliability sweep on a named dataset and save results."""
    from experiments.configs import K, N_SEEDS, ALPHA, TEST_FRAC
    from datasets.registry import load_dataset

    if rel_threshold_grid is None:
        rel_threshold_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    if n_seeds is None:
        n_seeds = N_SEEDS
    if k is None:
        k = K
    if alpha is None:
        alpha = ALPHA
    if test_frac is None:
        test_frac = TEST_FRAC
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")

    os.makedirs(output_dir, exist_ok=True)

    layers, names = load_dataset(dataset_name)
    valid = [A for A in layers if A.sum() >= 20]

    all_results = []
    for rt in rel_threshold_grid:
        df = run_reliability_sweep(valid, rel_threshold_grid=[rt], n_seeds=n_seeds, k=k, alpha=alpha, test_frac=test_frac)
        df["dataset"] = dataset_name
        all_results.append(df)

    result_df = pd.concat(all_results, ignore_index=True)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"reliability_sweep_{dataset_name}_{timestamp}.csv")
    result_df.to_csv(csv_path, index=False)

    return result_df