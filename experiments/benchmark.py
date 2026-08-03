import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_test_split_graph
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.standard_nmf import fit_nmf
from methods.clc.model import fit_clc_nmf
from methods.cn import score_common_neighbors
from methods.jaccard import score_jaccard
from methods.aa import score_adamic_adar
from experiments.runner import run_experiment
from experiments.configs import DATASETS, METHODS, N_SEEDS, K, ALPHA, TEST_FRAC


def run_benchmark_on_layers(layers, n_seeds=20, k=6, alpha=0.25, test_frac=0.10):
    """Runs full method benchmark (CN, Jaccard, AA, Standard-NMF, CLC-NMF) across seeds."""
    n_layers = len(layers)
    results_acc = {
        i: {m: [] for m in ["CN", "Jaccard", "AA", "StdNMF", "CLC"]}
        for i in range(n_layers)
    }

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        splits = [train_test_split_graph(A, test_frac=test_frac, rng=rng) for A in layers]
        trains = [sp[0] for sp in splits]
        test_edges = [sp[1] for sp in splits]

        # Fit CLC-NMF
        clc_preds, std_preds = fit_clc_nmf(trains, k=k, alpha=alpha, seed=seed)

        for i, A_full in enumerate(layers):
            tr = trains[i]
            te = test_edges[i]
            es = seed * 1000 + i

            # Similarity baselines
            auc_cn, _ = evaluate(A_full, te, score_common_neighbors(tr), seed=es)
            auc_jac, _ = evaluate(A_full, te, score_jaccard(tr), seed=es)
            auc_aa, _ = evaluate(A_full, te, score_adamic_adar(tr), seed=es)

            # Standard NMF & CLC-NMF
            auc_std, _ = evaluate(A_full, te, std_preds[i], seed=es)
            auc_clc, _ = evaluate(A_full, te, clc_preds[i], seed=es)

            results_acc[i]["CN"].append(auc_cn)
            results_acc[i]["Jaccard"].append(auc_jac)
            results_acc[i]["AA"].append(auc_aa)
            results_acc[i]["StdNMF"].append(auc_std)
            results_acc[i]["CLC"].append(auc_clc)

    # Format summary table
    summary_rows = []
    for i in range(n_layers):
        means = {m: np.mean(results_acc[i][m]) for m in results_acc[i]}
        p, sig = paired_wilcoxon_test(results_acc[i]["CLC"], results_acc[i]["StdNMF"])
        gain = means["CLC"] - means["StdNMF"]
        row = {
            "layer": f"L{i+1}",
            "CN": means["CN"],
            "Jaccard": means["Jaccard"],
            "AA": means["AA"],
            "StdNMF": means["StdNMF"],
            "CLC": means["CLC"],
            "gain": gain,
            "p_val": p,
            "sig": sig,
        }
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), results_acc


def run_benchmark(
    datasets=None,
    methods=None,
    n_seeds=None,
    k=None,
    alpha=None,
    test_frac=None,
    output_dir=None,
):
    """Run benchmark across datasets, methods, and seeds. Saves results as CSV."""
    if datasets is None:
        datasets = DATASETS
    if methods is None:
        methods = METHODS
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

    all_results = []
    for ds_name in datasets:
        for m_name in methods:
            for seed in range(n_seeds):
                df = run_experiment(
                    ds_name, m_name, seed=seed, k=k, alpha=alpha, test_frac=test_frac
                )
                all_results.append(df)

    result_df = pd.concat(all_results, ignore_index=True)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"benchmark_{timestamp}.csv")
    result_df.to_csv(csv_path, index=False)

    return result_df
