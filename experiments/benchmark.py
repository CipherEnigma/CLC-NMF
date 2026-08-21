import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from datasets.splitter import train_val_test_split_graph
from datasets.registry import load_dataset, has_node_correspondence
from evaluation.metrics import evaluate
from evaluation.statistics import paired_wilcoxon_test
from methods.clc.model import fit_clc_nmf
from methods.naive_avg import fit_naive_avg
from methods.cn import score_common_neighbors
from methods.jaccard import score_jaccard
from methods.aa import score_adamic_adar
from experiments.configs import DATASETS, N_SEEDS, K, ALPHA, TEST_FRAC, VAL_FRAC


def run_benchmark_on_layers(layers, n_seeds=20, k=6, alpha=0.25, test_frac=0.10, val_frac=0.15,
                             node_correspondence=None, seed_offset=0):
    """Runs full method benchmark (CN, Jaccard, AA, Standard-NMF, CLC-NMF) across seeds.

    seed_offset : int, default=0
        Added to every seed used for splitting/fitting. Used to run a
        confirmatory pass on a seed range that was never inspected while
        developing the pipeline (e.g. seed_offset=1000), as a genuinely
        held-out check distinct from the primary 0..n_seeds-1 sweep.

    CLC-NMF uses the real validation gate (§3.2 Step 5): a per-layer
    train/validation/test split, with the gate deciding acceptance from
    held-out validation AUC alone, never from the test edges reported here.
    Standard-NMF and CLC-NMF are both fit on the identical (validation- and
    test-reduced) training graph, so the comparison isn't confounded by
    differing training data.

    node_correspondence : bool
        Whether these layers genuinely share node identity (real multiplex
        data), decided by the caller from dataset identity. Must NOT be
        inferred from matching layer sizes: several heterogeneous synthetic
        conditions generate same-sized but entirely disjoint populations,
        which shape-matching would wrongly classify as corresponding,
        illegitimately admitting the node-level naive/combined candidates.
        Required (not optional) when called from run_benchmark; falls back
        to shape-matching only if left unset, for standalone callers.
    """
    n_layers = len(layers)
    if node_correspondence is None:
        node_correspondence = len(set(A.shape[0] for A in layers)) == 1

    results_acc = {
        i: {m: [] for m in ["CN", "Jaccard", "AA", "StdNMF", "NaiveAvg", "CLC"]}
        for i in range(n_layers)
    }
    selection_acc = {i: [] for i in range(n_layers)}

    for seed in range(seed_offset, seed_offset + n_seeds):
        rng = np.random.default_rng(seed)
        splits = [train_val_test_split_graph(A, test_frac=test_frac, val_frac=val_frac, rng=rng)
                  for A in layers]
        trains = [sp[0] for sp in splits]
        val_edges = [sp[1] for sp in splits]
        test_edges = [sp[2] for sp in splits]

        clc_preds, std_preds, selected = fit_clc_nmf(
            trains, full_layers=layers, val_edges=val_edges,
            k=k, alpha=alpha, seed=seed, gating_mode="validation",
            node_correspondence=node_correspondence,
        )
        naive_preds = fit_naive_avg(trains, alpha=alpha, k=k, seed=seed)[0] if node_correspondence else None

        for i, A_full in enumerate(layers):
            tr = trains[i]
            te = test_edges[i]
            es = seed * 1000 + i

            auc_cn, _ = evaluate(A_full, te, score_common_neighbors(tr), seed=es)
            auc_jac, _ = evaluate(A_full, te, score_jaccard(tr), seed=es)
            auc_aa, _ = evaluate(A_full, te, score_adamic_adar(tr), seed=es)

            auc_std, _ = evaluate(A_full, te, std_preds[i], seed=es)
            auc_clc, _ = evaluate(A_full, te, clc_preds[i], seed=es)

            results_acc[i]["CN"].append(auc_cn)
            results_acc[i]["Jaccard"].append(auc_jac)
            results_acc[i]["AA"].append(auc_aa)
            results_acc[i]["StdNMF"].append(auc_std)
            results_acc[i]["CLC"].append(auc_clc)
            if node_correspondence:
                auc_naive, _ = evaluate(A_full, te, naive_preds[i], seed=es)
                results_acc[i]["NaiveAvg"].append(auc_naive)
            selection_acc[i].append(selected[i])

    # Format summary table
    summary_rows = []
    for i in range(n_layers):
        means = {m: np.mean(v) if v else np.nan for m, v in results_acc[i].items()}
        p, sig = paired_wilcoxon_test(results_acc[i]["CLC"], results_acc[i]["StdNMF"])
        if node_correspondence:
            p_vs_naive, sig_vs_naive = paired_wilcoxon_test(results_acc[i]["CLC"], results_acc[i]["NaiveAvg"])
        else:
            p_vs_naive, sig_vs_naive = np.nan, "N/A (no node correspondence)"
        gain = means["CLC"] - means["StdNMF"]
        ci = 1.96 * np.std(results_acc[i]["CLC"], ddof=1) / np.sqrt(len(results_acc[i]["CLC"]))
        sel = pd.Series(selection_acc[i])
        sel_dist = (sel.value_counts(normalize=True)).to_dict()
        row = {
            "layer": f"L{i+1}",
            "CN": means["CN"],
            "Jaccard": means["Jaccard"],
            "AA": means["AA"],
            "StdNMF": means["StdNMF"],
            "NaiveAvg": means["NaiveAvg"],
            "CLC": means["CLC"],
            "CLC_ci95": ci,
            "gain": gain,
            "p_val": p,
            "sig": sig,
            "gain_vs_naive": means["CLC"] - means["NaiveAvg"],
            "p_vs_naive": p_vs_naive,
            "sig_vs_naive": sig_vs_naive,
            "coupling_rate": 1.0 - sel_dist.get("baseline", 0.0),
            "pct_baseline": sel_dist.get("baseline", 0.0),
            "pct_gram": sel_dist.get("gram", 0.0),
            "pct_naive": sel_dist.get("naive", 0.0),
            "pct_combined": sel_dist.get("combined", 0.0),
        }
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), results_acc


def run_benchmark(
    datasets=None,
    n_seeds=None,
    k=None,
    alpha=None,
    test_frac=None,
    val_frac=None,
    min_layer_edges=20,
    output_dir=None,
):
    """Runs the full CN/Jaccard/AA/Standard-NMF/CLC-NMF benchmark across datasets.

    Saves one combined CSV (long format: dataset, layer, method columns) and
    returns it. This is the single source of truth for the paper's main
    results table.
    """
    if datasets is None:
        datasets = DATASETS
    if n_seeds is None:
        n_seeds = N_SEEDS
    if k is None:
        k = K
    if alpha is None:
        alpha = ALPHA
    if test_frac is None:
        test_frac = TEST_FRAC
    if val_frac is None:
        val_frac = VAL_FRAC
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")

    os.makedirs(output_dir, exist_ok=True)

    all_rows = []
    for ds_name in datasets:
        layers, names = load_dataset(ds_name)
        valid = [(A, n) for A, n in zip(layers, names) if A.sum() >= min_layer_edges]
        layers = [A for A, _ in valid]
        names = [n for _, n in valid]
        if len(layers) < 2:
            continue

        # k must scale with each layer's *active* node count, not the padded
        # matrix dimension -- a sparse layer with few active nodes forced
        # through a high-rank factorization is severely overparameterized
        # relative to its edge count and overfits rather than learning
        # real structure (Table 1: "k: 2-6, by size").
        min_active = min(int((A.sum(axis=1) > 0).sum()) for A in layers)
        k_ds = min(k, max(min_active // 3, 2))

        summary_df, _ = run_benchmark_on_layers(
            layers, n_seeds=n_seeds, k=k_ds, alpha=alpha,
            test_frac=test_frac, val_frac=val_frac,
            node_correspondence=has_node_correspondence(ds_name),
        )
        summary_df["dataset"] = ds_name
        summary_df["layer_name"] = names[: len(summary_df)]
        all_rows.append(summary_df)

    result_df = pd.concat(all_rows, ignore_index=True)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"benchmark_{timestamp}.csv")
    result_df.to_csv(csv_path, index=False)

    return result_df
