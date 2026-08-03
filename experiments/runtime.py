import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets.registry import load_dataset
from datasets.splitter import train_test_split_graph
from evaluation.metrics import evaluate
from methods.registry import get_method
from experiments.configs import METHODS, N_SEEDS, K, ALPHA, TEST_FRAC


def measure_method_runtime(dataset_name, method_name, seed=42, k=6, alpha=0.25, test_frac=0.10):
    """Measure total wall-clock runtime for a method across all layers of a dataset."""
    layers, names = load_dataset(dataset_name)
    method = get_method(method_name, k=k, alpha=alpha, seed=seed)

    start = time.time()

    if method_name == "clc_nmf":
        rng = np.random.default_rng(seed)
        train_layers = []
        test_edges_list = []
        for A in layers:
            train, te = train_test_split_graph(A, test_frac=test_frac, rng=rng)
            train_layers.append(train)
            test_edges_list.append(te)

        clc_scores = method.fit_predict(train_layers)

        for i, (A, te, scores) in enumerate(zip(layers, test_edges_list, clc_scores)):
            es = seed * 1000 + i
            evaluate(A, te, scores, seed=es)
    else:
        for i, A in enumerate(layers):
            rng = np.random.default_rng(seed)
            train, test_edges = train_test_split_graph(A, test_frac=test_frac, rng=rng)

            if hasattr(method, "fit_predict"):
                scores = method.fit_predict(train)
            else:
                scores = method(train)

            es = seed * 1000 + i
            evaluate(A, test_edges, scores, seed=es)

    total_runtime = time.time() - start

    return {
        "dataset": dataset_name,
        "method": method_name,
        "seed": seed,
        "k": k,
        "alpha": alpha,
        "runtime_seconds": total_runtime,
    }


def run_runtime_benchmark(
    dataset_name="Synthetic",
    methods=None,
    n_seeds=None,
    k=None,
    alpha=None,
    test_frac=None,
    output_dir=None,
):
    """Run runtime benchmark across all methods and seeds. Saves CSV, chart, and summary."""
    if methods is None:
        methods = METHODS
    if n_seeds is None:
        n_seeds = 2
    if k is None:
        k = K
    if alpha is None:
        alpha = ALPHA
    if test_frac is None:
        test_frac = TEST_FRAC
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")

    os.makedirs(output_dir, exist_ok=True)

    total_runs = len(methods) * n_seeds
    run_idx = 0
    all_results = []
    for m_name in methods:
        for seed in range(n_seeds):
            run_idx += 1
            print(f"[{run_idx}/{total_runs}] {m_name} seed={seed}...")
            result = measure_method_runtime(
                dataset_name, m_name, seed=seed, k=k, alpha=alpha, test_frac=test_frac
            )
            all_results.append(result)
            print(f"  -> {result['runtime_seconds']:.3f}s")

    df = pd.DataFrame(all_results)

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"runtime_{dataset_name}_{timestamp}.csv")
    df.to_csv(csv_path, index=False)

    plot_runtime_bar_chart(df, output_dir, dataset_name, timestamp)
    summary = generate_summary_table(df, output_dir, dataset_name, timestamp)

    return df, summary


def plot_runtime_bar_chart(df, output_dir, dataset_name, timestamp):
    """Generate runtime bar chart."""
    method_means = df.groupby("method")["runtime_seconds"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(method_means)))
    bars = ax.barh(
        method_means.index, method_means.values, color=colors, edgecolor="black", linewidth=0.5
    )

    for bar, val in zip(bars, method_means.values):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}s",
            va="center",
            fontsize=9,
        )

    ax.set_xlabel("Mean Runtime (seconds)", fontsize=11)
    ax.set_ylabel("Method", fontsize=11)
    ax.set_title(f"Runtime Comparison — {dataset_name}", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, method_means.max() * 1.2)
    fig.tight_layout()

    pdf_path = os.path.join(output_dir, f"runtime_chart_{dataset_name}_{timestamp}.pdf")
    png_path = os.path.join(output_dir, f"runtime_chart_{dataset_name}_{timestamp}.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def generate_summary_table(df, output_dir, dataset_name, timestamp):
    """Generate summary table and save as CSV and text."""
    summary = df.groupby("method").agg(
        mean_runtime=("runtime_seconds", "mean"),
        std_runtime=("runtime_seconds", "std"),
        min_runtime=("runtime_seconds", "min"),
        max_runtime=("runtime_seconds", "max"),
    )
    summary = summary.round(4)

    csv_path = os.path.join(output_dir, f"runtime_summary_{dataset_name}_{timestamp}.csv")
    summary.to_csv(csv_path)

    txt_path = os.path.join(output_dir, f"runtime_summary_{dataset_name}_{timestamp}.txt")
    with open(txt_path, "w") as f:
        f.write(f"Runtime Summary — {dataset_name}\n")
        f.write("=" * 60 + "\n\n")
        f.write(summary.to_string())
        f.write("\n\n")
        fastest = summary["mean_runtime"].idxmin()
        slowest = summary["mean_runtime"].idxmax()
        f.write(f"Fastest method: {fastest} ({summary.loc[fastest, 'mean_runtime']:.4f}s)\n")
        f.write(f"Slowest method: {slowest} ({summary.loc[slowest, 'mean_runtime']:.4f}s)\n")

    return summary


if __name__ == "__main__":
    df, summary = run_runtime_benchmark("Synthetic", n_seeds=2)
    print("Runtime benchmark complete")
    print(summary)