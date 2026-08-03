import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path


def plot_sensitivity(df, param_name, output_dir):
    """Generate publication-quality sensitivity plots."""
    os.makedirs(output_dir, exist_ok=True)

    layers = sorted(df["layer"].unique())
    param_values = sorted(df[param_name].unique())

    fig, axes = plt.subplots(1, len(layers), figsize=(5 * len(layers), 4), sharey=True)
    if len(layers) == 1:
        axes = [axes]

    for ax, layer in zip(axes, layers):
        layer_df = df[df["layer"] == layer]
        for method_label, group in layer_df.groupby("method"):
            ax.plot(
                group[param_name],
                group["gain"],
                marker="o",
                label=method_label,
                linewidth=2,
                markersize=6,
            )
            ax.set_xlabel(param_name, fontsize=11)
            ax.set_ylabel("Gain (CLC - Baseline)", fontsize=11)
            ax.set_title(layer, fontsize=12, fontweight="bold")
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9, framealpha=0.9)

    fig.suptitle(f"Sensitivity to {param_name}", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = os.path.join(output_dir, f"sensitivity_{param_name}_{timestamp}.pdf")
    png_path = os.path.join(output_dir, f"sensitivity_{param_name}_{timestamp}.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def plot_all_sweeps(output_dir=None):
    """Generate all sensitivity plots from saved CSV files."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")

    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    csv_files = sorted(Path(output_dir).glob("*.csv"))
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        if "k" in df.columns:
            plot_sensitivity(df, "k", plots_dir)
        if "alpha" in df.columns:
            plot_sensitivity(df, "alpha", plots_dir)
        if "compat_thresh" in df.columns:
            plot_sensitivity(df, "compat_thresh", plots_dir)
        if "rel_threshold" in df.columns:
            plot_sensitivity(df, "rel_threshold", plots_dir)

    return plots_dir


if __name__ == "__main__":
    plot_all_sweeps()