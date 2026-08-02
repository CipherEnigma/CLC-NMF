import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.registry import load_dataset
from experiments.benchmark import run_benchmark_on_layers


def test_vickers_small_dataset_benchmark():
    print("\n--- Running Small Benchmark on Vickers Dataset (n=29) ---")
    layers, names = load_dataset("Vickers")
    print(f"Loaded Vickers dataset: {len(layers)} layers ({names}), n={layers[0].shape[0]}")

    df, _ = run_benchmark_on_layers(layers, n_seeds=5, k=5, alpha=0.25, test_frac=0.10)

    print("\nVickers Benchmark Numerical Results:")
    print(df[["layer", "CN", "Jaccard", "AA", "StdNMF", "CLC", "gain", "sig"]].to_string(index=False))

    assert len(df) == len(layers)
    for col in ["CN", "Jaccard", "AA", "StdNMF", "CLC"]:
        assert df[col].between(0.0, 1.0).all(), f"Values in {col} outside [0, 1] range"

    print("\nSUCCESS: Small Vickers dataset benchmark executed and numerical outputs verified!")


if __name__ == "__main__":
    test_vickers_small_dataset_benchmark()
