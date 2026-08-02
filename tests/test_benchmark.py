import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd

from experiments.benchmark import run_benchmark_on_layers

def test_full_benchmark_pipeline():
    # 3 synthetic graph layers (Vickers sized 29x29)
    np.random.seed(42)
    layers = []
    for _ in range(3):
        A = np.random.randint(0, 2, size=(29, 29))
        A = np.triu(A, 1)
        A = A + A.T
        layers.append(A)

    df, acc = run_benchmark_on_layers(layers, n_seeds=5, k=5, alpha=0.25, test_frac=0.10)

    assert len(df) == 3, f"Expected 3 layer rows, got {len(df)}"
    assert "CLC" in df.columns
    assert "StdNMF" in df.columns
    assert "CN" in df.columns
    assert "Jaccard" in df.columns
    assert "AA" in df.columns

    print("\n--- Benchmark Pipeline Test Results ---")
    print(df[["layer", "CN", "Jaccard", "AA", "StdNMF", "CLC", "gain", "sig"]].to_string(index=False))
    print("\nSUCCESS: End-to-end modular benchmark pipeline executed and verified!")


if __name__ == "__main__":
    test_full_benchmark_pipeline()
