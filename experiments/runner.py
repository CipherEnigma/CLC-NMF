import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import numpy as np
import pandas as pd
from datasets.registry import load_dataset
from datasets.splitter import train_test_split_graph
from evaluation.metrics import evaluate
from methods.registry import get_method


def run_experiment(dataset_name, method_name, seed=42, k=6, alpha=0.25, test_frac=0.10):
    """Run one experiment: load dataset, apply method, evaluate, return metrics and runtime."""
    start = time.time()

    layers, names = load_dataset(dataset_name)
    method = get_method(method_name, k=k, alpha=alpha, seed=seed)

    results = []
    for i, A in enumerate(layers):
        rng = np.random.default_rng(seed)
        train, test_edges = train_test_split_graph(A, test_frac=test_frac, rng=rng)

        if hasattr(method, "fit_predict"):
            scores = method.fit_predict(train)
        else:
            scores = method(train)

        es = seed * 1000 + i
        auc, ap = evaluate(A, test_edges, scores, seed=es)
        runtime = time.time() - start

        results.append(
            {
                "dataset": dataset_name,
                "layer": names[i] if names else f"L{i+1}",
                "method": method_name,
                "seed": seed,
                "k": k,
                "alpha": alpha,
                "auc": auc,
                "ap": ap,
                "runtime": runtime,
            }
        )

    return pd.DataFrame(results)