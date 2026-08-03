import numpy as np


def load_synthetic_dataset(n_nodes=29, n_layers=3, density=0.15, seed=42):
    """Generates a synthetic multiplex graph for offline runtime benchmarking.

    Parameters
    ----------
    n_nodes : int, default=29
        Number of nodes per layer (matches Vickers dataset size).
    n_layers : int, default=3
        Number of layers in the multiplex graph.
    density : float, default=0.15
        Edge density for each layer.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    layers : list of np.ndarray
        Adjacency matrices of layers.
    names : list of str
        Layer identifiers.
    """
    rng = np.random.default_rng(seed)
    layers = []
    names = []
    for i in range(n_layers):
        A = rng.random((n_nodes, n_nodes)) < density
        A = np.triu(A, 1)
        A = A + A.T
        A = A.astype(np.float64)
        layers.append(A)
        names.append(f"L{i+1}")
    return layers, names