import numpy as np
import networkx as nx


def _random_walk(G, start_node, walk_length):
    walk = [start_node]
    while len(walk) < walk_length:
        current = walk[-1]
        neighbors = list(G.neighbors(current))
        if not neighbors:
            break
        next_node = neighbors[np.random.randint(len(neighbors))]
        walk.append(next_node)
    return walk


def _generate_walks(G, num_walks, walk_length):
    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        np.random.shuffle(nodes)
        for node in nodes:
            walk = _random_walk(G, node, walk_length)
            walks.append(walk)
    return walks


def _skipgram_train(walks, vocab_size, embed_dim, window_size, num_steps, learning_rate):
    embeddings = np.random.randn(vocab_size, embed_dim) * 0.01
    for step in range(num_steps):
        np.random.shuffle(walks)
        for walk in walks:
            for i, center in enumerate(walk):
                start = max(0, i - window_size)
                end = min(len(walk), i + window_size + 1)
                for j in range(start, end):
                    if i == j:
                        continue
                    target = walk[j]
                    score = np.dot(embeddings[center], embeddings[target])
                    prob = 1.0 / (1.0 + np.exp(-score))
                    error = prob - 1.0
                    embeddings[center] -= learning_rate * error * embeddings[target]
                    embeddings[target] -= learning_rate * error * embeddings[center]
    return embeddings


def score_deepwalk(A, walk_length=10, num_walks=10, embed_dim=64, window_size=2,
                    num_steps=100, learning_rate=0.01, seed=42):
    """DeepWalk link prediction score matrix.

    Parameters
    ----------
    A : np.ndarray
        Symmetric binary adjacency matrix.
    walk_length : int, default=10
        Length of each random walk.
    num_walks : int, default=10
        Number of random walks per node.
    embed_dim : int, default=64
        Dimension of node embeddings.
    window_size : int, default=2
        Context window size for SkipGram training.
    num_steps : int, default=100
        Number of SkipGram training steps.
    learning_rate : float, default=0.01
        Learning rate for SkipGram training.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    scores : np.ndarray
        DeepWalk similarity score matrix of shape (n_nodes, n_nodes).
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    G = nx.from_numpy_array(A)

    walks = _generate_walks(G, num_walks, walk_length)

    embeddings = _skipgram_train(
        walks, n, embed_dim, window_size, num_steps, learning_rate
    )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = embeddings / norms
    scores = normalized @ normalized.T
    return scores