import numpy as np


def _community_labels(n_nodes, n_communities, rng):
    """Balanced random assignment of nodes to communities."""
    base = np.tile(np.arange(n_communities), n_nodes // n_communities + 1)[:n_nodes]
    rng.shuffle(base)
    return base


def _degree_correction(n_nodes, degree_dist, rng, power_law_exponent=2.5):
    """Per-node degree-correction factor theta_i, normalised to mean 1.

    'poisson' gives every node the same expected degree (classic random/ER-like
    block model). 'powerlaw' draws theta from a Pareto tail so a few hub nodes
    carry most of the connectivity, matching scale-free real networks.
    """
    if degree_dist == "poisson":
        return np.ones(n_nodes)
    if degree_dist == "powerlaw":
        u = rng.random(n_nodes)
        theta = (1.0 - u) ** (-1.0 / (power_law_exponent - 1.0))
        theta = np.clip(theta, 1.0, np.percentile(theta, 99) + 1e-9)
        return theta / theta.mean()
    raise ValueError(f"Unknown degree_dist '{degree_dist}', expected 'poisson' or 'powerlaw'")


def generate_dc_sbm_layer(
    n_nodes,
    n_communities,
    target_density,
    degree_dist="poisson",
    mixing=0.15,
    power_law_exponent=2.5,
    community_labels=None,
    theta=None,
    seed=None,
):
    """Generates one layer from a degree-corrected stochastic block model.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    n_communities : int
        Number of planted communities.
    target_density : float
        Desired overall edge density (controls sparse vs dense regime).
    degree_dist : {'poisson', 'powerlaw'}
        Within-block degree distribution shape ('random' vs scale-free).
    mixing : float, default=0.15
        Fraction controlling between-community connection strength relative
        to within-community (smaller = cleaner, more separable communities).
    power_law_exponent : float, default=2.5
        Tail exponent when degree_dist='powerlaw'.
    community_labels : np.ndarray, optional
        Reuse an existing label assignment (so multiple layers can share, or
        partially share, the same planted community structure).
    seed : int, optional
        Random seed.

    Returns
    -------
    A : np.ndarray
        Symmetric binary adjacency matrix.
    labels : np.ndarray
        Ground-truth community label per node.
    """
    rng = np.random.default_rng(seed)
    if community_labels is None:
        community_labels = _community_labels(n_nodes, n_communities, rng)

    if theta is None:
        theta = _degree_correction(n_nodes, degree_dist, rng, power_law_exponent)

    same_block = community_labels[:, None] == community_labels[None, :]
    omega = np.where(same_block, 1.0, mixing)
    raw_P = theta[:, None] * theta[None, :] * omega
    np.fill_diagonal(raw_P, 0.0)

    off_diag_mean = raw_P.sum() / (n_nodes * (n_nodes - 1))
    scale = target_density / (off_diag_mean + 1e-12)
    P = np.clip(raw_P * scale, 0.0, 1.0)

    upper = np.triu(rng.random((n_nodes, n_nodes)) < P, k=1)
    A = (upper + upper.T).astype(np.float64)
    return A, community_labels


def generate_multiplex_sbm(
    n_nodes=200,
    n_communities=5,
    layer_densities=(0.12, 0.12, 0.02, 0.02),
    degree_dist="poisson",
    mixing=0.15,
    geometry_similarity=1.0,
    power_law_exponent=2.5,
    seed=None,
):
    """Generates a synthetic multiplex network with planted, transferable community geometry.

    All layers share the same base community partition (the object CLC-NMF is
    meant to transfer); `geometry_similarity` controls what fraction of nodes
    keep that shared assignment per layer versus being reassigned to an
    independent random community, letting layer geometry diverge in a
    controlled way (operationalises Proposition 4: bounded perturbation vs.
    layer similarity).

    Parameters
    ----------
    n_nodes : int, default=200
    n_communities : int, default=5
    layer_densities : sequence of float
        One target density per layer; e.g. two higher values (reliable/dense)
        followed by two lower values (sparse/unreliable) mirrors the
        real-world story of a dense layer helping a sparse one.
    degree_dist : {'poisson', 'powerlaw'}
    mixing : float, default=0.15
    geometry_similarity : float in [0, 1], default=1.0
        1.0 = all layers share identical planted communities;
        lower values independently reshuffle a growing fraction of node
        labels per layer.
    power_law_exponent : float, default=2.5
    seed : int, optional

    Returns
    -------
    layers : list of np.ndarray
    names : list of str
    """
    rng = np.random.default_rng(seed)
    base_labels = _community_labels(n_nodes, n_communities, rng)
    base_theta = _degree_correction(n_nodes, degree_dist, rng, power_law_exponent)

    layers, names = [], []
    for i, density in enumerate(layer_densities):
        if geometry_similarity >= 1.0:
            labels_i = base_labels
            theta_i = base_theta
        else:
            labels_i = base_labels.copy()
            theta_i = base_theta.copy()
            n_reshuffle = int(round((1.0 - geometry_similarity) * n_nodes))
            if n_reshuffle > 0:
                idx = rng.choice(n_nodes, n_reshuffle, replace=False)
                labels_i[idx] = rng.integers(0, n_communities, n_reshuffle)
                # Node-level importance (hub identity) decorrelates alongside
                # community membership: permute theta only among the same
                # reshuffled nodes, so real multiplex networks' tendency for
                # important nodes to stay important across layers is modelled
                # (and controllably broken) by the same similarity knob.
                theta_i[idx] = rng.permutation(theta_i[idx])

        A, _ = generate_dc_sbm_layer(
            n_nodes=n_nodes,
            n_communities=n_communities,
            target_density=density,
            degree_dist=degree_dist,
            mixing=mixing,
            power_law_exponent=power_law_exponent,
            community_labels=labels_i,
            theta=theta_i,
            seed=None if seed is None else seed * 1000 + i,
        )
        layers.append(A)
        names.append(f"L{i+1}")
    return layers, names


def generate_multiplex_sbm_heterogeneous(
    layer_n_nodes=(150, 150, 40, 40),
    n_communities=5,
    layer_densities=(0.12, 0.12, 0.02, 0.02),
    degree_dist="poisson",
    mixing=0.15,
    power_law_exponent=2.5,
    seed=None,
):
    """Generates a heterogeneous multiplex network: each layer has its own,
    disjoint node population (different sizes, no node correspondence
    whatsoever), but every layer is drawn from a block model sharing the
    same community-affinity *shape* (same K, same mixing), which is what
    makes their community geometry genuinely comparable and transferable
    despite having zero shared nodes.

    This is the regime a naive node-level baseline cannot even be
    evaluated on (there is no correspondence to average node-pair scores
    over) -- and specifically the regime CLC-NMF's node-invariant Gram
    transfer is designed for.

    Parameters
    ----------
    layer_n_nodes : sequence of int
        Node count per layer; layers are entirely disjoint populations.
    n_communities : int, default=5
    layer_densities : sequence of float
        One target density per layer.
    degree_dist : {'poisson', 'powerlaw'}
    mixing : float, default=0.15
    power_law_exponent : float, default=2.5
    seed : int, optional

    Returns
    -------
    layers : list of np.ndarray
    names : list of str
    """
    layers, names = [], []
    for i, (n_i, density) in enumerate(zip(layer_n_nodes, layer_densities)):
        A, _ = generate_dc_sbm_layer(
            n_nodes=n_i,
            n_communities=n_communities,
            target_density=density,
            degree_dist=degree_dist,
            mixing=mixing,
            power_law_exponent=power_law_exponent,
            seed=None if seed is None else seed * 1000 + i,
        )
        layers.append(A)
        names.append(f"L{i+1}")
    return layers, names


# Named synthetic benchmark suite: {random, power-law} degree distributions,
# each crossed with a mixed (dense-helps-sparse), all-dense, and all-sparse
# density regime. Mirrors the real-dataset story (e.g. London L1 dense tube
# helping sparse L2/L3) while giving clean, ground-truth-controlled cases
# for when transfer should and should not help.
SYNTHETIC_REGISTRY = {
    "SBM-Random-Mixed": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.02, 0.02),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 42,
    },
    "SBM-Random-Dense": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.12, 0.12),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 43,
    },
    "SBM-Random-Sparse": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.02, 0.02, 0.02, 0.02),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 44,
    },
    "SBM-PowerLaw-Mixed": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.02, 0.02),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 45,
    },
    "SBM-PowerLaw-Dense": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.12, 0.12),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 46,
    },
    "SBM-PowerLaw-Sparse": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.02, 0.02, 0.02, 0.02),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 47,
    },
}

# Heterogeneous-node-set suite: layers have entirely disjoint node
# populations of different sizes (no node correspondence at all). The naive
# node-level baseline cannot be evaluated here; only the Gram-geometry
# candidate exists. This is the regime CLC-NMF's design is actually for --
# now the paper's centerpiece, so sized for real statistical power (larger
# layers than the original proof-of-concept version) and mirroring the full
# {random, power-law} x {mixed, dense, sparse} structure of the homogeneous
# suite for a direct, like-for-like comparison between the two regimes.
HETEROGENEOUS_SYNTHETIC_REGISTRY = {
    "SBM-Hetero-Random-Mixed": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (250, 250, 100, 100),
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.02, 0.02),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 542,
    },
    "SBM-Hetero-Random-Dense": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (200, 200, 200, 200),
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.12, 0.12),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 543,
    },
    "SBM-Hetero-Random-Sparse": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (100, 100, 100, 100),
        "n_communities": 5,
        "layer_densities": (0.02, 0.02, 0.02, 0.02),
        "degree_dist": "poisson",
        "mixing": 0.15,
        "seed": 544,
    },
    "SBM-Hetero-PowerLaw-Mixed": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (250, 250, 100, 100),
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.02, 0.02),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 545,
    },
    "SBM-Hetero-PowerLaw-Dense": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (200, 200, 200, 200),
        "n_communities": 5,
        "layer_densities": (0.12, 0.12, 0.12, 0.12),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 546,
    },
    "SBM-Hetero-PowerLaw-Sparse": {
        "loader": generate_multiplex_sbm_heterogeneous,
        "layer_n_nodes": (100, 100, 100, 100),
        "n_communities": 5,
        "layer_densities": (0.02, 0.02, 0.02, 0.02),
        "degree_dist": "powerlaw",
        "mixing": 0.15,
        "seed": 547,
    },
}

# Robustness check, disclosed in the paper's limitations/sensitivity
# discussion: a stronger-community-separation variant (mixing=0.08) was also
# tried. It did NOT improve results — it raised per-layer baseline AUC
# enough to shrink the reliability gap the transfer mechanism depends on,
# and produced significantly *negative* transfer on SBM-Random-Mixed's
# sparse layers. Kept here for reproducibility of that reported finding,
# not used as the primary synthetic configuration above.
SYNTHETIC_ROBUSTNESS_CHECK = {
    "SBM-Random-Mixed-StrongSep": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.10, 0.10, 0.012, 0.012),
        "degree_dist": "poisson",
        "mixing": 0.08,
        "seed": 142,
    },
    "SBM-PowerLaw-Mixed-StrongSep": {
        "loader": generate_multiplex_sbm,
        "n_nodes": 200,
        "n_communities": 5,
        "layer_densities": (0.10, 0.10, 0.012, 0.012),
        "degree_dist": "powerlaw",
        "mixing": 0.08,
        "seed": 145,
    },
}
