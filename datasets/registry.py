from datasets.loader import load_comune_multiplex
from datasets.synthetic import load_synthetic_dataset

DATASET_REGISTRY = {
    "Vickers": {
        "url": "https://manliodedomenico.com/data/Vickers-Chan-7thGraders_Multiplex_Social.zip",
        "n_nodes": 29,
        "loader": load_comune_multiplex,
    },
    "CElegans": {
        "url": "https://manliodedomenico.com/data/CElegans_Multiplex_Neuronal.zip",
        "n_nodes": 279,
        "loader": load_comune_multiplex,
    },
    "CKM": {
        "url": "https://manliodedomenico.com/data/CKM-Physicians-Innovation_Multiplex_Social.zip",
        "n_nodes": 246,
        "loader": load_comune_multiplex,
    },
    "LondonTransport": {
        "url": "https://manliodedomenico.com/data/London_Multiplex_Transport.zip",
        "n_nodes": 369,
        "loader": load_comune_multiplex,
    },
    "Drosophila": {
        "url": "https://manliodedomenico.com/data/Drosophila_Multiplex_Genetic.zip",
        "n_nodes": 1198,
        "loader": load_comune_multiplex,
    },
    "Synthetic": {
        "loader": load_synthetic_dataset,
    },
}


def load_dataset(name):
    """Loads dataset layers and layer names by name from registry."""
    if name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}"
        )
    entry = DATASET_REGISTRY[name]
    loader_fn = entry["loader"]
    kwargs = {}
    if "url" in entry:
        kwargs["url"] = entry["url"]
    if "n_nodes" in entry:
        kwargs["n_nodes"] = entry["n_nodes"]
    return loader_fn(**kwargs)


def get_dataset(name):
    """Clean API: loads dataset layers and layer names by name from registry."""
    return load_dataset(name)
