from datasets.loader import (
    load_comune_multiplex,
    load_netzschleuder_multiplex,
    load_email_eu_departments,
    load_twitch_ego_sample,
)
from datasets.synthetic import SYNTHETIC_REGISTRY, HETEROGENEOUS_SYNTHETIC_REGISTRY

# Real-world datasets. `filename` is a locally committed copy under datasets/data/
# (the reproducibility-safe path); `url` is a fallback source used only if that
# file is ever missing, validated against `md5` before being trusted or cached.
DATASET_REGISTRY = {
    "Vickers": {
        "loader": load_comune_multiplex,
        "filename": "Vickers-Chan-7thGraders_Multiplex_Social.zip",
        "n_nodes": 29,
        "url": "https://ndownloader.figshare.com/files/37779483",
        "expected_md5": "e40d260ef721c6b9085068c5c757d50f",
    },
    "CElegans": {
        "loader": load_comune_multiplex,
        "filename": "CElegans_Multiplex_Neuronal.zip",
        "n_nodes": 279,
        "url": "https://ndownloader.figshare.com/files/37779459",
        "expected_md5": "b7323bd9259f5a09d5649d2588a5780d",
    },
    "CKM": {
        "loader": load_comune_multiplex,
        "filename": "CKM-Physicians-Innovation_Multiplex_Social.zip",
        "n_nodes": 246,
        "url": "https://ndownloader.figshare.com/files/38189499",
        "expected_md5": "0421a54a468563914ca82aece8d4e7a6",
    },
    "Kapferer": {
        "loader": load_comune_multiplex,
        "filename": "Kapferer-Tailor-Shop_Multiplex_Social.zip",
        "n_nodes": 39,
        "url": "https://ndownloader.figshare.com/files/37779447",
        "expected_md5": "68b25184026e59f14491a9f7b491887c",
    },
    "LondonTransport": {
        "loader": load_netzschleuder_multiplex,
        "filename": "London_Transport_Netzschleuder.zip",
        "n_nodes": 369,
        "url": "https://networks.skewed.de/net/london_transport/files/london_transport.csv.zip",
        "expected_md5": "75f0577e079081fec2b9a24ae11552b5",
    },
    # Drosophila_Multiplex_Genetic (1198 nodes, 4 layers, as originally reported)
    # is EXCLUDED: the original host (manliodedomenico.com) now blocks automated
    # downloads and no verified mirror with matching node/layer counts was found.
    # See README data provenance notes.
    # Real heterogeneous multilayer network: SNAP Email-Eu-core, one layer per
    # department's internal email subnetwork. Layers have entirely disjoint
    # node populations (every person belongs to exactly one department) --
    # unlike every dataset above, there is no node correspondence across
    # layers. All 19 departments meeting the pre-existing size filter are
    # used; none are hand-selected.
    "EmailEU-Departments": {
        "loader": load_email_eu_departments,
        "edges_filename": "email-Eu-core.txt.gz",
        "labels_filename": "email-Eu-core-department-labels.txt.gz",
        "min_nodes": 15,
        "min_edges": 30,
    },
    # Second, independent real heterogeneous multilayer network, different
    # domain (social/gaming vs. organizational email): a pre-specified
    # (first 20 by ID, chosen before any modelling) sample of SNAP Twitch
    # ego-networks. Each layer is one user's disjoint local friend circle.
    "TwitchEgo-Sample": {
        "loader": load_twitch_ego_sample,
        "filename": "twitch_ego_sample.json",
    },
}

for _name, _cfg in SYNTHETIC_REGISTRY.items():
    DATASET_REGISTRY[_name] = _cfg

for _name, _cfg in HETEROGENEOUS_SYNTHETIC_REGISTRY.items():
    DATASET_REGISTRY[_name] = _cfg

# Datasets whose layers have NO real node correspondence, by construction --
# each layer is an independently-realised, disjoint population. This must be
# decided from dataset identity, not from comparing layer sizes: several
# heterogeneous synthetic conditions (e.g. SBM-Hetero-Random-Dense) generate
# every layer at the same size for experiment-design reasons, even though the
# populations are entirely unrelated. Inferring correspondence from
# `len(set(shapes)) == 1` therefore silently misclassifies those conditions
# as corresponding, wrongly admitting the node-level naive/combined
# candidates. See paper §3.2 Step 5 and the Limitations discussion.
NO_CORRESPONDENCE_DATASETS = frozenset(
    {"EmailEU-Departments", "TwitchEgo-Sample"} | set(HETEROGENEOUS_SYNTHETIC_REGISTRY.keys())
)


def has_node_correspondence(name):
    """Whether dataset `name`'s layers share real node identity (multiplex,
    same-population) vs. being disjoint by construction (heterogeneous)."""
    return name not in NO_CORRESPONDENCE_DATASETS


def load_dataset(name):
    """Loads dataset layers and layer names by name from registry."""
    if name not in DATASET_REGISTRY:
        raise KeyError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}"
        )
    entry = dict(DATASET_REGISTRY[name])
    loader_fn = entry.pop("loader")
    return loader_fn(**entry)


def get_dataset(name):
    """Clean API: loads dataset layers and layer names by name from registry."""
    return load_dataset(name)
