from methods.standard_nmf import StandardNMF
from methods.clc.model import CLCNMF
from methods.cn import score_common_neighbors
from methods.jaccard import score_jaccard
from methods.aa import score_adamic_adar

_METHOD_REGISTRY = {
    "std_nmf": StandardNMF,
    "clc_nmf": CLCNMF,
    "cn": lambda **kwargs: score_common_neighbors,
    "jaccard": lambda **kwargs: score_jaccard,
    "aa": lambda **kwargs: score_adamic_adar,
}


def register_method(name, method_cls):
    """Registers a new method class or factory under a string name."""
    _METHOD_REGISTRY[name.lower()] = method_cls


def get_method(name, **kwargs):
    """Retrieves and instantiates a registered method by name with kwargs."""
    name_key = name.lower()
    if name_key not in _METHOD_REGISTRY:
        raise KeyError(
            f"Unknown method '{name}'. Registered methods: {list(_METHOD_REGISTRY.keys())}"
        )
    factory = _METHOD_REGISTRY[name_key]
    return factory(**kwargs)
