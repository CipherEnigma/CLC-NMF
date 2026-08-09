import os
import hashlib
import urllib.request
import ssl
import zipfile
import gzip
import io
import numpy as np
from collections import defaultdict


class DatasetIntegrityError(Exception):
    """Raised when a cached or downloaded dataset file is not a valid, expected archive."""


def _data_dir():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))


def _verify_zip(data, expected_md5=None, source_desc=""):
    """Validates that `data` is a real zip archive and (optionally) matches a checksum.

    Raises DatasetIntegrityError with a clear message instead of silently
    caching or parsing garbage (e.g. an HTML error/CAPTCHA page).
    """
    if len(data) < 4 or data[:2] != b"PK":
        preview = data[:200].decode("utf-8", errors="replace")
        raise DatasetIntegrityError(
            f"Expected a zip archive from {source_desc}, but got non-zip content "
            f"(first bytes: {preview!r}). The source may be down, rate-limited, or "
            f"blocking automated requests."
        )
    if expected_md5 is not None:
        actual = hashlib.md5(data).hexdigest()
        if actual != expected_md5:
            raise DatasetIntegrityError(
                f"Checksum mismatch for {source_desc}: expected {expected_md5}, got {actual}."
            )


def _load_local_or_fetch(filename, url=None, expected_md5=None, cache_dir=None):
    """Returns raw bytes for a dataset archive.

    Prefers a locally committed copy in datasets/data/ (the reproducibility-safe
    path: no network access needed during review). Falls back to `url` only if
    the local file is missing, and validates whatever is fetched before caching it.
    """
    if cache_dir is None:
        cache_dir = _data_dir()
    local_path = os.path.join(cache_dir, filename)

    if os.path.exists(local_path):
        with open(local_path, "rb") as f:
            data = f.read()
        _verify_zip(data, expected_md5, source_desc=f"local file {local_path}")
        return data

    if url is None:
        raise DatasetIntegrityError(
            f"No local copy of {filename} found in {cache_dir} and no fallback URL provided."
        )

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        },
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        data = r.read()

    _verify_zip(data, expected_md5, source_desc=f"download from {url}")

    os.makedirs(cache_dir, exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(data)
    return data


def load_comune_multiplex(filename, n_nodes, url=None, expected_md5=None, cache_dir=None):
    """Loads a CoMuNe-lab-format multiplex dataset (layer node1 node2 [weight] .edges file).

    Parameters
    ----------
    filename : str
        Local cache filename under datasets/data/ (e.g. "Kapferer-Tailor-Shop_Multiplex_Social.zip").
    n_nodes : int
        Expected total number of nodes across layers.
    url : str, optional
        Fallback download URL, used only if no local copy exists.
    expected_md5 : str, optional
        Known-good checksum to validate the archive against.
    cache_dir : str, optional
        Local directory path to store/read cached .zip files. Defaults to datasets/data.

    Returns
    -------
    layers : list of np.ndarray
        Adjacency matrices of layers with edge_count >= 10.
    names : list of str
        Layer identifiers.
    """
    data = _load_local_or_fetch(filename, url=url, expected_md5=expected_md5, cache_dir=cache_dir)

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        mult = [f for f in zf.namelist() if "multiplex.edges" in f.lower()]
        if not mult:
            mult = [
                f
                for f in zf.namelist()
                if f.endswith(".edges") and "layers" not in f.lower()
            ]
        content = zf.read(mult[0]).decode()

    layer_edges = {}
    for line in content.strip().split("\n"):
        parts = line.strip().split()
        if len(parts) >= 3:
            try:
                lid = int(parts[0])
                u, v = int(parts[1]) - 1, int(parts[2]) - 1
                layer_edges.setdefault(lid, []).append((u, v))
            except Exception:
                continue

    layers, names = [], []
    for lid in sorted(layer_edges.keys()):
        A = np.zeros((n_nodes, n_nodes))
        for u, v in layer_edges[lid]:
            if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
                A[u, v] = A[v, u] = 1
        ec = int(A.sum() // 2)
        if ec >= 10:
            layers.append(A)
            names.append(f"L{lid}")
    return layers, names


def load_netzschleuder_multiplex(filename, n_nodes, url=None, expected_md5=None, cache_dir=None):
    """Loads a Netzschleuder-format multiplex dataset (edges.csv with source,target,weight,layer).

    Node indices in this format are already 0-indexed.

    Parameters
    ----------
    filename : str
        Local cache filename under datasets/data/.
    n_nodes : int
        Expected total number of nodes.
    url : str, optional
        Fallback download URL, used only if no local copy exists.
    expected_md5 : str, optional
        Known-good checksum to validate the archive against.
    cache_dir : str, optional
        Local directory path to store/read cached .zip files. Defaults to datasets/data.

    Returns
    -------
    layers : list of np.ndarray
        Adjacency matrices of layers with edge_count >= 10.
    names : list of str
        Layer identifiers.
    """
    data = _load_local_or_fetch(filename, url=url, expected_md5=expected_md5, cache_dir=cache_dir)

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        content = zf.read("edges.csv").decode()

    layer_edges = defaultdict(list)
    for line in content.strip().split("\n"):
        if line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            u, v = int(parts[0]), int(parts[1])
            lid = int(parts[3])
            layer_edges[lid].append((u, v))
        except ValueError:
            continue

    layers, names = [], []
    for lid in sorted(layer_edges.keys()):
        A = np.zeros((n_nodes, n_nodes))
        for u, v in layer_edges[lid]:
            if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
                A[u, v] = A[v, u] = 1
        ec = int(A.sum() // 2)
        if ec >= 10:
            layers.append(A)
            names.append(f"L{lid}")
    return layers, names


def build_dept_networks(edges, node_dept, min_nodes=15, min_edges=30):
    """Builds undirected within-department adjacency matrices for SNAP Email-Eu network."""
    dept_nodes = defaultdict(set)
    for n, d in node_dept.items():
        dept_nodes[d].add(n)

    dept_edges = defaultdict(list)
    for u, v in edges:
        if node_dept.get(u) == node_dept.get(v):
            dept_edges[node_dept[u]].append((u, v))

    nets = {}
    for d, mem in dept_nodes.items():
        mem = sorted(mem)
        nmap = {x: i for i, x in enumerate(mem)}
        n = len(mem)
        A = np.zeros((n, n))
        for u, v in dept_edges[d]:
            if u in nmap and v in nmap:
                A[nmap[u], nmap[v]] = A[nmap[v], nmap[u]] = 1
        ec = int(A.sum() // 2)
        if n >= min_nodes and ec >= min_edges:
            nets[d] = {"A": A, "n": n, "edges": ec, "density": A.sum() / (n * n)}
    return nets


def load_email_eu_departments(
    edges_filename="email-Eu-core.txt.gz",
    labels_filename="email-Eu-core-department-labels.txt.gz",
    min_nodes=15,
    min_edges=30,
    cache_dir=None,
):
    """Loads SNAP Email-Eu-core as a genuinely heterogeneous multilayer network:
    each department's internal email subnetwork is one layer, with entirely
    disjoint node populations across layers (every person belongs to exactly
    one department) -- unlike the multiplex CoMuNe datasets, there is no
    node correspondence between layers at all.

    All departments meeting the (pre-existing, outcome-independent) size
    filter are used as layers; none are hand-selected, to avoid any cherry-
    picking of favourable layers.

    Parameters
    ----------
    edges_filename : str
        Local cache filename for the gzip-compressed edge list.
    labels_filename : str
        Local cache filename for the gzip-compressed department labels.
    min_nodes : int, default=15
        Minimum department size to include as a layer.
    min_edges : int, default=30
        Minimum within-department edge count to include as a layer.
    cache_dir : str, optional
        Local directory to read cached files from. Defaults to datasets/data.

    Returns
    -------
    layers : list of np.ndarray
        One adjacency matrix per qualifying department, sorted by department id.
    names : list of str
        Department identifiers, e.g. "Dept4".
    """
    if cache_dir is None:
        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))

    with gzip.open(os.path.join(cache_dir, edges_filename), "rt") as f:
        edges_raw = f.read()
    with gzip.open(os.path.join(cache_dir, labels_filename), "rt") as f:
        labels_raw = f.read()

    edges = []
    for line in edges_raw.strip().split("\n"):
        if line.startswith("#"):
            continue
        u, v = map(int, line.split())
        if u != v:
            edges.append((u, v))

    node_dept = {}
    for line in labels_raw.strip().split("\n"):
        if line.startswith("#"):
            continue
        n, d = map(int, line.split())
        node_dept[n] = d

    nets = build_dept_networks(edges, node_dept, min_nodes=min_nodes, min_edges=min_edges)

    layers, names = [], []
    for d in sorted(nets.keys()):
        layers.append(nets[d]["A"])
        names.append(f"Dept{d}")
    return layers, names


def load_twitch_ego_sample(filename="twitch_ego_sample.json", cache_dir=None):
    """Loads a second real heterogeneous multilayer network: a pre-specified
    sample of Twitch user ego-networks (SNAP twitch_ego_nets), each with an
    entirely disjoint node population (each ego-network is one user's local
    friend circle -- node indices are local to each network and share no
    identity across networks).

    The sample is the first 20 ego-network IDs in numeric order from the
    full 127,094-network dataset, fixed before any modelling was done (a
    purely positional, outcome-independent selection rule -- no cherry-
    picking of favourable networks).

    Parameters
    ----------
    filename : str
        Local cache filename under datasets/data/ (a small pre-extracted
        JSON subset, not the full ~175MB dataset).
    cache_dir : str, optional

    Returns
    -------
    layers : list of np.ndarray
    names : list of str
        Ego-network identifiers, e.g. "Ego0".
    """
    import json

    if cache_dir is None:
        cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "data"))

    with open(os.path.join(cache_dir, filename)) as f:
        data = json.load(f)

    layers, names = [], []
    for ego_id in sorted(data.keys(), key=lambda x: int(x)):
        edge_list = data[ego_id]
        nodes = sorted({n for e in edge_list for n in e})
        nmap = {n: i for i, n in enumerate(nodes)}
        n = len(nodes)
        A = np.zeros((n, n))
        for u, v in edge_list:
            if u != v:
                A[nmap[u], nmap[v]] = A[nmap[v], nmap[u]] = 1
        layers.append(A)
        names.append(f"Ego{ego_id}")
    return layers, names
