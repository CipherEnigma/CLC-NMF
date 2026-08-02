import os
import urllib.request
import ssl
import zipfile
import gzip
import io
import numpy as np
from collections import defaultdict


def load_comune_multiplex(url, n_nodes, cache_dir=None):
    """Loads a multiplex dataset from de Domenico CoMuNe lab .zip URL with local caching.

    Parameters
    ----------
    url : str
        Download URL for the multiplex dataset zip file.
    n_nodes : int
        Expected total number of nodes across layers.
    cache_dir : str, optional
        Local directory path to store cached .zip files. Defaults to datasets/data.

    Returns
    -------
    layers : list of np.ndarray
        Adjacency matrices of layers with edge_count >= 10.
    names : list of str
        Layer identifiers.
    """
    if cache_dir is None:
        cache_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "datasets", "data")
        )
    os.makedirs(cache_dir, exist_ok=True)

    filename = url.split("/")[-1]
    local_path = os.path.join(cache_dir, filename)

    if os.path.exists(local_path) and os.path.getsize(local_path) > 100:
        with open(local_path, "rb") as f:
            data = f.read()
    else:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            },
        )
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
            data = r.read()

        with open(local_path, "wb") as f:
            f.write(data)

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
