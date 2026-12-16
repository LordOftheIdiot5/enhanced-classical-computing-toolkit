"""Graph generators and loaders for Max-Cut benchmarks."""

import numpy as np
from typing import Tuple


def gset_style_graph(n: int, seed: int = 0, kind: str = "plusminus") -> np.ndarray:
    """G-set inspired random ±1 (or unit) edge weights."""
    rng = np.random.RandomState(seed)
    W = np.zeros((n, n))
    m = n * max(4, n // 12)
    for _ in range(m):
        i, j = rng.randint(0, n, size=2)
        if i == j or W[i, j] != 0:
            continue
        w = 1.0 if kind == "unweighted" else float(rng.choice([-1.0, 1.0]))
        W[i, j] = W[j, i] = w
    return W


def modular_graph(n: int, n_blocks: int = 4, p_in: float = 0.7,
                  p_out: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    W = np.zeros((n, n))
    sizes = [n // n_blocks] * n_blocks
    for i in range(n % n_blocks):
        sizes[i] += 1
    starts = np.cumsum([0] + sizes)
    for b in range(n_blocks):
        lo, hi = starts[b], starts[b + 1]
        for i in range(lo, hi):
            for j in range(i + 1, hi):
                if rng.rand() < p_in:
                    W[i, j] = W[j, i] = 1.0
        for b2 in range(b + 1, n_blocks):
            lo2, hi2 = starts[b2], starts[b2 + 1]
            for i in range(lo, hi):
                for j in range(lo2, hi2):
                    if rng.rand() < p_out:
                        W[i, j] = W[j, i] = 1.0
    return W


def load_edge_list(path: str, weighted: bool = True) -> np.ndarray:
    """Load undirected edge list: u v [w] (0- or 1-based indices ok if contiguous)."""
    edges = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            w = float(parts[2]) if weighted and len(parts) > 2 else 1.0
            edges.append((u, v, w))
    nodes = sorted({u for u, _, _ in edges} | {v for _, v, _ in edges})
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n))
    for u, v, w in edges:
        i, j = idx[u], idx[v]
        W[i, j] = W[j, i] = w
    return W
