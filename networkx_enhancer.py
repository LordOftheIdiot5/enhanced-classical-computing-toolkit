"""
#2 NetworkX Enhancer
Max-Cut / bipartition for NetworkX graphs using ECT Parallel Tempering.
"""

from typing import Dict, Any, List, Tuple
import numpy as np

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

from ect import ECT


class NetworkXEnhancer:
    def __init__(self, seed: int = 42):
        self.ect = ECT(seed=seed)

    def _weight_matrix(self, G):
        if HAS_NX and hasattr(G, "nodes"):
            nodes = list(G.nodes())
            idx = {n: i for i, n in enumerate(nodes)}
            n = len(nodes)
            W = np.zeros((n, n))
            for u, v, data in G.edges(data=True):
                w = float(data.get("weight", 1.0))
                i, j = idx[u], idx[v]
                W[i, j] = W[j, i] = w
            return W, nodes
        W = np.asarray(G, dtype=float)
        W = np.maximum(W, W.T)
        np.fill_diagonal(W, 0.0)
        return W, list(range(W.shape[0]))

    def max_cut(self, G, n_replicas=8, n_sweeps=1000) -> Dict[str, Any]:
        W, nodes = self._weight_matrix(G)
        res = self.ect.maxcut(W, n_replicas=n_replicas, n_sweeps=n_sweeps)
        s = res["spins"]
        set_a = [nodes[i] for i in range(len(s)) if s[i] > 0]
        set_b = [nodes[i] for i in range(len(s)) if s[i] < 0]
        res["set_a"] = set_a
        res["set_b"] = set_b
        res["nodes"] = nodes
        return res

    def bipartition(self, G, **kw) -> Dict[str, Any]:
        return self.max_cut(G, **kw)
