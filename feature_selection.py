"""
#3 QUBO Feature Selection
Select features by maximizing relevance and penalizing redundancy via Ising/QUBO + Parallel Tempering.
"""

from typing import Dict, Optional, Any
import numpy as np
from ect import ECT


class FeatureSelector:
    def __init__(self, seed: int = 42):
        self.ect = ECT(seed=seed)

    @staticmethod
    def relevance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        y = y - y.mean()
        r = []
        for i in range(X.shape[1]):
            xi = X[:, i] - X[:, i].mean()
            denom = np.sqrt((xi ** 2).sum() * (y ** 2).sum()) + 1e-12
            r.append(abs((xi * y).sum()) / denom)
        return np.asarray(r)

    @staticmethod
    def redundancy(X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        C = np.zeros((d, d))
        for i in range(d):
            xi = X[:, i] - X[:, i].mean()
            for j in range(i + 1, d):
                xj = X[:, j] - X[:, j].mean()
                denom = np.sqrt((xi ** 2).sum() * (xj ** 2).sum()) + 1e-12
                c = abs((xi * xj).sum()) / denom
                C[i, j] = C[j, i] = c
        return C

    def select(self, X, y, alpha: float = 0.5, n_replicas: int = 8,
               n_sweeps: int = 1000, max_features: Optional[int] = None) -> Dict[str, Any]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        r = self.relevance(X, y)
        C = self.redundancy(X)
        Q = alpha * C
        np.fill_diagonal(Q, 0.0)
        linear = -r
        ones = np.ones(X.shape[1])
        # Map QUBO x in {0,1} to Ising s in {-1,1}, x=(s+1)/2
        J = -0.5 * Q
        h = -0.5 * (Q @ ones + linear)
        res = self.ect.ising(J, h=h, n_replicas=n_replicas, n_sweeps=n_sweeps,
                             T_min=0.2, T_max=3.0)
        s = res["spins"]
        selected = np.where(s > 0)[0]
        if max_features is not None and len(selected) > max_features:
            order = selected[np.argsort(-r[selected])]
            selected = order[:max_features]
        return {
            "selected_indices": selected,
            "n_selected": len(selected),
            "relevance": r,
            "energy": res["energy"],
            "time": res["time"],
            "spins": s,
        }
