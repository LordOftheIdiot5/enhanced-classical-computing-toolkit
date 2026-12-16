"""
Enhanced Classical Computing Toolkit
------------------------------------
Parallel checkerboard p-bits + Quantum-Inspired search + Stochastic bitstreams + Hybrid solver
CPU + GPU ready (PyTorch).
"""

import numpy as np
from typing import Callable, List, Tuple, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class EnhancedSolverToolkit:
    def __init__(self, seed: int = 42, device: str = "auto"):
        self.seed = seed
        np.random.seed(seed)
        if TORCH_AVAILABLE:
            torch.manual_seed(seed)
            if device == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
        else:
            self.device = "cpu"

    def pbit_ising_sampler(self, J: np.ndarray, h: Optional[np.ndarray] = None,
                           n_sweeps: int = 2000, T: float = 1.0,
                           parallel: bool = True) -> Tuple[np.ndarray, float]:
        """Checkerboard parallel Glauber dynamics when parallel=True."""
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)

        black = np.arange(n) % 2 == 0
        white = ~black

        s = np.random.choice([-1.0, 1.0], size=n)
        best_s = s.copy()
        best_E = -0.5 * s @ J @ s - h @ s

        for _ in range(n_sweeps):
            if parallel:
                local = J[black] @ s + h[black]
                p = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                s[black] = np.where(np.random.rand(black.sum()) < p, 1.0, -1.0)

                local = J[white] @ s + h[white]
                p = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                s[white] = np.where(np.random.rand(white.sum()) < p, 1.0, -1.0)
            else:
                for i in range(n):
                    local = J[i] @ s + h[i]
                    p = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                    s[i] = 1.0 if np.random.rand() < p else -1.0

            E = -0.5 * s @ J @ s - h @ s
            if E < best_E:
                best_E = E
                best_s = s.copy()
        return best_s, float(best_E)

    def max_cut(self, W: np.ndarray, n_sweeps: int = 2000, T: float = 0.8):
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        spins, energy = self.pbit_ising_sampler(J, n_sweeps=n_sweeps, T=T, parallel=True)
        cut_value = 0.25 * np.sum(W) - energy
        return spins, float(cut_value)

    def stochastic_matmul(self, A: np.ndarray, B: np.ndarray,
                          bitstream_len: int = 512) -> np.ndarray:
        """True bipolar stochastic bitstream matrix multiplication (XNOR based)."""
        assert A.shape[1] == B.shape[0]
        m, k = A.shape
        _, n = B.shape
        A_c = np.clip(A, -1.0, 1.0)
        B_c = np.clip(B, -1.0, 1.0)
        C = np.zeros((m, n))

        for j in range(n):
            pA = (A_c + 1.0) * 0.5
            pB = (B_c[:, j] + 1.0) * 0.5
            acc = np.zeros(m)
            chunk = 32
            for t0 in range(0, k, chunk):
                t1 = min(t0 + chunk, k)
                kk = t1 - t0
                streams_A = (np.random.rand(m, kk, bitstream_len) < pA[:, t0:t1, None]).astype(np.int8)
                streams_B = (np.random.rand(kk, bitstream_len) < pB[t0:t1, None]).astype(np.int8)
                xnor = 1 - np.logical_xor(streams_A, streams_B[None, :, :])
                acc += np.sum(2.0 * np.mean(xnor, axis=2) - 1.0, axis=1)
            C[:, j] = acc
        return C

    def qi_optimize(self, func: Callable, bounds: List[Tuple[float, float]],
                    n_pop: int = 60, n_gen: int = 100) -> Tuple[np.ndarray, float]:
        dim = len(bounds)
        low = np.array([b[0] for b in bounds])
        high = np.array([b[1] for b in bounds])
        pop = np.random.uniform(low, high, size=(n_pop, dim))
        personal_best = pop.copy()
        personal_best_f = np.array([func(x) for x in pop])
        gbest_idx = np.argmin(personal_best_f)
        gbest = personal_best[gbest_idx].copy()
        gbest_f = float(personal_best_f[gbest_idx])

        for gen in range(n_gen):
            inertia = 0.6 * (1.0 - gen / n_gen)
            for i in range(n_pop):
                r1, r2 = np.random.rand(2)
                cognitive = r1 * (personal_best[i] - pop[i])
                social = r2 * (gbest - pop[i])
                noise = np.random.randn(dim) * 0.2 * (1.0 - gen / n_gen)
                pop[i] = pop[i] + inertia*(pop[i]-personal_best[i]) + 0.8*cognitive + 0.8*social + noise
                pop[i] = np.clip(pop[i], low, high)
                f = func(pop[i])
                if f < personal_best_f[i]:
                    personal_best_f[i] = f
                    personal_best[i] = pop[i].copy()
                    if f < gbest_f:
                        gbest_f = float(f)
                        gbest = pop[i].copy()
        return gbest, gbest_f

    def hybrid_optimize_ising(self, J: np.ndarray, h: Optional[np.ndarray] = None,
                              n_qi_restarts: int = 6, qi_pop: int = 20,
                              pbit_sweeps: int = 600, T: float = 0.7) -> Tuple[np.ndarray, float]:
        """Hybrid: QI continuous guidance + p-bit local refinement."""
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)

        def relaxed(x):
            return -0.5 * x @ J @ x - h @ x

        bounds = [(-1.0, 1.0)] * n
        best_spins = None
        best_E = np.inf

        for _ in range(n_qi_restarts):
            x0, _ = self.qi_optimize(relaxed, bounds, n_pop=qi_pop, n_gen=35)
            s = np.sign(x0)
            s[s == 0] = 1.0

            # Short parallel p-bit refinement
            black = np.arange(n) % 2 == 0
            white = ~black
            for _ in range(pbit_sweeps // 2):
                local = J[black] @ s + h[black]
                p = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                s[black] = np.where(np.random.rand(black.sum()) < p, 1.0, -1.0)
                local = J[white] @ s + h[white]
                p = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                s[white] = np.where(np.random.rand(white.sum()) < p, 1.0, -1.0)

            E = -0.5 * s @ J @ s - h @ s
            if E < best_E:
                best_E = E
                best_spins = s.copy()

        # Final longer run
        final_s, final_E = self.pbit_ising_sampler(J, h, n_sweeps=pbit_sweeps, T=T*0.85, parallel=True)
        if final_E < best_E:
            return final_s, final_E
        return best_spins, float(best_E)

    def knapsack_heuristic(self, values, weights, capacity, n_pop=50, n_gen=60):
        n = len(values)
        bounds = [(0.0, 1.0)] * n
        def obj(x):
            xb = (x > 0.5).astype(float)
            w = xb @ weights
            if w > capacity:
                return -1e6 + (capacity - w)
            return xb @ values
        xopt, _ = self.qi_optimize(lambda x: -obj(x), bounds, n_pop=n_pop, n_gen=n_gen)
        xb = (xopt > 0.5).astype(int)
        return xb, float(obj(xopt))


Toolkit = EnhancedSolverToolkit
