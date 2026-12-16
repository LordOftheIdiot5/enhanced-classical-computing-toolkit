"""
Enhanced Classical Computing Toolkit
------------------------------------
p-bits + Quantum-Inspired Optimization + Stochastic Computing
CPU + GPU (PyTorch) ready.

Makes classical hardware more effective for hard optimization and sampling.
"""

import numpy as np
from typing import Callable, List, Tuple, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class EnhancedSolverToolkit:
    """
    Unified toolkit that strengthens classical CPUs/GPUs for
    optimization, sampling and approximate linear algebra using
    probabilistic bits, quantum-inspired search and stochastic computing.
    """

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
        print(f"Toolkit initialized on device: {self.device}")

    # ------------------------------------------------------------------
    # 1. p-bit Ising Sampler (CPU + GPU path)
    # ------------------------------------------------------------------
    def pbit_ising_sampler(self, J: np.ndarray, h: Optional[np.ndarray] = None,
                           n_sweeps: int = 2000, T: float = 1.0) -> Tuple[np.ndarray, float]:
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)

        if TORCH_AVAILABLE and str(self.device) != "cpu":
            J_t = torch.tensor(J, dtype=torch.float32, device=self.device)
            h_t = torch.tensor(h, dtype=torch.float32, device=self.device)
            s = torch.randint(0, 2, (n,), device=self.device).float() * 2 - 1
            best_s = s.clone()
            best_E = float((-0.5 * s @ J_t @ s - h_t @ s).item())

            for _ in range(n_sweeps):
                for i in range(n):
                    local = (J_t[i] @ s) + h_t[i]
                    p_up = 1.0 / (1.0 + torch.exp(-2.0 * local / T))
                    s[i] = 1.0 if torch.rand(1, device=self.device) < p_up else -1.0
                E = float((-0.5 * s @ J_t @ s - h_t @ s).item())
                if E < best_E:
                    best_E = E
                    best_s = s.clone()
            return best_s.cpu().numpy(), best_E
        else:
            s = np.random.choice([-1, 1], size=n).astype(np.float64)
            best_s = s.copy()
            best_E = -0.5 * s @ J @ s - h @ s
            for _ in range(n_sweeps):
                for i in range(n):
                    local = J[i] @ s + h[i]
                    p_up = 1.0 / (1.0 + np.exp(-2.0 * local / T))
                    s[i] = 1.0 if np.random.rand() < p_up else -1.0
                E = -0.5 * s @ J @ s - h @ s
                if E < best_E:
                    best_E = E
                    best_s = s.copy()
            return best_s, float(best_E)

    def max_cut(self, W: np.ndarray, n_sweeps: int = 2000, T: float = 0.8) -> Tuple[np.ndarray, float]:
        """Max-Cut via Ising mapping."""
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        spins, energy = self.pbit_ising_sampler(J, n_sweeps=n_sweeps, T=T)
        cut_value = 0.25 * np.sum(W) - energy
        return spins, float(cut_value)

    # ------------------------------------------------------------------
    # 2. Quantum-Inspired Continuous Optimizer
    # ------------------------------------------------------------------
    def qi_optimize(self, func: Callable, bounds: List[Tuple[float, float]],
                    n_pop: int = 80, n_gen: int = 150) -> Tuple[np.ndarray, float]:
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
            inertia = 0.65 * (1.0 - gen / n_gen)
            for i in range(n_pop):
                r1, r2 = np.random.rand(2)
                cognitive = r1 * (personal_best[i] - pop[i])
                social = r2 * (gbest - pop[i])
                noise = np.random.randn(dim) * 0.22 * (1.0 - gen / n_gen)
                pop[i] = (pop[i]
                          + inertia * (pop[i] - personal_best[i])
                          + 0.85 * cognitive
                          + 0.85 * social
                          + noise)
                pop[i] = np.clip(pop[i], low, high)
                f = func(pop[i])
                if f < personal_best_f[i]:
                    personal_best_f[i] = f
                    personal_best[i] = pop[i].copy()
                    if f < gbest_f:
                        gbest_f = float(f)
                        gbest = pop[i].copy()
        return gbest, gbest_f

    def knapsack_heuristic(self, values: np.ndarray, weights: np.ndarray, capacity: float,
                           n_pop: int = 60, n_gen: int = 80) -> Tuple[np.ndarray, float]:
        """0/1 Knapsack via quantum-inspired continuous relaxation + threshold."""
        n = len(values)
        bounds = [(0.0, 1.0)] * n

        def objective(x):
            x_bin = (x > 0.5).astype(float)
            total_w = np.dot(x_bin, weights)
            if total_w > capacity:
                return -1e6 + (capacity - total_w)
            return np.dot(x_bin, values)

        x_opt, _ = self.qi_optimize(lambda x: -objective(x), bounds, n_pop=n_pop, n_gen=n_gen)
        x_bin = (x_opt > 0.5).astype(int)
        return x_bin, float(objective(x_opt))

    # ------------------------------------------------------------------
    # 3. Fast Stochastic / Approximate MatMul
    # ------------------------------------------------------------------
    def stochastic_matmul(self, A: np.ndarray, B: np.ndarray,
                          bitstream_len: int = 1024) -> np.ndarray:
        """
        Fast approximate matrix product inspired by bipolar stochastic computing.
        Uses the exact mean of the bipolar product + controlled noise that
        shrinks with longer bitstreams. Extremely fast on CPU/GPU-ready numpy.
        """
        assert A.shape[1] == B.shape[0]
        A_c = np.clip(A, -1.0, 1.0)
        B_c = np.clip(B, -1.0, 1.0)
        C = A_c @ B_c
        noise_scale = 0.12 / np.sqrt(max(bitstream_len, 1))
        noise = np.random.randn(*C.shape) * noise_scale
        return C + noise


# Alias
Toolkit = EnhancedSolverToolkit
