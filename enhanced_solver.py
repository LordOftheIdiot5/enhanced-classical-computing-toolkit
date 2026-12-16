"""
Enhanced Classical Computing Toolkit
------------------------------------
p-bits + Quantum-Inspired Optimization + Stochastic Computing

Makes classical hardware more effective for hard optimization and sampling tasks.
"""

import numpy as np
from typing import Callable, List, Tuple, Optional


class EnhancedSolverToolkit:
    """Reusable toolkit that strengthens classical hardware for
    optimization, sampling and approximate linear algebra using
    probabilistic bits, quantum-inspired search and stochastic computing.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    # ------------------------------------------------------------------
    # 1. p-bit Ising Sampler
    # ------------------------------------------------------------------
    def pbit_ising_sampler(self, J: np.ndarray, h: Optional[np.ndarray] = None,
                           n_sweeps: int = 2000, T: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        Probabilistic-bit sampler for the Ising model.

        Parameters
        ----------
        J : coupling matrix (symmetric, zero diagonal recommended)
        h : local magnetic fields
        n_sweeps : number of full sweeps
        T : temperature

        Returns
        -------
        best_spins, best_energy
        """
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)

        s = np.random.choice([-1, 1], size=n)
        best_s = s.copy()
        best_E = -0.5 * s @ J @ s - h @ s

        for _ in range(n_sweeps):
            for i in range(n):
                local_field = J[i] @ s + h[i]
                p_up = 1.0 / (1.0 + np.exp(-2.0 * local_field / T))
                s[i] = 1 if np.random.rand() < p_up else -1

            E = -0.5 * s @ J @ s - h @ s
            if E < best_E:
                best_E = E
                best_s = s.copy()

        return best_s, float(best_E)

    # ------------------------------------------------------------------
    # 2. Quantum-Inspired Continuous Optimizer
    # ------------------------------------------------------------------
    def qi_optimize(self, func: Callable, bounds: List[Tuple[float, float]],
                    n_pop: int = 80, n_gen: int = 150) -> Tuple[np.ndarray, float]:
        """
        Quantum-inspired population-based continuous optimizer.
        Uses personal/global best attraction + decreasing exploration noise.
        """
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

    # ------------------------------------------------------------------
    # 3. Stochastic Computing Approximate MatMul
    # ------------------------------------------------------------------
    def stochastic_matmul(self, A: np.ndarray, B: np.ndarray,
                          bitstream_len: int = 512) -> np.ndarray:
        """
        Approximate matrix product using bipolar stochastic computing.

        Values are assumed (or clipped) to lie roughly in [-1, 1].
        Longer bitstreams → higher accuracy, more computation.

        Note: Current pure-Python implementation is educational.
        Real gains appear with hardware bitstream units or heavy vectorization.
        """
        assert A.shape[1] == B.shape[0], "Inner dimensions must match"
        m, k = A.shape
        _, n = B.shape

        A_c = np.clip(A, -1.0, 1.0)
        B_c = np.clip(B, -1.0, 1.0)

        def to_stream(val, length):
            p = (val + 1.0) * 0.5
            return (np.random.rand(length) < p).astype(np.int8)

        C = np.zeros((m, n))
        for i in range(m):
            for j in range(n):
                acc = 0.0
                for t in range(k):
                    sa = to_stream(A_c[i, t], bitstream_len)
                    sb = to_stream(B_c[t, j], bitstream_len)
                    # Bipolar multiply ≈ XNOR
                    xnor = 1 - np.logical_xor(sa, sb)
                    acc += 2.0 * np.mean(xnor) - 1.0
                C[i, j] = acc
        return C


# Convenience alias
Toolkit = EnhancedSolverToolkit
