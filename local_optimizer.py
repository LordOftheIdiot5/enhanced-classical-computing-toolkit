"""
Local Hard Problem Optimizer
----------------------------
Practical tool built on Parallel Tempering p-bits for:
- Number partitioning / 2-machine scheduling
- Max-Cut
- Spin-glass style optimization

Includes baselines (greedy, random) so improvement can be measured.
"""

import numpy as np
from typing import Dict, Tuple


def stable_prob(local, T):
    x = np.clip(2.0 * local / max(T, 1e-8), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


class LocalHardOptimizer:
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    def energy(self, s, J, h=None):
        if h is None:
            h = np.zeros(len(s))
        return float(-0.5 * s @ J @ s - h @ s)

    def _sweep(self, s, J, h, T, black, white):
        local = J[black] @ s + h[black]
        p = stable_prob(local, T)
        s[black] = np.where(np.random.rand(len(p)) < p, 1.0, -1.0)
        local = J[white] @ s + h[white]
        p = stable_prob(local, T)
        s[white] = np.where(np.random.rand(len(p)) < p, 1.0, -1.0)
        return s

    def parallel_tempering(self, J, h=None, n_replicas=8, n_sweeps=1200,
                           T_min=0.2, T_max=3.0, exchange_every=4):
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)
        black = np.arange(n) % 2 == 0
        white = ~black
        Ts = np.geomspace(T_min, T_max, n_replicas)
        replicas = [np.random.choice([-1., 1.], size=n) for _ in range(n_replicas)]
        energies = [self.energy(r, J, h) for r in replicas]
        best_s = replicas[np.argmin(energies)].copy()
        best_E = min(energies)
        acc = att = 0
        for sw in range(n_sweeps):
            for k in range(n_replicas):
                replicas[k] = self._sweep(replicas[k], J, h, Ts[k], black, white)
                energies[k] = self.energy(replicas[k], J, h)
                if energies[k] < best_E:
                    best_E = energies[k]
                    best_s = replicas[k].copy()
            if sw % exchange_every == 0:
                for k in range(n_replicas - 1):
                    att += 1
                    dBeta = 1.0/Ts[k] - 1.0/Ts[k+1]
                    dE = energies[k+1] - energies[k]
                    log_ratio = np.clip(dBeta * dE, -40, 40)
                    if dE < 0 or np.random.rand() < np.exp(log_ratio):
                        replicas[k], replicas[k+1] = replicas[k+1], replicas[k]
                        energies[k], energies[k+1] = energies[k+1], energies[k]
                        acc += 1
        return best_s, float(best_E), {"swap_acceptance": acc / max(att, 1)}

    def partition(self, numbers, n_replicas=10, n_sweeps=1500):
        numbers = np.asarray(numbers, dtype=float)
        J = -2.0 * np.outer(numbers, numbers)
        np.fill_diagonal(J, 0.0)
        s, E, st = self.parallel_tempering(J, n_replicas=n_replicas, n_sweeps=n_sweeps,
                                           T_min=0.3, T_max=6.0)
        A = numbers[s > 0]
        B = numbers[s < 0]
        return {
            "assignment": s,
            "sum_A": float(A.sum()),
            "sum_B": float(B.sum()),
            "difference": float(abs(A.sum() - B.sum())),
            "makespan": float(max(A.sum(), B.sum())),
            "stats": st,
        }

    def max_cut(self, W, n_replicas=8, n_sweeps=1000):
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        s, E, st = self.parallel_tempering(J, n_replicas=n_replicas, n_sweeps=n_sweeps)
        cut = 0.0
        n = len(s)
        for i in range(n):
            for j in range(i + 1, n):
                if s[i] != s[j]:
                    cut += W[i, j]
        return float(cut), s, st

    def spin_glass(self, J, n_replicas=8, n_sweeps=1200):
        s, E, st = self.parallel_tempering(J, n_replicas=n_replicas, n_sweeps=n_sweeps,
                                           T_min=0.15, T_max=2.5)
        return s, float(E), st

    @staticmethod
    def greedy_partition(numbers):
        nums = sorted(numbers, reverse=True)
        sumA = sumB = 0.0
        for x in nums:
            if sumA <= sumB:
                sumA += x
            else:
                sumB += x
        return {"makespan": max(sumA, sumB), "difference": abs(sumA - sumB)}
