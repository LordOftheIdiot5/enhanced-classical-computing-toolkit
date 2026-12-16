"""
Enhanced Classical Computing Toolkit
Parallel Tempering + Checkerboard p-bits + Torch GPU-ready path + Applications
"""

import numpy as np
from typing import Tuple, Optional, Dict

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def stable_prob(local, T):
    x = np.clip(2.0 * local / max(T, 1e-8), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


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

    def energy(self, s, J, h):
        return float(-0.5 * s @ J @ s - h @ s)

    def _sweep(self, s, J, h, T, black, white):
        local = J[black] @ s + h[black]
        p = stable_prob(local, T)
        s[black] = np.where(np.random.rand(len(p)) < p, 1.0, -1.0)
        local = J[white] @ s + h[white]
        p = stable_prob(local, T)
        s[white] = np.where(np.random.rand(len(p)) < p, 1.0, -1.0)
        return s

    def parallel_tempering(self, J, h=None, n_replicas=8, n_sweeps=1500,
                           T_min=0.25, T_max=3.0, exchange_every=4):
        """Parallel Tempering (Replica Exchange) for long runs and hard landscapes."""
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
                    log_ratio = dBeta * dE
                    if dE < 0 or (log_ratio < 40 and np.random.rand() < np.exp(min(log_ratio, 40))):
                        replicas[k], replicas[k+1] = replicas[k+1], replicas[k]
                        energies[k], energies[k+1] = energies[k+1], energies[k]
                        acc += 1
        return best_s, float(best_E), {"swap_acceptance": acc / max(att, 1), "Ts": Ts.tolist()}

    def pbit_torch(self, J, h=None, n_sweeps=1000, T_start=2.0, T_end=0.3):
        """GPU-ready annealed checkerboard sampler (PyTorch)."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for this path")
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)
        J_t = torch.tensor(J, dtype=torch.float32, device=self.device)
        h_t = torch.tensor(h, dtype=torch.float32, device=self.device)
        s = torch.randint(0, 2, (n,), device=self.device, dtype=torch.float32) * 2 - 1
        best_s = s.clone()
        best_E = float((-0.5 * s @ J_t @ s - h_t @ s).item())
        black = torch.arange(n, device=self.device) % 2 == 0
        white = ~black
        for sweep in range(n_sweeps):
            alpha = sweep / max(n_sweeps - 1, 1)
            T = max(T_start * (1 - alpha) + T_end * alpha, 1e-6)
            local = J_t[black] @ s + h_t[black]
            p = torch.sigmoid(2.0 * local / T)
            s[black] = torch.where(torch.rand(black.sum(), device=self.device) < p, 1.0, -1.0)
            local = J_t[white] @ s + h_t[white]
            p = torch.sigmoid(2.0 * local / T)
            s[white] = torch.where(torch.rand(white.sum(), device=self.device) < p, 1.0, -1.0)
            E = float((-0.5 * s @ J_t @ s - h_t @ s).item())
            if E < best_E:
                best_E = E
                best_s = s.clone()
        return best_s.cpu().numpy(), best_E

    def max_cut(self, W, n_replicas=8, n_sweeps=1200, **kw):
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        s, E, st = self.parallel_tempering(J, n_replicas=n_replicas, n_sweeps=n_sweeps, **kw)
        cut = 0.25 * np.sum(W) - E
        return s, float(cut), st

    def number_partition(self, numbers, n_replicas=10, n_sweeps=1500, **kw):
        """Number partitioning with correct Ising mapping."""
        numbers = np.asarray(numbers, dtype=float)
        J = -2.0 * np.outer(numbers, numbers)
        np.fill_diagonal(J, 0.0)
        s, E, st = self.parallel_tempering(J, n_replicas=n_replicas, n_sweeps=n_sweeps,
                                           T_min=kw.get("T_min", 0.3), T_max=kw.get("T_max", 6.0))
        a = float(numbers[s > 0].sum())
        b = float(numbers[s < 0].sum())
        return s, abs(a - b), {"A": a, "B": b, **st}

    def scheduling_two_machines(self, job_times, **kw):
        """2-machine makespan via number partitioning."""
        return self.number_partition(job_times, **kw)
