"""Adaptive Parallel Tempering solver + GPU batched PT + Torch anneal."""

from typing import Dict, Optional, Any
import time
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def stable_prob(local, T):
    x = np.clip(2.0 * local / max(T, 1e-8), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


class AdaptivePT:
    """Parallel Tempering with adaptive temperature ladder (CPU NumPy)."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    def energy(self, s, J, h=None):
        if h is None:
            h = np.zeros(len(s))
        return float(-0.5 * s @ J @ s - h @ s)

    def _sweep(self, s, J, h, T, black, white):
        s = s.copy()
        local = J[black] @ s + h[black]
        p = stable_prob(local, T)
        s[black] = np.where(np.random.rand(black.sum()) < p, 1.0, -1.0)
        local = J[white] @ s + h[white]
        p = stable_prob(local, T)
        s[white] = np.where(np.random.rand(white.sum()) < p, 1.0, -1.0)
        return s

    def solve(self, J, h=None, n_replicas: int = 10, n_sweeps: int = 1500,
              T_min: float = 0.1, T_max: float = 3.0, target_swap: float = 0.25,
              adapt_every: int = 40) -> Dict[str, Any]:
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)
        black = np.arange(n) % 2 == 0
        white = ~black
        log_T = np.linspace(np.log(T_min), np.log(T_max), n_replicas)
        Ts = np.exp(log_T)
        replicas = [np.random.choice([-1.0, 1.0], size=n) for _ in range(n_replicas)]
        energies = [self.energy(r, J, h) for r in replicas]
        best_s = replicas[int(np.argmin(energies))].copy()
        best_E = float(min(energies))
        swap_ok = np.zeros(n_replicas - 1)
        swap_try = np.zeros(n_replicas - 1)
        t0 = time.time()

        for sw in range(n_sweeps):
            for k in range(n_replicas):
                replicas[k] = self._sweep(replicas[k], J, h, Ts[k], black, white)
                energies[k] = self.energy(replicas[k], J, h)
                if energies[k] < best_E:
                    best_E = energies[k]
                    best_s = replicas[k].copy()
            for k in range(n_replicas - 1):
                swap_try[k] += 1
                dBeta = 1.0 / Ts[k] - 1.0 / Ts[k + 1]
                dE = energies[k + 1] - energies[k]
                lr = np.clip(dBeta * dE, -40, 40)
                if dE < 0 or np.random.rand() < np.exp(lr):
                    replicas[k], replicas[k + 1] = replicas[k + 1], replicas[k]
                    energies[k], energies[k + 1] = energies[k + 1], energies[k]
                    swap_ok[k] += 1

            if (sw + 1) % adapt_every == 0 and sw + 1 < int(n_sweeps * 0.85):
                rates = swap_ok / np.maximum(swap_try, 1)
                for k in range(n_replicas - 1):
                    gap = log_T[k + 1] - log_T[k]
                    if rates[k] > target_swap + 0.08:
                        gap *= 1.15
                    elif rates[k] < target_swap - 0.08:
                        gap *= 0.87
                    gap = min(max(gap, 0.02), 1.5)
                    log_T[k + 1] = log_T[k] + gap
                log_T = log_T - log_T[0] + np.log(T_min)
                scale = (np.log(T_max) - np.log(T_min)) / max(log_T[-1] - log_T[0], 1e-6)
                log_T = np.log(T_min) + (log_T - log_T[0]) * scale
                Ts = np.exp(log_T)
                swap_ok[:] = 0
                swap_try[:] = 0

        rates = swap_ok / np.maximum(swap_try, 1)
        return {
            "spins": best_s,
            "energy": float(best_E),
            "time": time.time() - t0,
            "Ts_final": Ts.tolist(),
            "swap_rates_final": rates.tolist(),
            "mean_swap": float(rates.mean()) if len(rates) else 0.0,
            "n": n,
            "backend": "numpy_cpu",
        }

    def maxcut(self, W, **kw) -> Dict[str, Any]:
        W = np.asarray(W, dtype=float)
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        res = self.solve(J, **kw)
        s = res["spins"]
        cut = 0.0
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                if s[i] != s[j]:
                    cut += W[i, j]
        res["cut"] = float(cut)
        return res

    def torch_anneal(self, J, n_sweeps: int = 800, T_start: float = 2.5,
                     T_end: float = 0.2, device: Optional[str] = None) -> Dict[str, Any]:
        """Single-trajectory checkerboard anneal (GPU-ready)."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not installed")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)
        torch.manual_seed(self.seed)
        n = J.shape[0]
        J_t = torch.tensor(J, dtype=torch.float32, device=dev)
        s = torch.randint(0, 2, (n,), device=dev, dtype=torch.float32) * 2 - 1
        best_s = s.clone()
        best_E = float((-0.5 * s @ J_t @ s).item())
        black = torch.arange(n, device=dev) % 2 == 0
        white = ~black
        t0 = time.time()
        for sw in range(n_sweeps):
            alpha = sw / max(n_sweeps - 1, 1)
            T = max(T_start * (1 - alpha) + T_end * alpha, 1e-6)
            local = J_t[black] @ s
            p = torch.sigmoid(2.0 * local / T)
            s[black] = torch.where(torch.rand(int(black.sum().item()), device=dev) < p, 1.0, -1.0)
            local = J_t[white] @ s
            p = torch.sigmoid(2.0 * local / T)
            s[white] = torch.where(torch.rand(int(white.sum().item()), device=dev) < p, 1.0, -1.0)
            E = float((-0.5 * s @ J_t @ s).item())
            if E < best_E:
                best_E = E
                best_s = s.clone()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return {
            "spins": best_s.cpu().numpy(),
            "energy": best_E,
            "time": time.time() - t0,
            "device": str(dev),
            "backend": "torch_anneal",
        }

    def torch_batch_pt(self, J, n_replicas: int = 10, n_sweeps: int = 800,
                       T_min: float = 0.15, T_max: float = 2.5,
                       device: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Batched multi-replica Parallel Tempering (GPU-friendly).
        All replicas stored as (R, n) tensor; checkerboard updates vectorized.
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not installed")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if seed is None:
            seed = self.seed
        torch.manual_seed(seed)
        dev = torch.device(device)
        n = J.shape[0]
        J_t = torch.tensor(J, dtype=torch.float32, device=dev)
        s = torch.randint(0, 2, (n_replicas, n), device=dev, dtype=torch.float32) * 2 - 1
        Ts = torch.tensor(np.geomspace(T_min, T_max, n_replicas), dtype=torch.float32, device=dev)
        black = torch.arange(n, device=dev) % 2 == 0
        white = ~black
        best_E = float("inf")
        best_s = s[0].clone()
        t0 = time.time()

        for sw in range(n_sweeps):
            fields = s @ J_t.T
            for mask in (black, white):
                loc = fields[:, mask]
                p = torch.sigmoid(2.0 * loc / Ts[:, None])
                s[:, mask] = torch.where(torch.rand_like(p) < p, 1.0, -1.0)
                fields = s @ J_t.T
            energies = -0.5 * torch.sum(s * fields, dim=1)
            mval = float(energies.min().item())
            if mval < best_E:
                best_E = mval
                best_s = s[int(energies.argmin().item())].clone()

            if sw % 4 == 0:
                for k in range(n_replicas - 1):
                    dBeta = float(1.0 / Ts[k] - 1.0 / Ts[k + 1])
                    dE = float(energies[k + 1] - energies[k])
                    lr = max(min(dBeta * dE, 40.0), -40.0)
                    if dE < 0 or torch.rand(1, device=dev).item() < np.exp(lr):
                        tmp = s[k].clone()
                        s[k] = s[k + 1].clone()
                        s[k + 1] = tmp

        if dev.type == "cuda":
            torch.cuda.synchronize()
        return {
            "spins": best_s.cpu().numpy(),
            "energy": float(best_E),
            "time": time.time() - t0,
            "device": str(dev),
            "n": n,
            "n_replicas": n_replicas,
            "backend": "torch_batch_pt",
        }


class ECT:
    """Facade matching CLI commands."""

    def __init__(self, seed: int = 42):
        self.pt = AdaptivePT(seed=seed)
        self.seed = seed

    def ising(self, J, h=None, **kw):
        return self.pt.solve(J, h=h, **kw)

    def ising_gpu(self, J, **kw):
        return self.pt.torch_batch_pt(J, **kw)

    def maxcut(self, W, **kw):
        return self.pt.maxcut(W, **kw)

    def partition(self, numbers, **kw):
        numbers = np.asarray(numbers, dtype=float)
        J = -2.0 * np.outer(numbers, numbers)
        np.fill_diagonal(J, 0.0)
        kw.setdefault("T_min", 0.3)
        kw.setdefault("T_max", 6.0)
        res = self.pt.solve(J, **kw)
        s = res["spins"]
        A = float(numbers[s > 0].sum())
        B = float(numbers[s < 0].sum())
        res.update({"sum_A": A, "sum_B": B, "difference": abs(A - B), "makespan": max(A, B)})
        return res
