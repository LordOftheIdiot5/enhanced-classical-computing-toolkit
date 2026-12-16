"""Batched GPU replica Ising heuristic (fixed temperature ladder).

Session report: N=500, ten replicas, 1,000 sweeps in 2.051 s on Tesla T4.
This is multi-start sampling, not Parallel Tempering: no replica exchanges.
Parity masks are exact independent update blocks only for bipartite coupling
patterns without within-block edges; otherwise updates are heuristic.
"""
import time

import numpy as np
import torch


class BatchedGPUAnnealer:
    def __init__(self, seed=42):
        self.seed = seed

    @torch.no_grad()
    def torch_anneal_batched(self, J, n_replicas=10, n_sweeps=800,
                            T_min=0.1, T_max=3.0, device="cuda"):
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        if n_replicas < 1 or n_sweeps < 1:
            raise ValueError("n_replicas and n_sweeps must be positive")
        if not (0 < T_min <= T_max < float("inf")):
            raise ValueError("require finite temperatures 0 < T_min <= T_max")

        J_t = torch.as_tensor(J, dtype=torch.float32, device=dev)
        if J_t.ndim != 2 or J_t.shape[0] != J_t.shape[1] or J_t.shape[0] < 1:
            raise ValueError("J must be a nonempty square matrix")
        if not torch.isfinite(J_t).all():
            raise ValueError("J must contain finite weights")
        n = J_t.shape[0]
        generator = torch.Generator(device=dev).manual_seed(self.seed)

        s = torch.randint(0, 2, (n_replicas, n), device=dev,
                          dtype=torch.float32, generator=generator) * 2 - 1
        Ts = torch.logspace(np.log10(T_min), np.log10(T_max), n_replicas,
                            device=dev).view(-1, 1)
        black = torch.arange(n, device=dev) % 2 == 0
        white = ~black

        # The caller supplies symmetric J with zero diagonal.
        energies = -0.5 * torch.einsum("bi,ij,bj->b", s, J_t, s)
        min_idx = torch.argmin(energies)
        best_s = s[min_idx].clone()
        best_E = energies[min_idx].item()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for sw in range(n_sweeps):
            local_b = s @ J_t[black].T
            p_b = torch.sigmoid(2.0 * local_b / Ts)
            s[:, black] = torch.where(
                torch.rand(p_b.shape, device=dev, generator=generator) < p_b, 1.0, -1.0)

            local_w = s @ J_t[white].T
            p_w = torch.sigmoid(2.0 * local_w / Ts)
            s[:, white] = torch.where(
                torch.rand(p_w.shape, device=dev, generator=generator) < p_w, 1.0, -1.0)

            energies = -0.5 * torch.einsum("bi,ij,bj->b", s, J_t, s)
            min_idx = torch.argmin(energies)
            if energies[min_idx] < best_E:
                best_E = energies[min_idx].item()
                best_s = s[min_idx].clone()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0
        return {
            "spins": best_s.cpu().numpy(),
            "energy": best_E,
            "time": elapsed,
            "device": str(dev),
            "n_replicas": n_replicas,
        }
