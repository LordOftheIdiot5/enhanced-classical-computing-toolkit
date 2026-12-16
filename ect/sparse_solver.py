"""Native PyTorch sparse Ising heuristic.

Session report (Tesla T4): 50,000 nodes, 1,000 sweeps, 1.59 s.
The synchronous spin updates are a heuristic, not exact Gibbs sampling.
See benchmarks/sparse_scaling.md for measurement scope.
"""
import time

import torch


class GPUSparseAnnealer:
    def __init__(self, device="cuda"):
        dev = torch.device(device)
        self.device = torch.device("cpu") if dev.type == "cuda" and not torch.cuda.is_available() else dev

    @torch.no_grad()
    def solve(self, row_indices, col_indices, edge_weights, n_nodes, n_sweeps=1000,
              T_start=2.0, T_end=0.1):
        """Minimize -0.5 * s.T @ J @ s over spins in {-1, +1}.

        COO entries represent matrix J directly; duplicates are summed.
        For an undirected Ising model supply both orientations of each edge
        with equal weights and exclude self-loops. No implicit symmetrization
        is performed. The solver has no separate linear-field argument.
        """
        if n_nodes < 1 or n_sweeps < 1:
            raise ValueError("n_nodes and n_sweeps must be positive")
        if not (0 < T_end <= T_start < float("inf")):
            raise ValueError("require finite temperatures 0 < T_end <= T_start")

        rows = torch.as_tensor(row_indices, device=self.device, dtype=torch.long)
        cols = torch.as_tensor(col_indices, device=self.device, dtype=torch.long)
        values = torch.as_tensor(edge_weights, device=self.device, dtype=torch.float32)
        if rows.ndim != 1 or cols.shape != rows.shape or values.shape != rows.shape:
            raise ValueError("row_indices, col_indices and edge_weights must be equal-length vectors")
        if not torch.isfinite(values).all() or ((rows < 0) | (rows >= n_nodes) |
                                                (cols < 0) | (cols >= n_nodes)).any():
            raise ValueError("invalid edge weights or indices")
        indices = torch.stack([rows, cols])
        adj_sparse = torch.sparse_coo_tensor(
            indices, values, (n_nodes, n_nodes)
        ).coalesce()

        s = torch.randint(0, 2, (n_nodes,), device=self.device, dtype=torch.float32) * 2 - 1
        best_s = s.clone()
        best_E = self._energy(s, adj_sparse)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for sw in range(n_sweeps):
            alpha = sw / max(n_sweeps - 1, 1)
            T = T_start * (1 - alpha) + T_end * alpha
            local_field = torch.sparse.mm(adj_sparse, s.unsqueeze(1)).squeeze(1)
            p = torch.sigmoid(2.0 * local_field / T)
            s = torch.where(torch.rand_like(p) < p, 1.0, -1.0)

            E = self._energy(s, adj_sparse)
            # Keep the comparison and selection on-device; a Python bool
            # conversion of a CUDA scalar synchronizes the host every sweep.
            improved = E < best_E
            best_s = torch.where(improved, s, best_s)
            best_E = torch.where(improved, E, best_E)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        return {
            "spins": best_s.cpu().numpy(),
            "energy": best_E.item(),
            "time": elapsed,
            "throughput_sweeps_per_sec": n_sweeps / elapsed,
        }

    def _energy(self, s, adj_sparse):
        return -0.5 * torch.dot(s, torch.sparse.mm(adj_sparse, s.unsqueeze(1)).squeeze(1))
