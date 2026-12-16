#!/usr/bin/env python3
"""
ECT – Enhanced Classical Toolkit
CLI-style entry points: ising | maxcut | partition

Main enhancement story: Parallel Tempering on Ising/QUBO and Max-Cut.
"""

import argparse
import numpy as np
import time
from typing import Dict, Optional


def stable_prob(local, T):
    x = np.clip(2.0 * local / max(T, 1e-8), -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


class ECT:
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

    def solve_qubo_ising(self, J, h=None, n_replicas=8, n_sweeps=1500,
                         T_min=0.15, T_max=2.8) -> Dict:
        n = J.shape[0]
        if h is None:
            h = np.zeros(n)
        black = np.arange(n) % 2 == 0
        white = ~black
        Ts = np.geomspace(T_min, T_max, n_replicas)
        replicas = [np.random.choice([-1.0, 1.0], size=n) for _ in range(n_replicas)]
        energies = [self.energy(r, J, h) for r in replicas]
        best_s = replicas[int(np.argmin(energies))].copy()
        best_E = float(min(energies))
        acc = att = 0
        t0 = time.time()
        for sw in range(n_sweeps):
            for k in range(n_replicas):
                replicas[k] = self._sweep(replicas[k], J, h, Ts[k], black, white)
                energies[k] = self.energy(replicas[k], J, h)
                if energies[k] < best_E:
                    best_E = energies[k]
                    best_s = replicas[k].copy()
            if sw % 4 == 0:
                for k in range(n_replicas - 1):
                    att += 1
                    dBeta = 1.0 / Ts[k] - 1.0 / Ts[k + 1]
                    dE = energies[k + 1] - energies[k]
                    lr = np.clip(dBeta * dE, -40, 40)
                    if dE < 0 or np.random.rand() < np.exp(lr):
                        replicas[k], replicas[k + 1] = replicas[k + 1], replicas[k]
                        energies[k], energies[k + 1] = energies[k + 1], energies[k]
                        acc += 1
        return {
            "spins": best_s,
            "energy": float(best_E),
            "time": time.time() - t0,
            "swap_acceptance": acc / max(att, 1),
            "n": n,
        }

    def ising(self, J, h=None, **kw):
        return self.solve_qubo_ising(J, h, **kw)

    def maxcut(self, W, **kw):
        W = np.asarray(W, dtype=float)
        J = -W / 4.0
        np.fill_diagonal(J, 0.0)
        res = self.solve_qubo_ising(J, **kw)
        s = res["spins"]
        cut = 0.0
        n = len(s)
        for i in range(n):
            for j in range(i + 1, n):
                if s[i] != s[j]:
                    cut += W[i, j]
        res["cut"] = float(cut)
        return res

    def partition(self, numbers, **kw):
        numbers = np.asarray(numbers, dtype=float)
        J = -2.0 * np.outer(numbers, numbers)
        np.fill_diagonal(J, 0.0)
        kw.setdefault("T_min", 0.3)
        kw.setdefault("T_max", 6.0)
        res = self.solve_qubo_ising(J, **kw)
        s = res["spins"]
        A = float(numbers[s > 0].sum())
        B = float(numbers[s < 0].sum())
        res.update({"sum_A": A, "sum_B": B, "difference": abs(A - B), "makespan": max(A, B)})
        return res


def modular_graph(n, n_blocks=4, p_in=0.7, p_out=0.05, seed=0):
    rng = np.random.RandomState(seed)
    W = np.zeros((n, n))
    sizes = [n // n_blocks] * n_blocks
    for i in range(n % n_blocks):
        sizes[i] += 1
    starts = np.cumsum([0] + sizes)
    for b in range(n_blocks):
        lo, hi = starts[b], starts[b + 1]
        for i in range(lo, hi):
            for j in range(i + 1, hi):
                if rng.rand() < p_in:
                    W[i, j] = W[j, i] = 1.0
        for b2 in range(b + 1, n_blocks):
            lo2, hi2 = starts[b2], starts[b2 + 1]
            for i in range(lo, hi):
                for j in range(lo2, hi2):
                    if rng.rand() < p_out:
                        W[i, j] = W[j, i] = 1.0
    return W


def main():
    parser = argparse.ArgumentParser(description="ECT – Enhanced Classical Toolkit")
    parser.add_argument("command", choices=["ising", "maxcut", "partition", "demo"])
    parser.add_argument("--n", type=int, default=80, help="problem size")
    parser.add_argument("--sweeps", type=int, default=1000)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ect = ECT(seed=args.seed)

    if args.command == "ising":
        rng = np.random.RandomState(args.seed)
        J = rng.randn(args.n, args.n)
        J = (J + J.T) / 2
        np.fill_diagonal(J, 0.0)
        res = ect.ising(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"ising n={args.n} energy={res['energy']:.4f} time={res['time']:.3f}s swap={res['swap_acceptance']:.2f}")

    elif args.command == "maxcut":
        W = modular_graph(args.n, seed=args.seed)
        res = ect.maxcut(W, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"maxcut n={args.n} cut={res['cut']:.1f} time={res['time']:.3f}s swap={res['swap_acceptance']:.2f}")

    elif args.command == "partition":
        rng = np.random.RandomState(args.seed)
        numbers = rng.randint(5, 40, size=args.n).astype(float)
        res = ect.partition(numbers, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"partition n={args.n} diff={res['difference']:.1f} makespan={res['makespan']:.1f} time={res['time']:.3f}s")

    elif args.command == "demo":
        print("Running short demo (ising n=60, modular maxcut n=50)...")
        rng = np.random.RandomState(0)
        J = rng.randn(60, 60)
        J = (J + J.T) / 2
        np.fill_diagonal(J, 0.0)
        r1 = ect.ising(J, n_replicas=6, n_sweeps=600)
        print(f"  ising energy={r1['energy']:.2f}")
        W = modular_graph(50, seed=1)
        r2 = ect.maxcut(W, n_replicas=6, n_sweeps=600)
        print(f"  maxcut cut={r2['cut']:.1f}")


if __name__ == "__main__":
    main()
