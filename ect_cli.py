#!/usr/bin/env python3
"""Polished CLI for ECT."""

import argparse
import numpy as np
from ect import ECT, gset_style_graph, modular_graph, load_edge_list
from ect.io_utils import load_numbers_csv, load_qubo_csv, save_assignment


def main():
    p = argparse.ArgumentParser(description="ECT – Enhanced Classical Toolkit")
    p.add_argument("command", choices=["ising", "maxcut", "partition", "bench", "demo"])
    p.add_argument("--n", type=int, default=80)
    p.add_argument("--sweeps", type=int, default=1200)
    p.add_argument("--replicas", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--matrix", type=str, help="CSV of J or W matrix")
    p.add_argument("--edges", type=str, help="Edge list for Max-Cut")
    p.add_argument("--numbers", type=str, help="CSV/list of numbers for partition")
    p.add_argument("--graph", choices=["gset", "modular", "random"], default="modular")
    p.add_argument("--out", type=str, help="Write spin assignment CSV")
    args = p.parse_args()

    ect = ECT(seed=args.seed)

    if args.command == "demo":
        print("ECT demo: adaptive PT on spin-glass n=60 and modular maxcut n=50")
        rng = np.random.RandomState(0)
        J = rng.randn(60, 60); J = (J + J.T) / 2; np.fill_diagonal(J, 0)
        r = ect.ising(J, n_replicas=8, n_sweeps=600)
        print(f"  ising energy={r['energy']:.3f} time={r['time']:.2f}s swap~{r['mean_swap']:.2f}")
        W = modular_graph(50, seed=1)
        r = ect.maxcut(W, n_replicas=8, n_sweeps=600)
        print(f"  maxcut cut={r['cut']:.1f} time={r['time']:.2f}s")
        return

    if args.command == "ising":
        if args.matrix:
            J = load_qubo_csv(args.matrix)
        else:
            rng = np.random.RandomState(args.seed)
            J = rng.randn(args.n, args.n)
            J = (J + J.T) / 2
            np.fill_diagonal(J, 0.0)
        res = ect.ising(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"ising n={res['n']} energy={res['energy']:.6f} time={res['time']:.3f}s mean_swap={res['mean_swap']:.3f}")
        if args.out:
            save_assignment(args.out, res["spins"], meta=f"energy={res['energy']}")
            print(f"wrote {args.out}")

    elif args.command == "maxcut":
        if args.edges:
            W = load_edge_list(args.edges)
        elif args.matrix:
            W = load_qubo_csv(args.matrix)
        elif args.graph == "gset":
            W = gset_style_graph(args.n, seed=args.seed)
        else:
            W = modular_graph(args.n, seed=args.seed)
        res = ect.maxcut(W, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"maxcut n={res['n']} cut={res['cut']:.4f} energy={res['energy']:.4f} time={res['time']:.3f}s")
        if args.out:
            save_assignment(args.out, res["spins"], meta=f"cut={res['cut']}")
            print(f"wrote {args.out}")

    elif args.command == "partition":
        if args.numbers:
            numbers = load_numbers_csv(args.numbers)
        else:
            numbers = np.random.RandomState(args.seed).randint(5, 40, size=args.n).astype(float)
        res = ect.partition(numbers, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"partition n={len(numbers)} diff={res['difference']:.4f} makespan={res['makespan']:.4f} time={res['time']:.3f}s")
        if args.out:
            save_assignment(args.out, res["spins"], meta=f"diff={res['difference']}")

    elif args.command == "bench":
        print("Quick bench: spin-glass + gset-style maxcut")
        rng = np.random.RandomState(args.seed)
        J = rng.randn(args.n, args.n); J = (J + J.T) / 2; np.fill_diagonal(J, 0)
        r = ect.ising(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"  ising n={args.n} energy={r['energy']:.3f} t={r['time']:.2f}s")
        W = gset_style_graph(args.n, seed=args.seed)
        r = ect.maxcut(W, n_replicas=args.replicas, n_sweeps=args.sweeps)
        print(f"  gset-style maxcut n={args.n} cut={r['cut']:.1f} t={r['time']:.2f}s")


if __name__ == "__main__":
    main()
