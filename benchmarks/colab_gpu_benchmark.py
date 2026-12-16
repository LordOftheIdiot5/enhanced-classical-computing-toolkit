#!/usr/bin/env python3
"""
Colab / CUDA benchmark: multi-seed + scaling curve for CPU PT vs GPU batch PT.

Usage (Colab):
  Runtime -> GPU
  !git clone ... && %cd ...
  !python benchmarks/colab_gpu_benchmark.py
"""

import argparse
import time
import numpy as np

try:
    import torch
except ImportError:
    raise SystemExit("PyTorch required")

from ect.solver import AdaptivePT


def make_ising(n, seed):
    rng = np.random.RandomState(seed)
    J = rng.randn(n, n).astype(np.float32)
    J = (J + J.T) / 2
    np.fill_diagonal(J, 0.0)
    return J


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--sweeps", type=int, default=800)
    p.add_argument("--replicas", type=int, default=10)
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    args = p.parse_args()

    print(f"torch {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"seeds={args.seeds} sweeps={args.sweeps} replicas={args.replicas}")
    print()

    pt = AdaptivePT(seed=0)

    # Multi-seed at n=512 (or first size)
    n0 = 512 if 512 in args.sizes else args.sizes[0]
    print(f"=== Multi-seed n={n0} ===")
    cpu_E, cpu_T, gpu_E, gpu_T = [], [], [], []
    for i in range(args.seeds):
        J = make_ising(n0, seed=100 + i)
        r_cpu = pt.solve(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        if torch.cuda.is_available():
            r_gpu = pt.torch_batch_pt(J, n_replicas=args.replicas, n_sweeps=args.sweeps,
                                      device="cuda", seed=100 + i)
        else:
            r_gpu = pt.torch_batch_pt(J, n_replicas=args.replicas, n_sweeps=args.sweeps,
                                      device="cpu", seed=100 + i)
        cpu_E.append(r_cpu["energy"]); cpu_T.append(r_cpu["time"])
        gpu_E.append(r_gpu["energy"]); gpu_T.append(r_gpu["time"])
        print(f"  seed {i}: CPU E={r_cpu['energy']:.1f} t={r_cpu['time']:.3f}s | "
              f"GPU E={r_gpu['energy']:.1f} t={r_gpu['time']:.3f}s | "
              f"speedup={r_cpu['time']/max(r_gpu['time'],1e-9):.1f}x")

    print(f"\n  CPU energy mean±std: {np.mean(cpu_E):.1f} ± {np.std(cpu_E):.1f}")
    print(f"  GPU energy mean±std: {np.mean(gpu_E):.1f} ± {np.std(gpu_E):.1f}")
    print(f"  CPU time   mean±std: {np.mean(cpu_T):.3f} ± {np.std(cpu_T):.3f}s")
    print(f"  GPU time   mean±std: {np.mean(gpu_T):.3f} ± {np.std(gpu_T):.3f}s")
    print(f"  Mean speedup: {np.mean(cpu_T)/np.mean(gpu_T):.1f}x")

    print(f"\n=== Scaling curve ===")
    print(f"{'n':>6} {'cpu_t':>8} {'gpu_t':>8} {'speedup':>8} {'cpu_E':>10} {'gpu_E':>10} {'dE':>8}")
    for n in args.sizes:
        J = make_ising(n, seed=n)
        r_cpu = pt.solve(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        r_gpu = pt.torch_batch_pt(J, n_replicas=args.replicas, n_sweeps=args.sweeps,
                                  device=dev, seed=n)
        sp = r_cpu["time"] / max(r_gpu["time"], 1e-9)
        dE = r_gpu["energy"] - r_cpu["energy"]
        print(f"{n:6d} {r_cpu['time']:8.3f} {r_gpu['time']:8.3f} {sp:8.1f}x "
              f"{r_cpu['energy']:10.1f} {r_gpu['energy']:10.1f} {dE:+8.1f}")

    # Equal wall-clock: more GPU sweeps
    if torch.cuda.is_available():
        print(f"\n=== Equal wall-clock budget (n={n0}) ===")
        J = make_ising(n0, seed=7)
        r_cpu = pt.solve(J, n_replicas=args.replicas, n_sweeps=args.sweeps)
        budget = r_cpu["time"]
        # estimate sweeps for GPU to match budget
        probe = pt.torch_batch_pt(J, n_replicas=args.replicas, n_sweeps=200, device="cuda", seed=7)
        sweeps_eq = max(200, int(200 * budget / max(probe["time"], 1e-6)))
        r_gpu = pt.torch_batch_pt(J, n_replicas=args.replicas, n_sweeps=sweeps_eq,
                                  device="cuda", seed=7)
        print(f"  CPU: sweeps={args.sweeps} t={r_cpu['time']:.3f}s E={r_cpu['energy']:.1f}")
        print(f"  GPU: sweeps={sweeps_eq} t={r_gpu['time']:.3f}s E={r_gpu['energy']:.1f}")
        print(f"  Energy advantage GPU at equal time: {r_gpu['energy']-r_cpu['energy']:+.1f}")


if __name__ == "__main__":
    main()
