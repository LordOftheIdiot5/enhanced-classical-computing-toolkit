#!/usr/bin/env python3
"""
ECT Lab client: run a fixed spin-glass instance, append result to lab/runs.json.
Optional --post-url to POST the same JSON to a future nordl API.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNS_PATH = Path(__file__).resolve().parent / "runs.json"


def make_spin_glass(n: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    J = rng.randn(n, n).astype(np.float64)
    J = (J + J.T) / 2.0
    np.fill_diagonal(J, 0.0)
    return J


def instance_id(n: int, seed: int) -> str:
    return f"sg_{n}_seed{seed}"


def run_cpu_pt(J: np.ndarray, sweeps: int, replicas: int, seed: int):
    from ect.solver import AdaptivePT

    pt = AdaptivePT(seed=seed)
    t0 = time.time()
    # Prefer solve(); fall back if signature differs
    res = pt.solve(J, n_replicas=replicas, n_sweeps=sweeps)
    elapsed = res.get("time", time.time() - t0)
    return float(res["energy"]), float(elapsed), "cpu"


def run_gpu_batch_pt(J: np.ndarray, sweeps: int, replicas: int, seed: int, device: str):
    from ect.solver import AdaptivePT

    pt = AdaptivePT(seed=seed)
    res = pt.torch_batch_pt(
        J.astype(np.float32),
        n_replicas=replicas,
        n_sweeps=sweeps,
        device=device,
        seed=seed,
    )
    return float(res["energy"]), float(res["time"]), str(res.get("device", device))


def append_run(record: dict) -> None:
    if RUNS_PATH.exists():
        data = json.loads(RUNS_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            data = []
    else:
        data = []
    data.append(record)
    RUNS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def maybe_post(url: str, record: dict) -> None:
    try:
        import urllib.request

        req = urllib.request.Request(
            url,
            data=json.dumps(record).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"POST {url} -> {resp.status}")
    except Exception as e:
        print(f"POST failed (non-fatal): {e}")


def main():
    p = argparse.ArgumentParser(description="ECT Public Lab client")
    p.add_argument("--method", choices=["cpu_pt", "gpu_batch_pt"], default="cpu_pt")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--sweeps", type=int, default=400)
    p.add_argument("--replicas", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--post-url", type=str, default="", help="Optional HTTPS endpoint for run JSON")
    p.add_argument("--notes", type=str, default="")
    args = p.parse_args()

    J = make_spin_glass(args.n, args.seed)
    iid = instance_id(args.n, args.seed)

    print(f"instance={iid} method={args.method} sweeps={args.sweeps} replicas={args.replicas}")
    if args.method == "cpu_pt":
        energy, tsec, device = run_cpu_pt(J, args.sweeps, args.replicas, args.seed)
    else:
        energy, tsec, device = run_gpu_batch_pt(
            J, args.sweeps, args.replicas, args.seed, args.device
        )

    record = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "instance_id": iid,
        "method": args.method,
        "device": device,
        "energy": energy,
        "time_sec": tsec,
        "n": args.n,
        "sweeps": args.sweeps,
        "replicas": args.replicas,
        "seed": args.seed,
        "notes": args.notes,
        "host": platform.node()[:64],
    }
    append_run(record)
    print(json.dumps(record, indent=2))
    print(f"appended -> {RUNS_PATH}")

    if args.post_url:
        maybe_post(args.post_url, record)


if __name__ == "__main__":
    main()
