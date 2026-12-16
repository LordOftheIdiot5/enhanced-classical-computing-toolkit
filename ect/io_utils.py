"""CSV / assignment I/O helpers."""

import numpy as np
from typing import List


def load_numbers_csv(path: str) -> np.ndarray:
    """One number per line or comma-separated row."""
    vals: List[float] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for part in line.replace(";", ",").split(","):
                part = part.strip()
                if part:
                    vals.append(float(part))
    return np.asarray(vals, dtype=float)


def load_qubo_csv(path: str) -> np.ndarray:
    """Load dense QUBO/Ising matrix from CSV."""
    return np.loadtxt(path, delimiter=",")


def save_assignment(path: str, spins, meta: str = "") -> None:
    with open(path, "w") as f:
        if meta:
            f.write(f"# {meta}\n")
        for i, s in enumerate(spins):
            f.write(f"{i},{int(s)}\n")
