# Enhanced Classical Computing Toolkit (ECT)

Parallel Tempering and p-bit-style heuristics for **Ising / QUBO / Max-Cut**
on ordinary CPUs and GPUs.

## Why ECT?

- Adaptive Parallel Tempering with temperature ladders based on swaps
  (CPU), alongside GPU batched PT.
- Quantum-inspired continuous search and discrete optimization research.
- Native PyTorch sparse tensors for large Ising graphs.
- Batched replicas, explicit CPU/GPU caching, and NetworkX graph integration.

## GPU results (Colab Tesla T4)

**Multi-seed n=512** (5 seeds, 10 replicas, 800 sweeps):

| | CPU | GPU |
|--|-----|-----|
| Energy | −5993 ± 22 | **−6027 ± 27** |
| Time | 6.8 ± 1.2 s | **1.1 ± 0.1 s** |
| **Mean speedup** | | **6.2×** |

**Scaling (speedup vs n):** 2.3× (n=256) → 5.9× (n=512) → **24.9× (n=1024)**

Full tables and equal-wall-clock caveat: [Colab T4 results](benchmarks/COLAB_T4_RESULTS.md).

## New experimental results (2026-12-16)

| Experiment | Reported result | Details |
|---|---|---|
| GPU-resident matrix | 2.18x speedup | [GPU efficiency](benchmarks/gpu_efficiency.md) |
| Real-world Max-Cut | 77.5% Karate, 100% Davis, 85% Florentine | [Graph benchmark](benchmarks/real_world_graphs.md) |
| Sparse Ising | 50,000 nodes; 1.59 s, 628.8 sweeps/s | [Sparse scaling](benchmarks/sparse_scaling.md) |
| Sparse storage | 2,941x CPU CSR vs. dense float64 estimate | [Memory results](benchmarks/sparse_scaling.md#memory-results) |
| Batched replicas | N=500, 10 replicas, 1,000 sweeps in 2.051 s | [Research write-up](WRITEUP.md) |
| Stochastic matmul | Lower mean energies; 590–3,000x slower on CPU | [Stochastic finding](benchmarks/stochastic_preconditioner.md) |

These are experimenter-reported measurements from a Tesla T4 session,
not independent replications. Timings and storage numbers are
workload-specific; the sparse storage figure is not peak VRAM. Cut
ratios are fractions of total edge weight, not guarantees relative to
the optimum.

## When it helps

- Frustrated spin-glass / Ising / QUBO on CPU and especially GPU.
- Large sparse graphs that would be expensive to store as dense matrices.
- Not aimed at beating LPT on trivial two-machine scheduling.

## Install

```bash
git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
cd enhanced-classical-computing-toolkit
pip install numpy torch networkx scipy
```

PyTorch is required for the new GPU modules; core NumPy ECT can still use
`pip install -r requirements.txt`. Install a CUDA-compatible PyTorch
distribution if using an NVIDIA GPU.

## Quick start

```python
from ect import ECT
from ect.solver import AdaptivePT
import numpy as np

rng = np.random.default_rng(42)
J = rng.standard_normal((100, 100))
J = (J + J.T) / 2
np.fill_diagonal(J, 0)
print(ECT(seed=42).ising(J)["energy"])  # CPU
# On CUDA hardware:
# print(AdaptivePT(seed=42).torch_batch_pt(J, device="cuda"))
```

## Sparse Ising example

```python
import numpy as np
from ect.sparse_solver import GPUSparseAnnealer

rng = np.random.default_rng(42)
n = 50_000
# Generate undirected couplings, remove self-loops, then store both orientations.
u = rng.integers(0, n, size=250_000)
v = rng.integers(0, n, size=250_000)
mask = u != v
u, v = u[mask], v[mask]
w = rng.standard_normal(len(u)).astype(np.float32)

solver = GPUSparseAnnealer(device="cuda")  # falls back to CPU if CUDA is absent
result = solver.solve(
    np.concatenate([u, v]), np.concatenate([v, u]), np.concatenate([w, w]),
    n_nodes=n, n_sweeps=1000,
)
print(f"Energy: {result['energy']:.1f}, Time: {result['time']:.2f}s")
print(f"Throughput: {result['throughput_sweeps_per_sec']:.1f} sweeps/sec")
```

COO duplicates are summed. Pass symmetric, zero-diagonal couplings for
the standard Ising objective; the solver does not symmetrize input. The
example is illustrative, not an exact reproduction of the reported graph.

## Batched annealing and device cache

```python
from ect.batched_gpu_annealer import BatchedGPUAnnealer
from ect.memory_manager import CPUGPUMessagePassing

# J is the symmetric zero-diagonal matrix from the quick start.
cache = CPUGPUMessagePassing(device="cuda")
J_device = cache.send_to_gpu("J", J.astype("float32"))
result = BatchedGPUAnnealer(seed=42).torch_anneal_batched(
    J_device, n_replicas=10, n_sweeps=1000, device=str(cache.device),
)
print(result["energy"])
cache.clear_cache()
```

The standalone batched solver samples parallel trajectories at a fixed
temperature ladder without replica swaps. Use `AdaptivePT.torch_batch_pt`
for the existing replica-exchange path. Both new solvers use heuristic
block/synchronous updates and do not certify global optima.

## NetworkX

```python
import networkx as nx
from networkx_enhancer import NetworkXEnhancer

G = nx.karate_club_graph()
result = NetworkXEnhancer(seed=42).max_cut(G, n_replicas=8, n_sweeps=1000)
print(f"Cut size: {result['cut']}, Partition: {len(result['set_a'])} vs {len(result['set_b'])}")
```

## CLI

```bash
python ect_cli.py demo
python ect_cli.py ising --n 120 --sweeps 1500 --replicas 10
python ect_cli.py maxcut --graph gset --n 100
python ect_cli.py partition --numbers jobs.csv
```

## Project layout

- `ect/solver.py` — existing Adaptive Parallel Tempering and Torch solvers.
- `ect/sparse_solver.py` — native PyTorch sparse Ising heuristic.
- `ect/batched_gpu_annealer.py` — batched replica processing.
- `ect/memory_manager.py` — CPU/device cache and pinned transfers.
- `ect/graphs.py` — G-set-style/modular graphs and edge-list loader.
- `networkx_enhancer.py` — NetworkX Max-Cut helper.
- `feature_selection.py` — experimental QUBO feature selection.
- `benchmarks/` — empirical results and limitations.
- [WRITEUP.md](WRITEUP.md) — research findings and next experiments.

Run the new small CPU and optional CUDA smoke tests with
`python -m unittest discover -s tests -v`. They require PyTorch and are not
performance benchmarks.

## License

MIT
