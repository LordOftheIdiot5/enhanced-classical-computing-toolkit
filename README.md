# Enhanced Classical Computing Toolkit (ECT)

Parallel Tempering for **Ising / QUBO / Max-Cut** on CPU and GPU.

## GPU result (Colab Tesla T4)

Fair multi-replica PT, **n=500**, 10 replicas, 800 sweeps:

| Backend | Energy | Time |
|---------|--------|------|
| CPU NumPy PT | −5849 | 7.19 s |
| **GPU batched PT** | **−5879** | **1.07 s** |

**≈6.7× speedup** and **better energy** on that run.

Details: [`benchmarks/COLAB_T4_RESULTS.md`](benchmarks/COLAB_T4_RESULTS.md)

## When it helps

- Frustrated **spin-glass / Ising / QUBO**: best evidence of quality gains vs greedy and of GPU speedup
- G-set-style Max-Cut: modest gains
- Not aimed at beating LPT on trivial 2-machine scheduling

## Install

```bash
git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
cd enhanced-classical-computing-toolkit
pip install numpy torch
```

## Quick start

```python
from ect.solver import AdaptivePT
import numpy as np

pt = AdaptivePT(seed=42)
J = np.random.randn(200, 200); J = (J+J.T)/2; np.fill_diagonal(J, 0)

print(pt.solve(J, n_replicas=8, n_sweeps=800)["energy"])          # CPU
print(pt.torch_batch_pt(J, n_replicas=8, n_sweeps=800)["energy"]) # GPU if available
```

## CLI

```bash
python ect_cli.py demo
python ect_cli.py ising --n 100 --out spins.csv
python ect_cli.py maxcut --graph gset --n 80
python ect_cli.py bench --n 120
```

## Colab GPU benchmark

```bash
!python benchmarks/colab_gpu_benchmark.py --seeds 5 --sizes 256 512 1024
```

## Layout

- `ect/solver.py` – Adaptive PT (CPU), `torch_anneal`, **`torch_batch_pt` (GPU)**
- `ect/graphs.py` – G-set-style / modular graphs
- `ect_cli.py` – CLI
- `benchmarks/` – Colab results + multi-seed/scaling script
- `networkx_enhancer.py`, `feature_selection.py` – extras

## License

MIT
