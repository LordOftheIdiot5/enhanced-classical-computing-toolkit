# Enhanced Classical Computing Toolkit (ECT)

Parallel Tempering for **Ising / QUBO / Max-Cut** on CPU and GPU.

## GPU results (Colab Tesla T4)

**Multi-seed n=512** (5 seeds, 10 replicas, 800 sweeps):

| | CPU | GPU |
|--|-----|-----|
| Energy | −5993 ± 22 | **−6027 ± 27** |
| Time | 6.8 ± 1.2 s | **1.1 ± 0.1 s** |
| **Mean speedup** | | **6.2×** |

**Scaling (speedup vs n):** 2.3× (n=256) → 5.9× (n=512) → **24.9× (n=1024)**

Full tables: [`benchmarks/COLAB_T4_RESULTS.md`](benchmarks/COLAB_T4_RESULTS.md)

## When it helps

- Frustrated **spin-glass / Ising / QUBO** on CPU and especially **GPU**
- Speedup grows with problem size on T4-class GPUs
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

print(pt.solve(J, n_replicas=8, n_sweeps=800)["energy"])                 # CPU
print(pt.torch_batch_pt(J, n_replicas=8, n_sweeps=800, device="cuda"))   # GPU
```

## CLI

```bash
python ect_cli.py demo
python ect_cli.py ising --n 100 --out spins.csv
python ect_cli.py maxcut --graph gset --n 80
```

## License

MIT
