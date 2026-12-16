# Colab Tesla T4 GPU results

Measured by project user on Google Colab (Tesla T4), Dec 2026.

## Fair comparison: multi-replica PT

Same workload: **n=500**, **10 replicas**, **800 sweeps**, spin-glass Ising.

| Backend | Energy | Time |
|---------|--------|------|
| CPU NumPy PT | −5849.3 | 7.186 s |
| **GPU batched PT** | **−5878.9** | **1.069 s** |

- **Speedup: 6.7×**
- **Energy gap: −29.6** (GPU better on this run)

## Earlier single-trajectory note

| Method | Time | Energy |
|--------|------|--------|
| CPU Adaptive PT (10 rep, 1000 sweeps) | 5.24 s | −5858.5 |
| GPU Torch Anneal (1 traj, 1000 sweeps) | 1.82 s | −5625.8 |
| Speedup | 2.9× | (different algorithm; CPU quality better) |

**Prefer `torch_batch_pt` for fair GPU vs CPU PT comparisons.**

## Reproduce

```bash
# Colab: Runtime -> GPU
!git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
%cd enhanced-classical-computing-toolkit
!python benchmarks/colab_gpu_benchmark.py --seeds 5 --sizes 256 512 1024
```

## API

```python
from ect.solver import AdaptivePT
import numpy as np

pt = AdaptivePT(seed=42)
J = np.random.randn(500, 500); J = (J+J.T)/2; np.fill_diagonal(J, 0)

cpu = pt.solve(J, n_replicas=10, n_sweeps=800)
gpu = pt.torch_batch_pt(J, n_replicas=10, n_sweeps=800, device="cuda")
print(cpu["energy"], cpu["time"], gpu["energy"], gpu["time"])
```
