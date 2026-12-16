# Enhanced Classical Computing Toolkit

**Research goal**: Make existing classical CPUs and GPUs significantly more powerful for hard optimization, sampling and approximate linear algebra by combining three complementary ideas:

1. **p-bits** (probabilistic bits) – continuous exploration of 0/1 states
2. **Quantum-inspired evolutionary / amplitude-style search**
3. **Stochastic computing** style approximate arithmetic

This is **not** a replacement for specialized large-scale p-bit GPU annealers or production quantum-inspired solvers. It is a clean, unified, research-friendly Python toolkit that lets you explore these ideas together on ordinary hardware and easily extend them.

## Features

- `pbit_ising_sampler` – Ising / spin-glass sampler (CPU + PyTorch GPU path)
- `max_cut` – Max-Cut helper built on the p-bit sampler
- `qi_optimize` – Quantum-inspired continuous optimizer
- `knapsack_heuristic` – 0/1 Knapsack via QI optimization
- `stochastic_matmul` – Fast approximate matrix multiplication inspired by stochastic computing
- Automatic CPU / CUDA device selection when PyTorch is available

## Installation

```bash
git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
cd enhanced-classical-computing-toolkit
pip install numpy torch   # torch optional but recommended for GPU path
```

## Quick Start

```python
from enhanced_solver import EnhancedSolverToolkit
import numpy as np

tk = EnhancedSolverToolkit(seed=42)   # auto CPU or CUDA

# Ising / Max-Cut style problem
n = 100
J = np.random.randn(n, n)
J = (J + J.T)/2
np.fill_diagonal(J, 0)
spins, energy = tk.pbit_ising_sampler(J, n_sweeps=1500, T=0.7)
print("Energy:", energy)

# Continuous optimization
def rastrigin(x):
    return 10*len(x) + np.sum(x**2 - 10*np.cos(2*np.pi*x))
x_opt, f = tk.qi_optimize(rastrigin, [(-5.12,5.12)]*10)
print("Best:", f)
```

## Research Positioning (honest assessment)

**What already exists and is stronger in narrow domains:**
- IBM `p-kit`, GPU-pSAv, and several FPGA / million-p-bit papers → much faster specialized p-bit annealing
- Dedicated QIEO / quantum-inspired evolutionary GPU implementations → higher performance continuous / combinatorial optimizers
- Production stochastic-computing hardware research

**What this toolkit uniquely offers right now:**
- A single, simple, research-oriented Python package that **combines** p-bits + quantum-inspired continuous search + stochastic-style approximate linear algebra
- Easy CPU↔GPU switching
- Clean starting point for hybrid experiments and for studying how far classical “both-0-and-1” style methods can push ordinary hardware

We are therefore on a useful **research surface**: not the absolute performance frontier in any single technique, but a convenient unified playground and a potential seed for new hybrid algorithms.

## Next research directions

- True parallel (checkerboard / block) GPU p-bit updates
- Better vectorized / CUDA stochastic bitstream kernels
- Hybrid p-bit + QI outer loops
- Mapping real applications (scheduling, portfolio, materials, ML sampling)
- Systematic comparison against pure classical baselines and against specialized libraries

## License

MIT
