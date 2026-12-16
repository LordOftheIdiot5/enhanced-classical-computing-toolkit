# Enhanced Classical Computing Toolkit

**Goal**: Extract more power from ordinary CPUs/GPUs for hard optimization and sampling by combining:

- **Parallel checkerboard p-bits** (probabilistic bits)
- **Quantum-inspired continuous search**
- **True stochastic bitstream arithmetic**
- **Hybrid QI + p-bit solver**

## Key Results (small systematic test)

| n spins | Random E | Sequential p-bit | Parallel p-bit | Hybrid QI+pbit |
|---------|----------|------------------|----------------|----------------|
| 40      | -59      | -112 (0.05s)     | -113 (0.015s)  | **-118** (0.08s) |
| 80      | -111     | -358 (0.10s)     | -358 (0.018s)  | **-399** (0.08s) |

Parallel checkerboard gives ~3–5× speedup. Hybrid consistently finds better energies.

## Features

- `pbit_ising_sampler(..., parallel=True)` – checkerboard parallel updates
- `hybrid_optimize_ising` – QI global guidance + p-bit local search
- `stochastic_matmul` – real bipolar bitstream (XNOR) approximate matmul
- `max_cut`, `knapsack_heuristic`
- Automatic CPU / CUDA selection via PyTorch when available

## Installation

```bash
git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
cd enhanced-classical-computing-toolkit
pip install numpy
# optional for GPU path:
pip install torch
```

## Quick Start

```python
from enhanced_solver import EnhancedSolverToolkit
import numpy as np

tk = EnhancedSolverToolkit(seed=42)

n = 100
J = np.random.randn(n, n)
J = (J + J.T)/2
np.fill_diagonal(J, 0)

spins, energy = tk.pbit_ising_sampler(J, n_sweeps=1000, parallel=True)
print("Parallel p-bit energy:", energy)

spins2, energy2 = tk.hybrid_optimize_ising(J)
print("Hybrid energy:", energy2)
```

## Research Positioning

Specialized tools (IBM p-kit, GPU-pSAv, large FPGA p-bit machines, dedicated QIEO codes) are stronger in their narrow domains.  
This toolkit’s value is the **clean combination** of the three ideas + hybrid solver + easy extensibility on ordinary hardware. It is a practical research surface for discovering new hybrid classical algorithms that exploit “both 0 and 1” style computation.

## License

MIT
