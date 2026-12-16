# Enhanced Classical Computing Toolkit

**Goal**: Make existing classical hardware (CPUs/GPUs) significantly more powerful for hard optimization, sampling, and approximate linear algebra by using ideas inspired by quantum computing and probabilistic computing — without needing real quantum hardware.

This repository is the research codebase started from conversations about classical analogs of using "both 0 and 1 at the same time".

## Core Techniques

1. **p-bit (Probabilistic Bit) Ising Sampler**  
   Spins that fluctuate between states with controllable probability. Excellent for rugged energy landscapes and combinatorial optimization.

2. **Quantum-Inspired Continuous Optimizer**  
   Population-based search that uses amplitude/rotation-style movement and interference-like exploration.

3. **Stochastic Computing Approximate Matrix Multiplier**  
   Represents numbers as random bitstreams. Multiplication becomes simple logic (XNOR + population count). Trades accuracy for potential energy/area/latency gains (especially interesting for future specialized hardware).

## Why this matters

- Older or existing CPUs/GPUs can solve certain classes of problems much better when we change the *algorithm* instead of the silicon.
- These methods are practical research vehicles for understanding where classical "superposition-like" and probabilistic approaches give real advantages.
- Serves as a bridge between classical high-performance computing and quantum-inspired ideas.

## Quick Start

```python
from enhanced_solver import EnhancedSolverToolkit
import numpy as np

toolkit = EnhancedSolverToolkit(seed=42)

# Example 1: Hard Ising spin glass
n = 60
J = np.random.randn(n, n)
J = (J + J.T)/2
np.fill_diagonal(J, 0)
spins, energy = toolkit.pbit_ising_sampler(J, n_sweeps=2000, T=0.7)
print("Best energy:", energy)

# Example 2: Continuous optimization
def rastrigin(x):
    return 10*len(x) + np.sum(x**2 - 10*np.cos(2*np.pi*x))

bounds = [(-5.12, 5.12)] * 10
x_opt, f_opt = toolkit.qi_optimize(rastrigin, bounds, n_pop=80, n_gen=100)
print("Best value:", f_opt)
```

## Research Directions

- Scaling p-bit networks to thousands of variables
- Better vectorized / GPU stochastic bitstream operations
- Hybrid classical + quantum-inspired solvers
- Mapping real-world problems (scheduling, portfolio, materials, ML sampling)
- Studying the classical limits of superposition-like and interference-based algorithms

## License

MIT (or change as needed for the research group)

---
Started as collaborative research exploration — contributions and extensions welcome.
