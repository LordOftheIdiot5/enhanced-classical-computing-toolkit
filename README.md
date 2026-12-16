# Enhanced Classical Computing Toolkit (ECT)

Make ordinary CPUs stronger on **hard Ising / QUBO / Max-Cut** problems using Parallel Tempering p-bits.

## Main enhancement story (measured)

| Problem | Baseline (greedy local) | ECT (Parallel Tempering) | Gain |
|---------|-------------------------|---------------------------|------|
| Spin-glass n=80 | -386 | **-399** | better energy |
| Spin-glass n=120 | -656 | **-701** | **Δ ≈ -45** |
| Modular Max-Cut n=60 | 231 | **238** | +7 |
| Modular Max-Cut n=80 | 340 | **355** | +15 |
| Near-regular Max-Cut n=70 | 243 | **256** | +13 |

**Sweet spot:** frustrated energy landscapes and structured Max-Cut graphs.  
**Not the sweet spot:** simple 2-machine scheduling vs LPT (greedy already near-optimal).

## CLI

```bash
python ect.py demo
python ect.py ising --n 100 --sweeps 1200 --replicas 8
python ect.py maxcut --n 80 --sweeps 1000
python ect.py partition --n 24
```

## Python API

```python
from ect import ECT, modular_graph
import numpy as np

ect = ECT(seed=42)

# QUBO / spin-glass (main path)
J = np.random.randn(100, 100)
J = (J + J.T) / 2
np.fill_diagonal(J, 0)
res = ect.ising(J, n_replicas=8, n_sweeps=1200)
print(res["energy"])

# Max-Cut on structured graph
W = modular_graph(80, n_blocks=5, seed=1)
res = ect.maxcut(W)
print(res["cut"])

# Partition (available, competitive)
res = ect.partition(np.array([10, 20, 15, 8, 12, 25]))
print(res["difference"], res["makespan"])
```

## Design choices

- Parallel Tempering (replica exchange) for long-run mixing
- Checkerboard parallel p-bit updates
- Honest baselines: we report where we win and where we do not
- GPU-ready Torch path exists in earlier modules; CLI is NumPy-first for simplicity

## Roadmap

1. ~~Local optimizer + measurements~~
2. ~~CLI (`ising` / `maxcut` / `partition`) + structured Max-Cut + QUBO story~~
3. NetworkX enhancer (#2)
4. ML feature-selection sampler (#3)

## License

MIT
