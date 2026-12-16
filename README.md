# Enhanced Classical Computing Toolkit (ECT)

Parallel Tempering p-bit style solvers for **Ising / QUBO / Max-Cut** on ordinary CPUs (Torch CUDA path included).

## When it helps (measured)

- **Spin-glass / frustrated Ising**: consistent gains vs greedy local search (Δ energy tens of units by n=120–150).
- **G-set-style signed Max-Cut**: small gains vs strong greedy.
- **Modular dense Max-Cut**: greedy can still win — do not overclaim.
- **2-way scheduling vs LPT**: not the value proposition.

## Install

```bash
git clone https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit.git
cd enhanced-classical-computing-toolkit
pip install numpy
# optional
pip install torch networkx
```

## CLI

```bash
python ect_cli.py demo
python ect_cli.py ising --n 100 --sweeps 1500 --replicas 10 --out spins.csv
python ect_cli.py maxcut --graph gset --n 80
python ect_cli.py maxcut --edges mygraph.txt --out assign.csv
python ect_cli.py partition --numbers numbers.csv
python ect_cli.py bench --n 120
```

## Python

```python
from ect import ECT, gset_style_graph, modular_graph
import numpy as np

ect = ECT(seed=42)
J = np.random.randn(100, 100); J = (J+J.T)/2; np.fill_diagonal(J, 0)
print(ect.ising(J)["energy"])
print(ect.maxcut(gset_style_graph(80))["cut"])
```

## Layout

- `ect/solver.py` – Adaptive Parallel Tempering + Torch anneal
- `ect/graphs.py` – G-set-style / modular graphs + edge-list loader
- `ect_cli.py` – polished CLI
- `networkx_enhancer.py` – NetworkX Max-Cut helper
- `feature_selection.py` – QUBO feature selection (experimental)
- `benchmarks/HIGH_VALUE_RESULTS.md` – honest numbers

## License

MIT
