# Enhanced Classical Computing Toolkit (ECT)

Make ordinary CPUs stronger on **hard Ising / QUBO / Max-Cut** problems using Parallel Tempering p-bits.

## Main enhancement story (measured)

| Problem | Baseline | ECT | Gain |
|---------|----------|-----|------|
| Spin-glass n=120 | greedy -656 | **-701** | large |
| Modular Max-Cut n=80 | 340 | **355** | +15 |
| NetworkX modular n=60 | greedy 227 | **234** | +7 |
| Feature selection (synthetic) | top-|corr| 4/6 hits | **QUBO 5/6 hits** | better |

## Components

1. **Local Hard Optimizer / CLI** (`ect.py`) – `ising`, `maxcut`, `partition`
2. **NetworkX Enhancer** (`networkx_enhancer.py`) – Max-Cut & bipartition on NX graphs
3. **Feature Selection** (`feature_selection.py`) – QUBO relevance–redundancy selector

## CLI

```bash
python ect.py demo
python ect.py ising --n 100
python ect.py maxcut --n 80
python ect.py partition --n 24
```

## NetworkX

```python
import networkx as nx
from networkx_enhancer import NetworkXEnhancer

G = nx.karate_club_graph()
enh = NetworkXEnhancer()
res = enh.max_cut(G)
print(res["cut"], res["set_a"], res["set_b"])
```

## Feature selection

```python
from feature_selection import FeatureSelector
import numpy as np

X, y = ...  # your tabular data
fs = FeatureSelector()
res = fs.select(X, y, alpha=0.5, max_features=10)
print(res["selected_indices"])
```

## Design

- Parallel Tempering + checkerboard p-bits
- Honest baselines (where we win / where we do not)
- 2-way scheduling vs LPT is *not* the main win; Ising/QUBO/Max-Cut is

## License

MIT
