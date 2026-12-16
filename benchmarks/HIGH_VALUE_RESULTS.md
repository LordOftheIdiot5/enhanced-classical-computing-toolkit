# High-value upgrade results (honest)

## Adaptive Parallel Tempering vs greedy local search

### Spin-glass / Ising (main win)

| n | Greedy | Adaptive PT | Δ |
|---|--------|-------------|---|
| 80 | -391.6 | **-399.4** | -7.8 |
| 120 | -655.4 | **-700.9** | **-45.5** |
| 150 | -898.3 | **-975.0** | **-76.7** |

### Max-Cut (correct greedy baseline)

| Instance | Greedy | Adaptive PT | Δ |
|----------|--------|-------------|---|
| gset-style ±1 n=80 | 76 | **81** | +5 |
| gset-style ±1 n=100 | 134 | **142** | +8 |
| modular n=80 | **335** | 316 | -19 |
| modular n=100 | **551** | 537 | -14 |

Interpretation:
- **Frustrated spin-glass: clear APT advantage** that grows with n.
- **G-set-style signed graphs: small APT edge.**
- **Dense modular unweighted Max-Cut: strong greedy local search can win** with current PT budget/ladder; not a universal Max-Cut champion yet.

### Feature selection (5 synthetic trials)

| Method | Mean hits / 6 planted |
|--------|------------------------|
| Top-|correlation| | **4.0** |
| QUBO + PT | 3.2 |

Earlier single trials sometimes favored QUBO; averaged trials show **correlation baseline is competitive**. Feature-selection needs better QUBO coefficients / validation against real classifiers before claiming ML gains.

### Swap adaptation

Mean swap rates often remained high (~0.9–1.0). Ladder adaptation is implemented but needs more aggressive or energy-scale-aware schedules to hit the classic ~20–30% target on these instances.

### Torch path

`AdaptivePT.torch_anneal` runs on CUDA when available, else CPU. Sandbox validation was CPU-only.

## CLI

```bash
python ect_cli.py demo
python ect_cli.py ising --n 120 --sweeps 1500 --out spins.csv
python ect_cli.py maxcut --graph gset --n 100
python ect_cli.py maxcut --edges graph.txt --out cut_assign.csv
python ect_cli.py partition --numbers jobs.csv
python ect_cli.py bench --n 80
```
