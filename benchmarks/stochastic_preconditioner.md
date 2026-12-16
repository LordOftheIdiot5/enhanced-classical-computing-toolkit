# Stochastic Matmul as Preconditioner: Research Finding

Reported experimental session: 2026-12-16. Measurements supplied by the
experimenter; raw runs and bitstream implementation details are not included.

## Experiment setup

- Problem: random Ising spin glass, N=200
- Trials: five independent runs per method
- Sweeps: 300 per trial
- Hardware: Tesla T4 session; stochastic matmul ran on CPU

| Method | Avg energy | Std | Time (s) | Speedup |
|---|---:|---:|---:|---:|
| Exact matmul | -1419.1 | 31.2 | 0.11 | 1.0x |
| Stochastic L=512 | -1466.8 | 21.4 | 64.9 | 0.0017x |
| Stochastic L=1024 | -1483.1 | 29.8 | 130.3 | 0.0008x |
| Stochastic adaptive | -1446.6 | 0.8 | 330.8 | 0.0003x |

## Unexpected finding: solution quality

The three stochastic variants had lower mean energies in these trials than
exact matmul. Noise injection could help trajectories escape local minima,
analogous to stochastic optimization; this is a hypothesis, not a proven
mechanism or statistically established general improvement. Matched
wall-clock and matched-noise baselines are needed.

## Critical limitation: CPU performance

The stochastic methods took about 590–3,000 times longer than exact matmul.
Potential bottlenecks include bitstream generation, XNOR/reduction overhead
and memory traffic from large bitstream arrays.

## Conclusion

The CPU implementation is not currently attractive for these workloads.
Future work could investigate bit-packed GPU XNOR/popcount kernels, error
bounds, matched-cost baselines, and additional independent seeds. A 100x+
GPU acceleration is a research target, not a measured result.
