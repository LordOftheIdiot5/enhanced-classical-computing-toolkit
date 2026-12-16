# Real-World Graph MAX-CUT Benchmark

Reported experimental session: 2026-12-16. Results are supplied by the
experimenter; original graph files, seeds, exact configurations and raw logs
are not included.

## Experiment setup

- Solver: Adaptive Parallel Tempering (8 replicas, 1,000 sweeps)
- Graphs: three real-world social networks and three synthetic graphs
- Reported hardware: Tesla T4 session (the repository's default NetworkX
  helper invokes the NumPy CPU solver; exact run backend was not recorded)

## Results

| Graph | Nodes | Edges | Total weight | Cut size | Cut ratio | Balance* | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| karate | 34 | 78 | 231 | 179.0 | **77.5%** | 0.48 | 0.883 |
| davis | 32 | 89 | 89 | 89.0 | **100.0%** | 0.78 | 1.430 |
| florentine | 15 | 20 | 20 | 17.0 | **85.0%** | 0.67 | 0.698 |
| erdos_100 | 100 | 474 | 474 | 337.0 | **71.1%** | 0.85 | 0.832 |
| barabasi_100 | 100 | 291 | 291 | 227.0 | **78.0%** | 0.85 | 0.799 |
| erdos_200 | 200 | 942 | 942 | 681.0 | **72.3%** | 1.00 | 1.123 |

Cut ratio = cut weight / total edge weight. *Balance values are reproduced
as reported; the balance formula was not supplied.

## Analysis

- The weighted Karate Club result cuts approximately 77.5% of total weight.
- All edges in the bipartite Davis Southern Women graph can be cut by the
  natural bipartition. Its 100% result is structurally expected and does not
  by itself establish solver superiority.
- Florentine Families achieved 85.0%; the three synthetic graphs achieved
  71.1–78.0%.
- Observed runtimes were 0.698–1.430 s on these small instances. This is not
  enough to establish a runtime scaling law.

The results demonstrate graph integration and useful candidate cuts.
Without exact optima, competing heuristic baselines and matched runtime
comparisons, the cut ratios do not establish approximation ratios or
state-of-the-art performance. See [NetworkX helper](../networkx_enhancer.py).
