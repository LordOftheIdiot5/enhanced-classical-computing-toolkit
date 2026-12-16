# Sparse Matrix Scaling Benchmark

Reported experimental session: 2026-12-16. Measurements supplied by the
experimenter; raw logs, the exact graph seed and peak VRAM readings are not
included.

## Experiment setup

- Problem: random sparse Ising model (nominal average degree 10)
- Memory comparison: SciPy sparse CSR vs. dense NumPy arrays
- Hardware: CPU for memory comparison; Tesla T4 for sparse solver

## Memory results

| N | Edges | Sparse memory | Dense memory | Savings |
|---|---:|---:|---:|---:|
| 1,000 | 5,000 | 0.14 MB | 8.00 MB | **59x** |
| 5,000 | 25,000 | 0.68 MB | 200.00 MB | **294x** |
| 10,000 | 50,000 | 1.36 MB | 800.00 MB | **589x** |
| 50,000 | 250,000 | 6.80 MB | 20,000.00 MB | **2941x** |

The table reproduces the reported CPU storage estimates (rounded). The
dense column corresponds to eight bytes per entry (float64); it is not a
dtype-matched comparison with the float32 GPU solver. Sparse CSR storage
depends on index width, value dtype and whether both edge orientations
are stored. PyTorch COO uses different storage: two int64 indices and one
float32 value per stored entry, plus overhead. The 6.80 MB figure is not
a measurement of total peak GPU memory or CUDA allocator reservations.

## GPU performance results (N=50,000)

- Reported sweep time: 1.59 seconds
- Sweeps: 1,000
- Reported throughput: 628.8 sweeps/second (rounding of time/throughput)
- Best observed energy: -1867.7

The native PyTorch [sparse solver](../ect/sparse_solver.py) performs
synchronous spin updates and retains the best energy encountered. It
does not certify an optimum. For standard undirected Ising use, supply
both orientations of each edge with the same weight and no self-loops.
The exact COO orientation/symmetry convention used for the reported run
was not recorded. The table therefore should not be treated as a
reproduction on the symmetric example in the README.

## Conclusion

Sparse matrix support avoids quadratic dense storage and enables large
graph experiments on ordinary hardware. The 50,000-node result is a
promising throughput measurement, not evidence of optimality or
validated million-node operation. Further work should record peak GPU
memory, graph generation/seed, dtype, exact timing boundaries, quality
baselines, and repeated trials.
