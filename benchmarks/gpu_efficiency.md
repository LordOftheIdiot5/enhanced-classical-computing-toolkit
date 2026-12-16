# GPU Memory Management Benchmark

Reported experimental session: 2026-12-16. Measurements supplied by the
experimenter; raw timing logs and repeated trials are not included.

## Experiment: GPU-resident vs. naive transfer overhead

- GPU: Tesla T4
- Problem: random symmetric Ising matrix, N=2,000
- Data: 16.00 MB (float32)
- Iterations: 20 matrix multiplications (simulated iterative solver steps)

| Method | Time (s) | Relative speed |
|---|---:|---:|
| Naive GPU (upload J every iteration) | 0.2725 | 1.00x |
| GPU-resident (upload J once, pinned memory) | 0.1248 | **2.18x** |

Time saved: 0.1477 s (54.2% reduction).

## Analysis

Keeping the problem matrix resident on the GPU avoids repeated PCIe
transfers. This is useful for iterative solvers such as Parallel Tempering.
The result is specific to this matrix-multiplication workload, not a measured
2.18x end-to-end speedup for every ECT solver.

Implementation: [CPUGPUMessagePassing](../ect/memory_manager.py) uses
page-locked host buffers, non-blocking CUDA copies and explicit stream
synchronization. Pinning supports DMA transfers; it does not make device
memory copies zero-copy. Only results need to be copied back when the
matrix remains cached.

## Next steps

Measure end-to-end solver timings (including initialization and results),
peak allocated/reserved VRAM, repeated trials, and transfer overlap.
The public send/receive calls currently synchronize before returning.
