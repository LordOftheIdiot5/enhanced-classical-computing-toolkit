# ECT: What have we demonstrated, and what remains research?

## Summary

The 2026-12-16 session extends the Enhanced Classical Computing Toolkit
(ECT) with practical CPU/GPU optimization building blocks and empirical
results. All new session measurements below were reported by the
experimenter on a Tesla T4 session; this commit is not an independent GPU
reproduction.

## What is real?

| Finding | Reported result | Scope |
|---|---|---|
| GPU-resident data | 2.18x speedup | 20 matrix multiplications, N=2,000 |
| Real-world MAX-CUT | 77.5%, 100%, 85.0% | Karate, Davis, Florentine |
| Sparse throughput | 50,000 nodes, 1.59 s, 628.8 sweeps/s | One 1,000-sweep heuristic run |
| Sparse storage | 6.80 MB vs. 20,000 MB | CPU CSR vs. dense float64 estimate; not peak VRAM |
| Batched replica execution | 2.051 s | N=500, ten replicas, 1,000 sweeps |
| Stochastic matmul | Lower mean energy, 590–3,000x slower | Five trials per method, CPU stochastic arithmetic |

These findings build on the [earlier Colab T4 PT benchmarks](benchmarks/COLAB_T4_RESULTS.md),
including the equal-wall-clock caveat, rather than replacing them.

## What might be new?

- Hybrid continuous quantum-inspired search with p-bit local search and
  adaptive temperature ladders is an interesting integration direction.
  Establishing algorithmic novelty requires a literature review and
  evidence that the integrated method improves on appropriate baselines.
- Stochastic bitstream matmul may provide useful noise for local search.
  The current evidence is exploratory; matched-noise and matched-time
  controls are needed to distinguish mechanism from chance.
- Explicit CPU/GPU send/receive and persistent device caching make an
  established HPC technique accessible in this optimization toolkit.
- Reporting negative results and baseline wins, such as dense modular
  Max-Cut or simple scheduling tasks, is essential for credible research.

## Boundaries

The new sparse and batched modules are Ising heuristics rather than
optimality-certified solvers. Synchronous updates, or parity masks on
arbitrary graphs, are not exact single-site Gibbs sampling. The batched
standalone class uses a fixed temperature ladder without replica swaps;
the existing AdaptivePT implementation is the reference for replica
exchange. No controlled 10–50x comparison was supplied for the new
standalone batched class. There is no demonstrated million-node run,
recorded peak GPU memory, or claim of production readiness.

## Next experiments

1. Record seeds, dependency versions, generated matrix/graph parameters,
   timing boundaries and raw results.
2. Compare solution quality at equal sweeps and equal wall time with
   greedy, random, exact small-instance and established solver baselines.
3. Test symmetric sparse inputs, graph coloring, and replica exchanges;
   profile GPU memory and transfers at larger sizes.
4. Test bit-packed stochastic arithmetic against both exact computation
   and simple injected noise, measuring quality per unit time.

ECT is a promising experimental research foundation. These results support
further investigation, not a claim of established scientific novelty or
state-of-the-art optimality.
