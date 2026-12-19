# ECT Research Memory (durable)

Results and design lessons that should survive sandbox resets.

---

## GPU performance marker (Colab Tesla T4)

**Tag:** `pbit-pt-gpu-t4-6x`

### Multi-seed n=512 (10 replicas, 800 sweeps)

| Metric | CPU NumPy PT | GPU batched PT |
|--------|--------------|----------------|
| Energy mean ± std | −5992.8 ± 21.7 | **−6027.3 ± 27.1** |
| Time mean ± std | 6.78 ± 1.20 s | **1.09 ± 0.13 s** |
| **Mean speedup** | | **6.2×** |

### Scaling (speedup vs n)

| n | Speedup |
|---|--------|
| 256 | 2.3× |
| 512 | 5.9× |
| 1024 | **24.9×** |

### Fair single-run (n=500)

- CPU PT: E=−5849.3, t=7.186 s
- GPU batch PT: E=−5878.9, t=1.069 s → **6.7×**

Full tables: `benchmarks/COLAB_T4_RESULTS.md`

---

## Technical notes

1. **Batched GPU replicas** — tensor `(R, n)`; correct fields `s @ J`; PT needs swaps.
2. **Stochastic matmul** — bipolar streams; error ~1/√L; chunk memory.
3. **CPU–GPU messaging** — keep data resident; not a cross-machine network.

---

## Direction (honest)

- **Worth keeping:** solvers, GPU batch PT, sparse path, real T4 numbers, WRITEUP limits.
- **Removed:** empty GitHub Actions “lab” / leaderboard theater (no discovery, no customers).
- **Next value:** one falsifiable science question (e.g. equal-time hybrid PT) or one real domain use — not more CI scaffolding.

*Updated: 2026-12-19 — lab visibility MVP removed.*
