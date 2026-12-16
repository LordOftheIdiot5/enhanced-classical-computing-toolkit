# Colab Tesla T4 GPU results

## Fair multi-replica PT (earlier single run)

n=500, 10 replicas, 800 sweeps:

| Backend | Energy | Time |
|---------|--------|------|
| CPU NumPy PT | −5849.3 | 7.186 s |
| GPU batched PT | **−5878.9** | **1.069 s** |
| **Speedup** | | **6.7×** |

## Multi-seed n=512 (5 seeds, 10 replicas, 800 sweeps)

| Seed | CPU E | CPU t | GPU E | GPU t | Speedup |
|------|-------|-------|-------|-------|--------|
| 0 | −6031.5 | 7.35 s | **−6044.5** | 1.01 s | 7.3× |
| 1 | −5975.2 | 8.84 s | **−5991.6** | 0.98 s | 9.0× |
| 2 | −6000.5 | 5.61 s | **−6005.1** | 1.25 s | 4.5× |
| 3 | −5984.0 | 6.33 s | **−6067.5** | 0.99 s | 6.4× |
| 4 | −5972.8 | 5.76 s | **−6028.0** | 1.24 s | 4.6× |

**Aggregates**

| | CPU | GPU |
|--|-----|-----|
| Energy mean ± std | −5992.8 ± 21.7 | **−6027.3 ± 27.1** |
| Time mean ± std | 6.78 ± 1.20 s | **1.09 ± 0.13 s** |
| **Mean speedup** | | **6.2×** |

GPU mean energy is **better** (lower) than CPU across seeds.

## Scaling curve (1 seed each)

| n | CPU t | GPU t | Speedup | CPU E | GPU E | ΔE (GPU−CPU) |
|---|-------|-------|---------|-------|-------|--------------|
| 256 | 2.24 s | 0.99 s | **2.3×** | −2138 | **−2149** | −11 |
| 512 | 5.61 s | 0.96 s | **5.9×** | **−6009** | −5953 | +56 |
| 1024 | 27.40 s | 1.10 s | **24.9×** | −16682 | **−16894** | **−211** |

Speedup grows strongly with n (GPU kernels amortize better).

## Equal wall-clock (n=512)

| | Sweeps | Time | Energy |
|--|--------|------|--------|
| CPU | 800 | 6.56 s | **−5977** |
| GPU | 5522 | 7.00 s | −5928 |

More GPU sweeps at equal time did **not** improve energy on this seed (GPU −5928 vs CPU −5977). So wall-clock speedup is robust; “more sweeps ⇒ better energy” is not automatic without better mixing / adaptive ladder on the GPU path.

## Takeaways

1. **~6× mean speedup** at n=512 on Tesla T4 for batched multi-replica PT.
2. **~25× speedup** at n=1024 on this run.
3. **Multi-seed mean energy favors GPU** at fixed sweeps.
4. Equal-time extra sweeps need better PT adaptation to convert into consistent quality wins.

## Reproduce (standalone Colab cell)

Use the standalone benchmark cell (no package import) from the project discussion, or:

```python
from ect.solver import AdaptivePT
# after fixing PYTHONPATH to repo root
```
