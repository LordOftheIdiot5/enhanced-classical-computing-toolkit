# ECT Research Memory (durable)

Retrievable project notes — keep this file updated so results and design lessons are not lost when sandboxes reset.

---

## Public Lab (visibility track) — 2026-12-19

**Path:** `lab/`

- `lab/client_run.py` — run fixed spin-glass instance, append to `lab/runs.json`
- `lab/leaderboard.html` — static leaderboard (GitHub Pages / local server)
- `lab/schema.json` — run record schema
- Optional `--post-url` for future nordl HTTPS API (same JSON)

**Claim for visitors:** Open classical p-bit/PT workbench; run on your machine; publish numbers to a public board.

**Not claimed:** GPU as a network transport to cloud servers.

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

## 1. Batched GPU Replica Annealing ✅

- Process all replicas as `(n_replicas, n)` on GPU.
- Correct local fields: `fields = s @ J_t` then slice.
- True PT needs temperature ladder **and** replica swaps.
- Entry: `AdaptivePT.torch_batch_pt` in `ect/solver.py`.

---

## 2. Stochastic Matmul ✅

- Bipolar: P(bit=1)=(x+1)/2; product via match probability; error ~1/√L.
- Chunk inner dimension; packbits for memory later.

---

## 3. Memory / CPU–GPU messaging

- Keep J resident on device when possible.
- `ect/memory_manager.py` (`CPUGPUMessagePassing`) for explicit transfers.
- Proximity air-gap channels are separate lab science, not the product network layer.

---

## Project identity

- **Goal:** more power from ordinary CPUs/GPUs on Ising/QUBO/Max-Cut-style tasks.
- **Visibility:** Public Lab leaderboard + honest numbers.
- **Repo:** https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit

*Last updated: 2026-12-19*
