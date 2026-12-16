# ECT Research Memory (durable)

Retrievable project notes — keep this file updated so results and design lessons are not lost when sandboxes reset.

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

### Equal wall-clock caveat

More GPU sweeps at equal time did not always improve energy; fixed-sweep quality is strong, equal-time quality needs better mixing/adaptive ladder on GPU.

Full tables: `benchmarks/COLAB_T4_RESULTS.md`

---

## 1. Batched GPU Replica Annealing ✅

- Process **all replicas simultaneously** as a 2D tensor `(n_replicas, n)`.
- Yields large speedups (e.g. ~1–2 s for N≈500 with 10 replicas on T4; multi-seed mean ~1.1 s at n=512).
- **Key fix for local fields:** use full matmul then slice, e.g. `fields = s @ J_t` then `fields[:, black]` — not an incorrect partial contraction.
- Related note from experiments: prefer selecting rows carefully (`J_t[black]` patterns) vs wrong column broadcast (`J_t[:, black]` misuse); always verify against `h_i = (J s)_i`.
- This saturates GPU cores and is **much faster** than sequential per-replica Python loops (order-of-magnitude gains; scaling showed up to ~25× vs NumPy PT at n=1024).
- For **true Parallel Tempering**, keep a temperature ladder **and** periodic neighbor replica swaps — batched updates alone are multi-start annealing unless swaps are included.
- Implementation entry point: `AdaptivePT.torch_batch_pt` in `ect/solver.py`.

---

## 2. Correct Stochastic Matmul Implementation ✅

- **Bipolar bitstream:** for value \(x \in [-1, 1]\),
  \[
  P(\mathrm{bit}=1) = \frac{x+1}{2}
  \]
- **Product via XNOR:** matching bits relate to the product; convert with
  \[
  \mathbb{E}[A \cdot B] = 2\,P(\mathrm{match}) - 1
  \]
  (bipolar convention).
- **Chunk the contraction dimension** (inner dim / M) so stream tensors do not blow memory.
- **Error scaling:** relative error scales as ~\(1/\sqrt{L}\) with bitstream length \(L\)
  - example observed pattern: ~0.089 at L=1024 → ~0.045 at L=4096.
- Stochastic matmul remains approximate and slower in pure Python/NumPy; GPU bit-packed kernels would be the production path.

---

## 3. Memory Management ✅

- For large matrices (**N ≥ 200**), pure NumPy broadcasting of full bitstream tensors hits memory limits.
- **Chunking** (e.g. `chunk_size=10` or similar along the inner dimension) keeps usage reasonable.
- For production, **`np.packbits`** (or GPU equivalent) can reduce memory by ~**8×**, with careful pack/unpack and popcount/XNOR logic.
- Prefer: stream chunk → accumulate → discard chunk, rather than materializing full `(..., L)` arrays.

---

## Project identity (quick)

- **Goal:** extract more power from ordinary CPUs/GPUs on Ising/QUBO/Max-Cut-style tasks via p-bit / Parallel Tempering ideas.
- **Strongest evidence:** frustrated spin-glass quality vs greedy; **GPU batched PT speedups** on Tesla T4.
- **Repo:** https://github.com/LordOftheIdiot5/enhanced-classical-computing-toolkit

---

*Last updated: 2026-12-16 — stored so results remain retrievable beyond sandbox lifetime.*
