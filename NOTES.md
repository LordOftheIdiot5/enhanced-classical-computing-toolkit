# Research Notes & Observations (Dec 2026)

## Scaling (parallel annealed p-bit, fixed 1200 sweeps)

| n    | Energy   | Time  |
|------|----------|-------|
| 50   | -174     | 0.06s |
| 100  | -529     | 0.07s |
| 150  | -949     | 0.08s |
| 200  | -1432    | 0.09s |

Time stays almost flat thanks to NumPy vectorization of the checkerboard update.

## Long-run behaviour (n=100, 5000 sweeps)

- Best energy is typically found in the first 10-30% of the schedule.
- After that the sampler fluctuates inside a local basin; best energy stops improving.
- Single very long runs therefore have diminishing returns.

## Multi-start / reheating

12 independent annealed runs on the same n=100 instance:
- Best: -507.3
- Mean: -502.9
- Std: ~3.8

Multiple shorter runs explore more basins and are more efficient for the same total compute than one extremely long run.

## What sticks out

1. Parallel checkerboard + annealing is currently the strongest practical mode in this toolkit.
2. Hybrid QI + p-bit is promising but not yet consistently superior to a well-tuned annealed parallel run.
3. Stochastic bitstream matmul is correct in spirit but still too slow in pure Python for large matrices.
4. The algorithm is stable over long time (no divergence or numerical blow-up). It simply plateaus.
5. Next high-value improvements: parallel tempering (replica exchange), true GPU checkerboard kernels, and better multi-start orchestration.

## Long-running tasks recommendation

For tasks that must run a long time:
- Prefer many independent annealed runs (or periodic reheating) over one single ultra-long trajectory.
- Keep a global best across restarts.
- Optionally add parallel tempering later for even better mixing.
