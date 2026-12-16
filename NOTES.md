# Research Notes – Parallel Tempering, GPU path, Applications

## Parallel Tempering Results

| n   | Single replica | Parallel Tempering (8 replicas) | Swap acceptance |
|-----|----------------|---------------------------------|-----------------|
| 60  | -232.7         | -232.7                          | high            |
| 100 | -526.4         | -529.0                          | ~0.9            |
| 150 | -906.3         | **-975.0**                      | ~0.95           |

On harder / larger instances PT finds clearly better energies.

## Applications

- **Max-Cut** (n=80 random graph): runs cleanly with PT.
- **Number Partition**: after correcting the Ising mapping sign, routinely reaches diff 0–8 on 16-number instances (perfect or near-perfect splits).
- **2-Machine Scheduling**: treated as number partition; makespan close to the theoretical lower bound on small instances.

## GPU-ready path

`pbit_torch` implements the same checkerboard annealed dynamics in PyTorch. It automatically uses CUDA when present. Current sandbox is CPU-only, but the code is ready.

## Long-running behaviour (updated)

- Parallel Tempering is the preferred method for longer runs: replicas at high T keep exploring while low-T replicas exploit.
- Swap acceptance in the 0.2–0.5 range is usually ideal; very high acceptance means temperatures are too close.
- Multi-start + PT remains more effective than one extremely long single trajectory.

## Next possible steps

- Adaptive temperature ladder
- True multi-GPU replica distribution
- Larger G-set Max-Cut benchmarks
- Integration with specialized p-bit libraries for hybrid classical acceleration
