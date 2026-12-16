# Measured Improvement – Local Hard Problem Optimizer

## Honest results so far

### 2-way Number Partition / 2-machine scheduling
Greedy LPT is already near-optimal on many random instances. Our Parallel Tempering solver is competitive but **not consistently better** and is slower. This is expected: 2-way partition is a relatively easy combinatorial problem for greedy methods.

### Max-Cut (random graphs)
- Clearly beats pure random search (+20 to +60 cut value on n=40..80).
- Versus multi-start greedy local search: mixed (sometimes slightly better, sometimes slightly worse).
- Greedy local search is strong on Erdős–Rényi graphs; harder structured graphs may show larger gaps.

### Frustrated Spin-Glass (harder landscape)
| n   | Random   | Greedy local | **Our PT** | Δ vs Greedy |
|-----|----------|--------------|------------|-------------|
| 50  | -79      | -176         | -176       | 0           |
| 80  | -120     | -368         | -368       | 0           |
| 100 | -146     | -485         | **-509**   | **-24**     |

On larger frustrated instances PT finds **meaningfully better** energies than strong greedy local search.

## Where the optimizer actually enhances something

1. **Hard Ising / spin-glass style energy minimization** – real improvement over greedy.
2. **Max-Cut as a better-than-random solver** – reliable gain; occasional gain vs greedy.
3. **Longer runs with Parallel Tempering** – better basin exploration than single-trajectory local search.
4. **2-way scheduling/partition** – use greedy first; PT is optional polish, not the main win.

## Practical product framing

Ship the Local Hard Optimizer as:
- A **spin-glass / QUBO / Max-Cut solver** for modest sizes (n ≲ 200–500 on CPU)
- A teaching / research tool that demonstrates probabilistic & parallel-tempering methods
- A component inside larger pipelines where the problem is already formulated as Ising/QUBO

Do **not** claim large wins on 2-machine makespan versus LPT; the data does not support that.
