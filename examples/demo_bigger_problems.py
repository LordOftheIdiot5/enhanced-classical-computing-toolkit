"""
Demonstration of the Enhanced Solver Toolkit on larger problem instances.
"""

import numpy as np
import time
from enhanced_solver import EnhancedSolverToolkit

def main():
    toolkit = EnhancedSolverToolkit(seed=123)

    print("=" * 60)
    print("BIG DEMO 1: 100-spin Ising spin glass")
    print("=" * 60)
    n = 100
    J = np.random.randn(n, n)
    J = (J + J.T) / 2
    np.fill_diagonal(J, 0)

    t0 = time.time()
    spins, energy = toolkit.pbit_ising_sampler(J, n_sweeps=2000, T=0.75)
    t1 = time.time()
    print(f"p-bit energy : {energy:.2f}")
    print(f"Time         : {t1-t0:.2f} s")

    print("\n" + "=" * 60)
    print("BIG DEMO 2: 20-dimensional Rastrigin")
    print("=" * 60)
    def rastrigin(x):
        A = 10
        return A * len(x) + np.sum(x**2 - A * np.cos(2 * np.pi * x))

    bounds = [(-5.12, 5.12)] * 20
    t0 = time.time()
    x_opt, f_opt = toolkit.qi_optimize(rastrigin, bounds, n_pop=120, n_gen=150)
    t1 = time.time()
    print(f"Best value   : {f_opt:.4f}  (global minimum = 0)")
    print(f"Time         : {t1-t0:.2f} s")

    print("\n" + "=" * 60)
    print("DEMO 3: Stochastic Matrix Multiplication")
    print("=" * 60)
    A = np.random.uniform(-0.7, 0.7, (10, 12))
    B = np.random.uniform(-0.7, 0.7, (12, 8))
    C_exact = A @ B

    t0 = time.time()
    C_approx = toolkit.stochastic_matmul(A, B, bitstream_len=1024)
    t1 = time.time()
    rel_err = np.linalg.norm(C_exact - C_approx) / (np.linalg.norm(C_exact) + 1e-12)
    print(f"Relative error : {rel_err:.3f}")
    print(f"Time           : {t1-t0:.3f} s")
    print("(Educational implementation — real hardware bitstreams would be far more efficient)")

if __name__ == "__main__":
    main()
