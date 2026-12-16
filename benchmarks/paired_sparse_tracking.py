"""Paired sparse annealer benchmark against the pre-optimization loop."""
import argparse
import json
import statistics
import torch
from ect.sparse_solver import GPUSparseAnnealer

# Load the exact original implementation separately in the benchmark runner.
def run(reference_class, n=1000, sweeps=200, seeds=5, device="cpu"):
    g = torch.Generator().manual_seed(123)
    u = torch.randint(n, (5*n,), generator=g)
    v = torch.randint(n, (5*n,), generator=g)
    mask = u != v
    u, v = u[mask], v[mask]
    w = torch.randn(len(u), generator=g)
    rows, cols, weights = torch.cat([u,v]), torch.cat([v,u]), torch.cat([w,w])
    results = []
    for seed in range(seeds):
        pair = {}
        order = [("reference", reference_class), ("candidate", GPUSparseAnnealer)]
        if seed % 2:
            order.reverse()
        for name, cls in order:
            torch.manual_seed(seed)
            solver = cls(device=device)
            if solver.device.type != torch.device(device).type:
                raise RuntimeError("Requested device unavailable")
            out = solver.solve(rows, cols, weights, n, n_sweeps=sweeps)
            spins = torch.as_tensor(out["spins"])
            energy = float(-0.5 * (weights * spins[rows] * spins[cols]).sum())
            if not torch.isclose(torch.tensor(energy), torch.tensor(out["energy"]), rtol=1e-5, atol=1e-3):
                raise AssertionError("Returned energy does not match spins")
            pair[name] = {"energy": out["energy"], "seconds": out["time"], "spins": spins.tolist()}
        pair["same_spins"] = pair["reference"].pop("spins") == pair["candidate"].pop("spins")
        pair["seed"] = seed
        results.append(pair)
    return {"device": device, "torch": torch.__version__, "nodes": n, "sweeps": sweeps,
            "median_speedup": statistics.median(x["reference"]["seconds"]/x["candidate"]["seconds"] for x in results),
            "all_same_spins": all(x["same_spins"] for x in results), "trials": results}

if __name__ == "__main__":
    import runpy
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True, help="Path to original sparse_solver.py")
    p.add_argument("--device", default="cpu")
    p.add_argument("--nodes", type=int, default=1000)
    p.add_argument("--sweeps", type=int, default=200)
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    print(json.dumps(run(runpy.run_path(a.reference)["GPUSparseAnnealer"], a.nodes, a.sweeps, a.seeds, a.device), indent=2))
