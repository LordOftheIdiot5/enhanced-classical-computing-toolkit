# ECT Public Lab

Minimal public workbench: run a fixed Ising benchmark, record results, show a leaderboard.

**Stack (honest):** local CPU/GPU does the solve; results are plain JSON. Optional later: POST the same JSON to a nordl server over HTTPS/GraphQL. No “GPU network layer.”

## Quick start

```bash
cd enhanced-classical-computing-toolkit
pip install numpy torch

# CPU run (works everywhere)
python lab/client_run.py --method cpu_pt --n 128 --sweeps 400 --replicas 6

# GPU run (CUDA machine / Colab)
python lab/client_run.py --method gpu_batch_pt --n 128 --sweeps 400 --replicas 6 --device cuda

# Open leaderboard (local)
# open lab/leaderboard.html in a browser, or serve the repo root:
python -m http.server 8000
# then visit http://localhost:8000/lab/leaderboard.html
```

Each run **appends** one object to `lab/runs.json`.

## Fixed benchmark instances

So people compare apples to apples:

| instance_id | n | description |
|-------------|---|-------------|
| `sg_128_seed42` | 128 | dense spin-glass, seed 42 |
| `sg_256_seed42` | 256 | dense spin-glass, seed 42 |
| `sg_512_seed42` | 512 | dense spin-glass, seed 42 |

Default client uses `sg_128_seed42` for a fast demo.

## Run record schema

See `lab/schema.json`. Every run includes: timestamp, instance_id, method, device, energy, time_sec, sweeps, replicas, seed, ect_version note.

## GitHub Pages (make it visible)

1. Repo **Settings → Pages** → deploy from branch `main`, folder `/ (root)` or `/docs`.
2. If using root: leaderboard at  
   `https://LordOftheIdiot5.github.io/enhanced-classical-computing-toolkit/lab/leaderboard.html`
3. Commit updated `lab/runs.json` when you want public numbers refreshed.

## Optional cloud POST (later)

```bash
python lab/client_run.py --method cpu_pt --n 128 --post-url https://your-nordl-api.example/runs
```

Sends the same JSON body as one run record. Server not included in this MVP.
