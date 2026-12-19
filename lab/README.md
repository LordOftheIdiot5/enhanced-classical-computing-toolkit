# ECT Public Lab

Minimal public workbench: run a fixed Ising benchmark, record results, show a leaderboard.

**Stack (honest):** CPU/GPU does the solve; results are plain JSON. Optional POST to a nordl API later. No “GPU network layer.”

## Launch from GitHub (no PC required)

Standard GitHub-hosted runners are **CPU-only** (no CUDA GPU).

1. Open the repo on GitHub  
2. **Actions** → **ECT Public Lab Run** → **Run workflow**  
3. Leave defaults (n=128) or set n / sweeps / replicas  
4. Wait for the green check  
5. Workflow commits an updated `lab/runs.json`  
6. Leaderboard (after Pages is on):  
   `https://LordOftheIdiot5.github.io/enhanced-classical-computing-toolkit/lab/leaderboard.html`

Also runs weekly on a schedule and when lab/solver files change.

**GPU numbers** still need Colab or your own CUDA machine (`gpu_batch_pt`). GitHub free runners cannot replace that.

## Local (optional)

```bash
pip install numpy torch
python lab/client_run.py --method cpu_pt --n 128 --sweeps 400 --replicas 6
python -m http.server 8000
# http://localhost:8000/lab/leaderboard.html
```

## GitHub Pages

**Settings → Pages** → Deploy from branch `main` → `/ (root)`.  
Board URL:  
`https://LordOftheIdiot5.github.io/enhanced-classical-computing-toolkit/lab/leaderboard.html`

## Schema

See `schema.json`. Historical T4 GPU summaries are already in `runs.json`.
