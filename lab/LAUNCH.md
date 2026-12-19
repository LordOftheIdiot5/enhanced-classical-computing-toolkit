# Launch checklist (GitHub only)

## One-time

1. [ ] Repo **Settings → Actions → General** → allow Actions / read-write for workflows if needed (contents write is in the workflow).
2. [ ] **Settings → Pages** → Source: branch `main`, folder `/ (root)` → Save.
3. [ ] Wait 1–2 minutes for Pages to build.

## Every run (no PC)

1. [ ] **Actions** tab → **ECT Public Lab Run** → **Run workflow** → green button.
2. [ ] Open the finished workflow → confirm `lab/client_run.py` printed energy/time.
3. [ ] **Code** → `lab/runs.json` should have a new line (bot commit).
4. [ ] Open leaderboard:  
   https://LordOftheIdiot5.github.io/enhanced-classical-computing-toolkit/lab/leaderboard.html  
   Refresh if cached.

## Limits

| Where | What you get |
|--------|----------------|
| GitHub Actions | CPU PT auto-runs + public `runs.json` |
| GitHub Pages | Public leaderboard HTML |
| Colab T4 | Real GPU speedups (manual) |

That is enough for “people can see something running without your laptop.”
