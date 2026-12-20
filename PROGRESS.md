# PROGRESS

_Last updated: 2026-12-20 ~11:00, M4 runs (labyrinth/flag) in progress._

## Status
| Milestone | State |
|-----------|-------|
| M1 grid + baselines + tests | DONE |
| M2 NCA + fitness | DONE |
| M3 evolve spots | DONE (0.40 ± 0.04, 5/5 seeds form spots) |
| M4 all targets | stripes DONE (0.40 ± 0.04); labyrinth 4/5; flag queued |
| M5 comparison + robustness | script written (`experiments/m5_compare.py`), not yet run on all targets |
| M6 rule interpretation | script written + validated on Gray-Scott, first spots results |
| M7 ablations | script written (`experiments/m7_ablations.py`), not run |
| M8 README + figures + demo | demo generator written + checked in browser; README todo |

## Done
- M1: baselines (Gray-Scott incl. anisotropic, Wolpert), pattern statistics, tests.
- M2: batched NCA (grouped conv), tasks, CMA-ES / OpenAI-ES / GA, fitness v2, runner, docs/fitness.md, docs/method.md.
- M3 partial: spots seeds 0-3 test fitness 0.41, 0.38, 0.45, ~0.41 (GS spots ~0.87 on the same scale).
- M6 tooling: `morphogen/interpret.py` (function-class MLP test, backward-elimination sparse
  regression, filter importance, causal filter ablation, fixed points, lattice dispersion).
  Validated on Gray-Scott (exact equations recovered; RD class R2 ~0.97).

## Background queue at the time of writing
1. `evolve.py` labyrinth then flag (logs/labyrinth.log, logs/flag.log)
2. when `results/runs/flag/aggregate.json` exists: `m7_ablations.py` (logs/ablations.log) AND
   concurrently `m6_interpret.py` then `m5_compare.py` (logs/m6_all.log, logs/m5_all.log)
If the session died, check which outputs exist and re-run the missing commands (runs resume).

## In progress / next exact steps
1. Wait for background chain: `logs/stripes.log`, `logs/labyrinth.log`, `logs/flag.log`
   (each 5 seeds, ~5 min/seed). Check `results/runs/<target>/aggregate.json` and `seeds.png`.
2. Quick OpenAI-ES sanity run before ablations (sigma 0.1, lr 0.03), then
   `python experiments/m7_ablations.py` (~40 runs, ~3.5 h).
3. `python experiments/m5_compare.py` and `python experiments/m6_interpret.py` once all targets exist.
4. `python experiments/m8_export_web.py`, README, FINAL_SUMMARY.md.

## Known bugs / caveats
- Stdout of `experiments/evolve.py` is block-buffered when redirected: use `python -u`
  (each run also writes `results/runs/<name>/seed<k>/log.txt` line by line).
- Windows: set `PYTHONUTF8=1` (some outputs contain unicode).
- GPU runs are deterministic per machine (cuDNN deterministic), not necessarily across GPUs.

## How to resume
```powershell
cd D:\rayanportfolio\morphogen
$env:PYTHONUTF8=1
.venv\Scripts\python.exe -m pytest -q
# finished seeds are skipped automatically:
foreach ($t in "spots","stripes","labyrinth","flag") { .venv\Scripts\python.exe -u experiments\evolve.py --config configs\$t.yaml }
.venv\Scripts\python.exe -u experiments\m7_ablations.py
.venv\Scripts\python.exe experiments\m5_compare.py
.venv\Scripts\python.exe experiments\m6_interpret.py
.venv\Scripts\python.exe experiments\m8_export_web.py
```
Environment: `.venv` (torch 2.6.0+cu124). Recreate with
`uv venv .venv --python 3.12; uv pip install -p .venv torch --index-url https://download.pytorch.org/whl/cu124; uv pip install -p .venv -r requirements.txt; uv pip install -p .venv -e .`
(keep caches on D: — `$env:UV_CACHE_DIR="D:\cache\uv"`).
