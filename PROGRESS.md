# PROGRESS

_Last updated: M1 complete._

## Status
| Milestone | State |
|-----------|-------|
| M1 grid + baselines + tests | DONE |
| M2 NCA + fitness | next |
| M3 evolve spots | todo |
| M4 all targets | todo |
| M5 comparison + robustness | todo |
| M6 rule interpretation | todo |
| M7 ablations | todo |
| M8 README + figures + demo | todo |

## Done
- M1: `morphogen/baselines.py` (Gray-Scott incl. anisotropic diffusion, Wolpert flag),
  `morphogen/fitness.py` (spectrum, anisotropy, Euler number, periodic components, target
  scores, flag score, stability), `morphogen/viz.py`, tests (16 passing),
  `experiments/m1_baselines.py` -> `results/m1_baselines/{gallery.png, gs_*.gif, metrics.json}`.

## In progress / next exact step
- M2: write `morphogen/nca.py` (batched over individuals: params tensor (P, n)), tests for the
  update, then `docs/fitness.md`.

## Known bugs / caveats
- none yet

## How to resume
```powershell
cd D:\rayanportfolio\morphogen
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe experiments\m1_baselines.py
```
(Environment: `.venv` with torch 2.6.0+cu124; recreate with
`uv venv .venv --python 3.12; uv pip install -p .venv torch --index-url https://download.pytorch.org/whl/cu124; uv pip install -p .venv -r requirements.txt; uv pip install -p .venv -e .`
and keep caches on D: — set UV_CACHE_DIR=D:\cache\uv.)
