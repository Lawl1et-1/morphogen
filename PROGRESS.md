# PROGRESS

_Last updated: 2026-12-20 11:25. Flag v2 + labyrinth v2 (5 seeds each) and M7 ablations running._

## Status
| Milestone | State |
|-----------|-------|
| M1 grid + baselines + tests | DONE (metrics regenerated with fitness v2) |
| M2 NCA + fitness | DONE |
| M3 evolve spots | DONE (0.40 ± 0.04, 5/5 seeds form spots) |
| M4 all targets | stripes DONE (0.40 ± 0.04, 5/5). labyrinth v1 FAILED in 3/5 (stripes), flag v1 FAILED (noise exploit): both archived as `results/runs/*_v1`, fitness fixed (DECISIONS M4), v2 runs in progress |
| M5 comparison + robustness | script ready, spots done once; re-run on all targets after M4 |
| M6 rule interpretation | script ready, validated on Gray-Scott; run on all targets after M4 |
| M7 ablations | running (40 runs) |
| M8 README + figures + demo | generators written; README todo |

## Background queue at the time of writing
- `logs/labyrinth_v2.log`: `evolve.py --config configs/labyrinth.yaml --seeds 0 1 2 3 4`
- `logs/flag_v2.log`: `evolve.py --config configs/flag.yaml --seeds 0 1 2 3 4`
- `logs/ablations.log`: `m7_ablations.py`
All three skip finished seeds when re-run.

## Next exact steps
1. When labyrinth/flag finish: check `results/runs/<t>/seeds.png`, `aggregate.json`; commit.
2. `python experiments/m6_interpret.py` then `python experiments/m5_compare.py` (GPU).
3. When ablations finish: `python experiments/m7_ablations.py --table`; commit.
4. `python experiments/m8_figures.py`, `python experiments/m8_export_web.py`.
5. README.md (merge README_DRAFT_STATIC.md, then delete it), FINAL_SUMMARY.md.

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
.venv\Scripts\python.exe experiments\m6_interpret.py
.venv\Scripts\python.exe experiments\m5_compare.py
.venv\Scripts\python.exe experiments\m8_figures.py
.venv\Scripts\python.exe experiments\m8_export_web.py
```
Environment: `.venv` (torch 2.6.0+cu124). Recreate with
`uv venv .venv --python 3.12; uv pip install -p .venv torch --index-url https://download.pytorch.org/whl/cu124; uv pip install -p .venv -r requirements.txt; uv pip install -p .venv -e .`
(keep caches on D: — `$env:UV_CACHE_DIR="D:\cache\uv"`).
