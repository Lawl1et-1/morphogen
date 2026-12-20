# PROGRESS

_Last updated: 2026-12-20 13:45. Only M7 ablations still running._

## Status
| Milestone | State |
|-----------|-------|
| M1 grid + baselines + tests | DONE (metrics regenerated with fitness v2) |
| M2 NCA + fitness | DONE |
| M3 evolve spots | DONE (0.40 ± 0.04, 5/5) |
| M4 all targets | DONE: stripes 0.40 ± 0.04 (5/5), labyrinth v2 0.38 ± 0.03 (5/5), flag v2 0.50 ± 0.08 (two bands 4/5, no clean flag). v1 failures in `results/runs/*_v1` |
| M5 comparison + robustness | DONE (`results/m5_compare/`) |
| M6 rule interpretation | DONE (`results/m6_interpret/`) |
| M7 ablations | RUNNING (two processes: `logs/ablations.log`, `logs/ablations_b.log`) |
| M8 README + figures + demo | figures + demo DONE; README + FINAL_SUMMARY drafted, M7 section missing |

## Next exact steps
1. When both ablation logs end: `python experiments/m7_ablations.py --table` ->
   `results/m7_ablations/ablations.md/png`; look at the numbers.
2. Fill the `<!-- M7 -->` section and the M7 summary bullet in README.md; the ablation
   row in FINAL_SUMMARY.md.
3. Run pytest, commit, update this file.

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
