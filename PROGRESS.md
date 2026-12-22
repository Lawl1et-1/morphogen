# PROGRESS

_Last updated: 2026-12-20 16:10. ALL MILESTONES DONE._

## Status
| Milestone | State |
|-----------|-------|
| M1 grid + baselines + tests | DONE |
| M2 NCA + fitness | DONE |
| M3 evolve spots | DONE (0.40 ± 0.04, 5/5) |
| M4 all targets | DONE: stripes 0.40 ± 0.04 (5/5), labyrinth v2 0.38 ± 0.03 (5/5), flag v2 0.50 ± 0.08 (two bands 4/5, no clean flag); v1 failures in `results/runs/*_v1` |
| M5 comparison + robustness | DONE (`results/m5_compare/`) |
| M6 rule interpretation | DONE (`results/m6_interpret/`) |
| M7 ablations | DONE (`results/m7_ablations/`, 40 runs) |
| M8 README + figures + demo + FINAL_SUMMARY | DONE |

## Possible next steps (not started)
- `configs/flag_large.yaml` for 1–2 seeds: does a 10× budget give three bands?
- Backprop baseline; FitzHugh–Nagumo baseline; symbolic distillation (README §9).

## Known bugs / caveats
- Stdout of `experiments/evolve.py` is block-buffered when redirected: use `python -u`
  (each run also writes `results/runs/<name>/seed<k>/log.txt` line by line).
- Windows: set `PYTHONUTF8=1` (some outputs contain unicode).
- GPU runs are deterministic per machine (cuDNN deterministic), not necessarily across GPUs.

## How to resume
```powershell
cd morphogen   # repository root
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
(set `UV_CACHE_DIR` to put the uv cache on a drive with space).

## Pre-publication pass (2026-12-20)

- Results shrunk from 64.5 MB to 19.5 MB tracked (compact history.json, 32-colour GIFs,
  per-run emergence GIFs and reseed GIFs ignored; the scripts that write them are unchanged).
- Local absolute paths removed from PROGRESS.md (older commits still contain them).
- README: key findings, plain limitations, measured quick start; MIT LICENSE.
- Demo: method and key-results sections, EN | FR and Light | Dark toggles (English + light by default).
- Fresh-venv install from requirements.txt and a clean clone checked; one Gray-Scott test made
  device-independent (DECISIONS.md); 38 tests pass on CPU-only and CUDA installs.

## Improvement pass M9 / M10 (started 2026-12-21)

Every step skips finished work, so after an interruption rerun the same command.
Prefix: `$env:PYTHONUTF8=1; .venv\Scripts\python -u`.

| step | command | status |
|---|---|---|
| Fair baseline, fitness v3 checks | `experiments\m9_fair_baseline.py` | DONE |
| Pilot (3 arms, seeds 100 101) | `experiments\m9_budget.py run --arm <cma_v2/cma_v3/oes_v3> --seeds 100 101`, then `choose` | DONE: OpenAI-ES v3 (0.469 / 0.460 / 0.447) |
| Winner on 3 targets, 5 seeds | `experiments\m9_budget.py final --targets <t> --seeds <s>` (finished seeds are skipped, interrupted ones continue from their checkpoint), then `aggregate` | DONE (v2 fitness: spots 0.53, stripes 0.50, labyrinth 0.51) |
| Backprop baseline, 3 seeds | `experiments\m10_backprop.py --seeds 0 1 2` (plain), and the same with `--recover --name backprop_spots_recover`; both resume from their checkpoint | running |
| Flag v3 pilot, 2 seeds | `experiments\evolve.py --config configs\flag_v3.yaml` | DONE: third band in both seeds |
| Flag v3, other seeds | the same with `--seeds 0 3 4`, then once with `--seeds 0 1 2 3 4` for the summary | DONE: 3/5 seeds with three clean bands |
| M5 / M6 on the new flags | `--suffix _v3 --targets flag`, `--out m5_compare_flag_v3` / `--out m6_interpret_flag_v3 --skip-gs` | running |
| M5 / M6 on the new rules | `experiments\m5_compare.py --suffix _b600 --out m5_compare_b600 --targets <t>`, then `experiments\m6_interpret.py --suffix _b600 --out m6_interpret_b600 --skip-gs --targets <t>` | DONE |
| README, demo, FINAL_SUMMARY, push | | todo |
