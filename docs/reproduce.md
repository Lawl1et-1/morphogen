# Reproduce

Every command behind the results. Quick start and the short version are in the [README](../README.md).

## 7. Reproduce

### Quick start (smoke test, ≈5 min of compute on CPU)

```powershell
git clone https://github.com/Lawl1et-1/morphogen.git
cd morphogen
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
$env:PYTHONUTF8=1
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -u experiments\evolve.py --config configs\spots.yaml --seeds 0 --name quickstart --set evo.generations=20
```

This was checked from a fresh clone in a new virtual environment (CPU-only torch from PyPI): the
install downloads about 4 minutes' worth of packages, the 64 tests take about 30 s, and the last
command runs 20 CMA-ES generations of the spots task in about 5 minutes (≈16 s per generation on
a laptop CPU), writing `results/runs/quickstart/seed0/final.png`. It is a smoke test, not a
reproduction: in a 30-generation check the best rule was found at generation 19, with test
fitness 0.08, far from a spot pattern; the reported runs use 400 generations and reach 0.40 ± 0.04. On Linux or macOS,
use `.venv/bin/` instead of `.venv\Scripts\` and `export PYTHONUTF8=1`.

### Full pipeline

```powershell
# environment (Python 3.10+; CPU works, CUDA used here)
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
$env:PYTHONUTF8=1
.venv\Scripts\python -m pytest -q                                 # 64 unit tests, ~30 s

.venv\Scripts\python experiments\m1_baselines.py                  # Gray-Scott / Wolpert + fitness sanity check
.venv\Scripts\python -u experiments\evolve.py --config configs\spots.yaml      # 5 seeds, ~5 min each on a GTX 1660 Ti
.venv\Scripts\python -u experiments\evolve.py --config configs\stripes.yaml
.venv\Scripts\python -u experiments\evolve.py --config configs\labyrinth.yaml
.venv\Scripts\python -u experiments\evolve.py --config configs\flag.yaml
.venv\Scripts\python experiments\m5_compare.py                    # comparison + robustness (~40 min)
.venv\Scripts\python experiments\m6_interpret.py                  # rule interpretation (~1 h)
.venv\Scripts\python -u experiments\m7_ablations.py               # 40 runs (~4 h)
.venv\Scripts\python experiments\m8_figures.py                    # README figures

# second round: fair baseline, pilot, larger budget, backprop, gated flag
.venv\Scripts\python experiments\m9_fair_baseline.py              # Gray-Scott smooth vs binarised, fitness v2 vs v3
foreach ($a in "cma_v2","cma_v3","oes_v3") { .venv\Scripts\python -u experiments\m9_budget.py run --arm $a --seeds 100 101 }   # pilot, ~1.5 h
.venv\Scripts\python experiments\m9_budget.py choose
.venv\Scripts\python -u experiments\m9_budget.py final              # 15 runs, ~4 h
.venv\Scripts\python experiments\m9_budget.py aggregate
.venv\Scripts\python -u experiments\m10_backprop.py --seeds 0 1 2 --lrs 4e-3   # gradient-trained baseline, ~1.5 h
.venv\Scripts\python -u experiments\m10_backprop.py --seeds 0 1 2 --lrs 4e-3 --recover --name backprop_spots_recover
.venv\Scripts\python -u experiments\evolve.py --config configs\flag_v3.yaml --seeds 0 1 2 3 4   # gated flag, starts from runs/flag
.venv\Scripts\python experiments\m5_compare.py --suffix _b600 --out m5_compare_b600 --targets spots stripes labyrinth
.venv\Scripts\python experiments\m6_interpret.py --suffix _b600 --out m6_interpret_b600 --skip-gs --targets spots stripes labyrinth
.venv\Scripts\python experiments\m5_compare.py --suffix _v3 --out m5_compare_flag_v3 --targets flag
.venv\Scripts\python experiments\m6_interpret.py --suffix _v3 --out m6_interpret_flag_v3 --skip-gs --targets flag
.venv\Scripts\python experiments\m9_flag_bands.py                  # how long the third band lasts
.venv\Scripts\python experiments\m10_long_run.py                  # how long the spot rules last
.venv\Scripts\python experiments\m9_before_after.py               # every rule under both fitness versions
.venv\Scripts\python experiments\m8_figures.py --suffix _b600
.venv\Scripts\python experiments\m8_export_web.py                 # demo/index.html
.venv\Scripts\python experiments\m8_demo_preview.py               # animated preview at the top of the README
```

### Persistence study (M11 to M15)

These stages take hours on a GPU except where noted. Each one skips finished work and continues from its last checkpoint.

```powershell
.venv\Scripts\python experiments\m11_static.py                    # static-image control
.venv\Scripts\python experiments\m11_dynamics.py                  # dynamic tests
.venv\Scripts\python experiments\m12_checks.py                    # checks on both
.venv\Scripts\python experiments\m13_run.py                       # trains every condition, then measures it
.venv\Scripts\python experiments\m13_analyse.py                   # tables, tests and the H1 verdict (seconds)
.venv\Scripts\python experiments\m14_baselines.py sh gs rules compare   # baselines on spots
.venv\Scripts\python experiments\m15_collapse.py                  # how a pattern collapses
.venv\Scripts\python experiments\m13_figure.py                    # main figure (about 1 min)
.venv\Scripts\python experiments\rebuild_figures.py               # figures, no training, into results/rebuilt/
```

`rebuild_figures.py` covers every figure in the README and in `docs/`, except three that are written during training or by
the regeneration test: `flag_v3/seeds.png`, `backprop_spots_recover/seed1/final.png` and `regeneration_flag.gif`. Curves and bars
match the saved ones. Pictures of patterns match only on the same kind of device, because the CPU and the GPU draw different random
numbers: the saved overview figures were drawn on the GPU, the main figure and the Gray-Scott gallery on the CPU. `before_after.png` shows
the median seed of each run; for backpropagation this was chosen among 3 seeds when the saved figure was made, and is now chosen among 10.

### Options

- **Single seed or overrides:**
  `--seeds 0 --set evo.generations=100 nca.channels=16 --name my_run`.
- **Larger budget:** `configs/<target>_large.yaml` (population 64 × 1000 generations,
  8 initial conditions per evaluation, ≈10× the small config).
- **Re-runs:** finished seeds are skipped, and an interrupted run continues from its last checkpoint
  (every 25 generations) with the same result as an uninterrupted one.
- **Determinism:** every run is seeded (`evo.seed`, initial conditions from fixed
  generators), so a rerun on the same machine reproduces the numbers
  (one small exception is described in the [limitations](results.md#5-limitations)).

**Interactive demo.** Live at [lawl1et-1.github.io/morphogen](https://lawl1et-1.github.io/morphogen/),
or download [demo/index.html](../demo/index.html) and open it locally in a browser (no server needed). GitHub shows
that file as source code and never runs its JavaScript; GitHub Pages serves it through
`.github/workflows/pages.yml`. It runs the evolved rules and Gray-Scott side by side in JavaScript. You can paint
damage with the mouse and change noise, fire rate and speed. Below the canvases the page gives a short method summary and the key
results table. EN | FR and Light | Dark toggles sit in the top-right corner (defaults: English,
light); a choice the visitor makes is remembered in the browser's localStorage.

## Repository layout

```
configs/        YAML configs (default + per target, *_large, baselines)
morphogen/      nca.py, evolution.py (CMA-ES / OpenAI-ES / GA), fitness.py, tasks.py,
                baselines.py (Gray-Scott, Wolpert), analysis.py (M5 tests),
                interpret.py (M6), softfit.py (differentiable fitness), runs.py, viz.py, utils.py
experiments/    m1_baselines, evolve, m5_compare, m6_interpret, m7_ablations, m8_*,
                m9_* (fair baseline, budget, before/after, flag bands), m10_* (backprop, long runs),
                m11_* to m15_* (persistence study), rebuild_figures
tests/          pytest: grid update & locality, fitness metrics, Gray-Scott sanity, ...
docs/           method.md, fitness.md, results.md, reproduce.md, related_work.md
results/        runs/<target>/seed<k>/ (rule best.npz, config, log, history, final.png;
                emergence.gif is regenerated by the scripts and not versioned),
                <target>_b600 = new rules, flag_v3, pilot_*, backprop_spots(_recover);
                m1_baselines, m5_compare, m6_interpret, m7_ablations, m9_*, figures
demo/           index.html (self-contained interactive demo)
PLAN.md, PROGRESS.md, DECISIONS.md, FINAL_SUMMARY.md
```
