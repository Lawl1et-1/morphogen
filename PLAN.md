# MORPHOGEN — plan

Question: can a population-based search *discover* local update rules that produce
biological-like patterns, when it is only told pattern **statistics** (never a target
image)? And do the discovered rules look like classical reaction–diffusion (Turing)
mechanisms?

## Milestones

| ID | Content | Done when |
|----|---------|-----------|
| M1 | Package skeleton, Gray-Scott (+ Wolpert gradient) baselines, parameter sets for spots / stripes / labyrinth, pattern metrics needed for the sanity test, pytest suite | `pytest` green, GS gallery + GIFs in `results/m1_baselines/` |
| M2 | NCA (perception filters + shared MLP + residual + stochastic mask, batched over individuals), full fitness per target, `docs/fitness.md` | unit tests for update + metrics; fitness separates GS patterns by class |
| M3 | Evolution engine (CMA-ES, OpenAI-ES, GA) + runner; evolve spots, 5 seeds | spots emerge from noise in >= 1 seed; all seeds logged incl. failures |
| M4 | All four targets (spots, stripes, labyrinth, French flag), 5 seeds each | GIFs + metrics json for each target and seed |
| M5 | Comparison vs baselines: statistics similarity, noise robustness, damage/regrowth, bigger grids, #params | `results/m5_compare/` table (md + png) and regeneration GIFs |
| M6 | Rule interpretation: sparse regression (STLSQ / Lasso) of the learned update onto a reaction + diffusion library, validated on Gray-Scott; linear stability (dispersion relation) of evolved rules; cross-seed mechanism comparison | `results/m6_interpret/` + honest write-up |
| M7 | Ablations on spots: channels, neighbourhood size, stochastic vs deterministic, CMA-ES / OpenAI-ES / GA, population size; 5 seeds each, mean ± std | `results/m7_ablations/` table + plot |
| M8 | README as a mini paper, figures, interactive HTML demo, FINAL_SUMMARY.md | everything reproducible from documented commands |

## Protocol
- After each milestone: `pytest`, commit, update PROGRESS.md (done / in progress / next step / bugs / resume commands).
- Every decision or failed attempt goes into DECISIONS.md.
- Every experiment is seeded, config-driven (configs/*.yaml) and resumable (skips finished runs).
- Small configs must run in < ~30 min on a laptop; `*_large.yaml` configs for longer runs.
