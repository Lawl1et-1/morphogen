# FINAL SUMMARY: MORPHOGEN

> Written before the persistence study. For current claims, including those since removed, see [docs/final_report.md](docs/final_report.md).

## What was built

- **Model.** A batched neural cellular automaton in PyTorch: 8 channels per cell; fixed
  3 × 3 perception (identity, Sobel x/y, Laplacian); a 656-parameter MLP; residual
  update; stochastic fire mask. A whole population of rules runs as grouped
  convolutions, 0.7 s per generation for 32 rules on a GTX 1660 Ti; CPU also works.
- **Search.** Three gradient-free optimisers: CMA-ES (`cma`), OpenAI-ES (antithetic,
  rank-shaped, Adam) and a GA. Selection is on held-out initial conditions, and every
  number is reported on a separate test set.
- **Fitness.** Statistics only, never pixel-by-pixel:
  - patterns: radial-spectrum band, anisotropy, Euler-number density, fill, bimodality (v2 only),
    stability (persistence) and alive (no blow-up) terms;
  - French flag: mutual information between cell class and position, plus a column
    band profile; v3 adds a gate on the smallest colour fraction.
  - Fully specified in `docs/fitness.md`.
- **Baselines.** Gray-Scott reaction–diffusion (spots, labyrinth, and stripes oriented by
  anisotropic diffusion) and Wolpert's positional-information French flag.
- **Evaluation suite (M5).** Statistical similarity, spectrum similarity, persistence,
  damage regrowth (erase or re-seed a window, measure recovery and t80), one-shot noise
  recovery, bigger grids, parameter counts.
- **Interpretation suite (M6).** Function-class regression (R / RD / RDnl / ISO / FULL),
  sparse polynomial equations by backward elimination, causal filter ablation,
  homogeneous fixed points with lattice dispersion relations, mean-field dynamics,
  initial-noise sweep, participation ratio. All validated on Gray-Scott first.
- **Ablations (M7).** Channels, neighbourhood, stochastic vs synchronous updates,
  optimiser, and population size at a fixed budget: 8 × 5 seeds.
- **Second round (M9, M10).** Binarised Gray-Scott baseline, fitness v3, a pilot of three search setups, 3× the budget
  on three targets, a gated flag, and the same network trained by backprop.
- **Engineering.** YAML configs with inheritance; seeded, resumable runs; 64 pytest tests;
  README figures, GIFs and a self-contained interactive HTML demo (`demo/index.html`).

## Before and after (5 seeds each, mean ± std on 16 unseen initial conditions)

First rules: CMA-ES, 12,800 evaluations, fitness v2. New rules: OpenAI-ES, 38,400 evaluations, fitness v3.

| | first rules | new rules | Gray-Scott smooth / binarised |
|---|---|---|---|
| Spots: fitness v2 (v3) | 0.40 ± 0.04 (0.39) | **0.53 ± 0.07** (0.53), p = 0.04 | |
| Spots: pattern score v2 | 0.55 ± 0.03 | 0.63 ± 0.05 | 0.90 / 0.75 |
| Stripes: fitness v2 (v3) | 0.40 ± 0.04 (0.40) | **0.50 ± 0.02** (0.50), p = 0.008 | |
| Stripes: pattern score v2 | 0.70 ± 0.01 | 0.74 ± 0.01 | 0.89 / 0.78 |
| Labyrinth: fitness v2 (v3) | 0.38 ± 0.03 (0.37) | **0.51 ± 0.05** (0.50), p = 0.02 | |
| Labyrinth: pattern score v2 | 0.59 ± 0.03 | 0.65 ± 0.02 | 0.81 / 0.72 |
| Flag: seeds with three clean bands | 0/5 | **3/5** (1/5 still has them after 8 T) | |
| Flag: gated fitness v3 | 0.04 ± 0.04 | 0.50 ± 0.15, p = 0.008 | |
| Spots by backprop, fitness v3 | | 0.37 ± 0.16; with collapse recovery 0.39 ± 0.19 (best seed 0.64) | |

**What did not improve:**

- One of five seeds stayed near the first-round level for spots (0.38) and for labyrinths (0.40).
- Every target is still below binarised Gray-Scott (by 0.12, 0.04 and 0.07).
- Fitness v3 alone did not help: in the pilot CMA-ES scored 0.447 with v3 and 0.460 with v2.
- The flag's v2 fitness did not change (0.50 → 0.52, p = 0.83), because four of five new flags do not last.
- Spot persistence is unchanged within the spread (0.60 ± 0.03 → 0.63 ± 0.08).
- Backprop failed in two of three seeds, even with recovery, and its best rule (0.64) destroys its pattern when left
  running: score 0.77 at 1 T, 0.01 at 8 T. Four of five new evolved rules keep their score for 16 T.

## Other key results

| | result |
|---|---|
| Patterns | the right pattern in 5/5 seeds for each target, in both rounds (labyrinth only after fitness v2) |
| French flag | **partly solved**: one rule of five makes a flag that lasts and regrows after damage |
| vs Gray-Scott | right wavelength (new rules 11.1 / 11.5 / 11.6 px vs 11.5), lower regularity (spectrum similarity 0.51–0.63, binarised Gray-Scott 0.70–0.71) |
| Robustness | erased windows regrow like GS (median t80 = 0.25 T); patterns survive σ = 1 noise and work on 256² grids never seen in training |
| Mechanism | Laplacian-driven but not linear RD (RD R² 0.41–0.80 vs 0.96+ for GS); linear theory never predicts the wavelength (1.4–2.6 px vs 10.6–13.5 px), and only 2 of the 15 new rules meet Turing's formal criterion; stochastic updates alone break symmetry |
| Seeds | same family (Laplacian-driven, 2–5 effective channels, no uniform start needed), different implementations (gradient use differs causally between seeds) |
| Ablations (first round) | synchronous updates: 0/5 spot seeds (stuck on stripes); 4 channels 3/5, 5×5 perception 2/5; pop 64×200 best and most stable (0.41 ± 0.02), pop 16×800 worst (0.29); OpenAI-ES 0.42 ± 0.09 ≈ CMA-ES 0.40 ± 0.04 > GA 0.34 ± 0.02; 16 channels = 8 |

## Honest limitations

- **The fitness functions were repaired after evolution exploited them:**
  - pattern v1: pixel noise;
  - labyrinth v1: stripes;
  - flag v1: salt-and-pepper noise;
  - flag v2a/b: uniform tissue.

  Each failure is kept and documented. But the final definitions were shaped by what
  evolution produced, and another target would need the same iteration.
- **The French flag is only partly solved.** In most rules the boundary comes from colliding fronts, not from a
  gradient read by thresholds, so after damage it re-forms in a different place. Why one rule heals is unknown.
- **The second round changed optimiser, population, budget and fitness together.** The budget explains most of the gain
  for spots and the setup most of it for stripes and labyrinths; the parts of the setup are not separated.
- **Lower regularity:** evolved patterns are markedly less regular than Gray-Scott's.
  656 parameters do worse than 4 on every single target. The advantage is generality,
  not quality.
- **No compact equations:** sparse regression gives no compact closed form for the
  evolved rules. The interpretation is causal and by function class, not symbolic.
- **Small backprop baseline:** three seeds, one target, one learning rate.

## What to show in a CV / interview

- **One line:** "Evolved (evolution strategies, no backprop) 3 × 3 neural cellular-automaton rules that
  grow spots, stripes and labyrinths from noise using only statistical targets. Compared
  them with Gray-Scott on regeneration, noise and scale, and showed causally that they
  are Laplacian-driven but not classical reaction–diffusion."
- **Figures:**
  - `results/figures/hero_b600.png`: classical vs evolved, one rule per seed;
  - `results/figures/before_after.png`: Gray-Scott smooth and binarised, first and new rules;
  - `results/m5_compare_b600/regeneration_spots.gif`: damage and regrowth;
  - `results/m6_interpret_b600/function_classes.png`: the "how RD-like is it" plot;
  - `demo/index.html`: live demo with brush damage.
- **Talking points:**
  - *Fitness design is the hard part.* Four documented exploits, and the
    multiplicative-gate / mutual-information fixes.
  - *Landscape vs plateau.* Why a soft-label fix did not help the flag, and why scoring
    both trivial solutions at exactly 0 did.
  - *Testing "is it reaction–diffusion?"* With function classes and causal ablations,
    validated on Gray-Scott where the exact equations are recovered.
  - *Fair comparison.* Part of the gap to Gray-Scott was the metric punishing sharp edges.
  - *An honest partial result.* 3/5 flags look right, but only one lasts.
- **Engineering:** batched population simulation as grouped convolutions,
  common-random-number evaluation, held-out selection, seeded and resumable runs, tests.
