# FINAL SUMMARY: MORPHOGEN

## What was built

- **Model.** A batched neural cellular automaton in PyTorch: 8 channels per cell; fixed
  3 × 3 perception (identity, Sobel x/y, Laplacian); a 656-parameter MLP; residual
  update; stochastic fire mask. A whole population of rules runs as grouped
  convolutions, 0.7 s per generation for 32 rules on a GTX 1660 Ti; CPU also works.
- **Search.** Three gradient-free optimisers: CMA-ES (`cma`), OpenAI-ES (antithetic,
  rank-shaped, Adam) and a GA. Selection is on held-out initial conditions, and every
  number is reported on a separate test set.
- **Fitness.** Statistics only, never pixel-by-pixel:
  - patterns: radial-spectrum band, anisotropy, Euler-number density, fill, bimodality,
    stability (persistence) and alive (no blow-up) terms;
  - French flag: mutual information between cell class and position, plus a column
    band profile.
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
- **Engineering.** YAML configs with inheritance; seeded, resumable runs; 38 pytest tests;
  README figures, GIFs and a self-contained interactive HTML demo (`demo/index.html`).

## Key results (5 seeds each, mean ± std on 16 unseen initial conditions)

| | result |
|---|---|
| Spots | 5/5 seeds, fitness 0.40 ± 0.04 |
| Stripes (oriented) | 5/5 seeds, 0.40 ± 0.04 |
| Labyrinth | 5/5 seeds after fitness v2, 0.38 ± 0.03 (v1: 3/5 made stripes) |
| French flag | **not solved**: 4/5 one sharp boundary (two bands), 1/5 three ragged bands, 0.50 ± 0.08 |
| vs Gray-Scott | right wavelength (12.0 / 11.6 / 12.0 px vs 11.5), lower regularity (score 0.55–0.70 vs 0.81–0.90; spectrum similarity 0.42–0.54) |
| Robustness | erased windows regrow like GS (median t80 = 0.25 T); patterns survive σ = 1 noise and work on 256² grids never seen in training |
| Mechanism | Laplacian-driven but not linear RD (RD R² 0.41–0.70 vs 0.96+ for GS); not a Turing instability (uniform state unstable at all scales); stochastic updates alone break symmetry |
| Seeds | same family (Laplacian, unstable uniform state, 2–5 effective channels), different implementations (gradient use differs causally between seeds) |
| Ablations | synchronous updates: 0/5 spot seeds (stuck on stripes); 4 channels 3/5, 5×5 perception 2/5; pop 64×200 best and most stable (0.41 ± 0.02), pop 16×800 worst (0.29); OpenAI-ES 0.42 ± 0.09 ≈ CMA-ES 0.40 ± 0.04 > GA 0.34 ± 0.02; 16 channels = 8 |

## Honest limitations

- **The fitness functions were repaired after evolution exploited them:**
  - pattern v1: pixel noise;
  - labyrinth v1: stripes;
  - flag v1: salt-and-pepper noise;
  - flag v2a/b: uniform tissue.

  Each failure is kept and documented. But the final definitions were shaped by what
  evolution produced, and another target would need the same iteration.
- **The French flag failed.** The evolved boundary comes from two colliding fronts, not
  from a gradient read by thresholds, so after damage it re-forms in a different place.
- **Small budget:** 12,800 rule evaluations per run. The 10× configs exist but were not
  run.
- **Lower regularity:** evolved patterns are markedly less regular than Gray-Scott's.
  656 parameters do worse than 4 on every single target. The advantage is generality,
  not quality.
- **No compact equations:** sparse regression gives no compact closed form for the
  evolved rules. The interpretation is causal and by function class, not symbolic.
- **No backprop baseline:** the optional baseline was not built.

## What to show in a CV / interview

- **One line:** "Evolved (CMA-ES, no backprop) 3 × 3 neural cellular-automaton rules that
  grow spots, stripes and labyrinths from noise using only statistical targets. Compared
  them with Gray-Scott on regeneration, noise and scale, and showed causally that they
  are Laplacian-driven but not Turing reaction–diffusion."
- **Figures:**
  - `results/figures/hero.png`: classical vs evolved, one rule per seed;
  - `results/m5_compare/regeneration_spots.gif`: damage and regrowth;
  - `results/m6_interpret/function_classes.png`: the "how RD-like is it" plot;
  - `demo/index.html`: live demo with brush damage.
- **Talking points:**
  - *Fitness design is the hard part.* Four documented exploits, and the
    multiplicative-gate / mutual-information fixes.
  - *Landscape vs plateau.* Why a soft-label fix did not help the flag, and why scoring
    both trivial solutions at exactly 0 did.
  - *Testing "is it reaction–diffusion?"* With function classes and causal ablations,
    validated on Gray-Scott where the exact equations are recovered.
  - *An honest negative result.* The flag's history-dependent boundary as evidence
    about the mechanism.
- **Engineering:** batched population simulation as grouped convolutions,
  common-random-number evaluation, held-out selection, seeded and resumable runs, tests.
