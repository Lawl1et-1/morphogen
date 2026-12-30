# Decisions log

Newest entries at the bottom of each milestone section. Each entry: what, why, alternatives.

## Setup
- **Environment**: Python 3.12 venv in `.venv`, torch 2.6.0+cu124 (GTX 1660 Ti, 6 GB). Everything
  also runs on CPU (`MORPHOGEN_DEVICE=cpu`). Package installed editable (`pip install -e .`).
- **No pysindy dependency**: sparse regression is done with our own STLSQ (the SINDy
  algorithm) + scikit-learn Lasso on a custom library. pysindy's API is built around time
  series; our data are (local features -> update) pairs, so a 30-line STLSQ is simpler and
  keeps dependencies small.

## M1 — baselines and metrics
- **Gray-Scott units**: Du=0.16, Dv=0.08, dt=1, 5-point periodic Laplacian (stable: dt*4*Du < 1).
  Initial condition: u=1, v=0 + 2% noise, with random 3x3 boxes (u=0.5, v=0.25) covering ~8%
  of the area, so the pattern fills a 64x64 grid in a few thousand steps instead of
  spreading from one seed.
- **Presets** chosen from a 10x9 (F, k) scan (`experiments/m1_gs_scan.py` -> `results/m1_baselines/gs_scan.png`)
  and verified with our own metrics (tests/test_baselines.py):
  spots F=0.030 k=0.062; labyrinth F=0.037 k=0.060.
- **Stripes baseline uses anisotropic diffusion.** Isotropic Gray-Scott never gives parallel
  (zebra-like) stripes, only labyrinths or mixed spot/stripe states. Anisotropic diffusion is
  a known mechanism for oriented Turing stripes (Shoji, Iwasa et al., J. Theor. Biol. 2002).
  We use the labyrinth reaction (F=0.037, k=0.060) with u-diffusion along x multiplied by 1.5.
  So the classical stripes and labyrinth differ only by the anisotropy.
- **Definition of the targets** (affects fitness): stripes = *oriented* (globally parallel)
  stripes; labyrinth = isotropic, connected, worm-like. Spots = isolated round blobs of
  pigment on a background (inverted spots = holes do NOT count).
- **Target wavelength 11.5 px** for all three NCA pattern targets = measured dominant
  wavelength of the three Gray-Scott presets (11.5 / 11.5 / 11.7-12.1 px). This makes
  NCA-vs-GS comparisons like-for-like.
- **Visible channel for GS**: v / 0.35 clipped to [0, 1] (fixed constant, not per-image
  normalisation, so contrast is meaningful).
- **Topology via Euler characteristic** (2x2 quad counting, 8-connectivity, periodic) rather
  than connected-component labelling inside the fitness: fully vectorised on GPU, and it
  separates spots (chi ~ +N), holes (chi ~ -N) and stripes/labyrinths (chi ~ 0). Periodic
  connected components (scipy + union-find across edges) are still computed for reporting.
- **French flag baseline** = Wolpert positional information: a morphogen clamped to 1 at the
  left column, D=0.2, decay=0.0008 (decay length ~16 px), no-flux boundaries, two thresholds
  placed at x=W/3 and x=2W/3 of the steady profile of the training width. (Decay first set to
  0.004 -> decay length 7 px and thresholds 0.05/0.003, which made the baseline trivially fragile
  to noise; 0.0008 is a fairer comparison.)
- Per-class scores of GS presets (L=64, mean of 8 runs): every preset scores highest on its own
  target (spots 0.92, stripes 0.90, labyrinth 0.83; best off-diagonal 0.73). The labyrinth vs
  stripes margin is the smallest, so the anisotropy term matters.

## M2 — NCA and fitness
- **NCA architecture**: C=8 channels, perception = [identity, Sobel-x/8, Sobel-y/8, 9-point
  Laplacian] per channel (32 features), MLP 32 -> 16 (tanh) -> 8, no output bias, residual
  update, fire rate 0.5, state clamp ±5. 656 parameters. Sobel filters are kept (standard NCA
  perception, Mordvintsev et al. 2020) although they break rotation invariance: oriented
  stripes need some notion of direction, and the Laplacian channel lets the rule be
  reaction-diffusion-like if that is what evolution finds. Isotropic-only perception is not
  part of the requested ablations (left to future work).
- **Speed**: perception is linear, so W1ᵀ·[filters * s] is folded into one k×k kernel per
  individual, and the whole population runs as grouped convolutions (cudnn.benchmark with
  deterministic algorithms). 0.69 s per generation (32 individuals × 4 inits × 256 steps on 64²)
  vs 1.3 s for the first einsum version; results are bit-identical across repeated runs.
  An explicit perceive()+mlp() path is kept and unit-tested against the fast path.
- **Boundaries**: torus for pattern targets (like the GS baseline); cylinder (periodic in y,
  zero padding in x) for the French flag, with a fixed source channel on the left column.
- **Fitness v1 failed**: spectrum was one additive term among five. A 100-generation CMA-ES
  trial converged to flickering high-contrast pixel noise (spectral score 0.05,
  stability 0, fitness 0.30): isotropy + fill + bimodality alone paid enough.
  **Fix (v2)**: spectral score multiplies the shape terms
  (`score = gate·spec·(0.3 + 0.7·shape)`), a wide (σ=0.6 in log k) band is averaged with the
  narrow (σ=0.25) one so coarse structure still gets partial credit, and the stability factor
  range was widened from 0.6–1 to 0.4–1. With v2 the same trial (150 generations) produced
  isolated blobs at roughly the right spacing (spectral 0.54, topology 0.92). GS presets still
  score highest on their own class (docs/fitness.md).
- **Selection of the reported rule**: the generation-best individual is noisy (fresh inits
  each generation). Every 10 generations the generation's best and the optimiser mean are
  re-scored on 8 fixed held-out initial conditions; the returned rule is the best of these.
  Final numbers are on a *different* set of 16 test initial conditions (seed 2,000,000).
- **Budget per run** (small config): popsize 32, 400 generations = 12,800 rule evaluations,
  ~5 min on the GTX 1660 Ti. Large configs: popsize 64, 1000 generations, 8 inits.

## M6 tooling (written while M3 ran)
- **Sparse regression method**: plain STLSQ kept large, mutually cancelling terms on the
  collinear cubic library even on exact Gray-Scott data; forward stepwise selection failed
  because near steady state reaction and diffusion terms only explain the update together.
  **Backward elimination** from the full library (closed-form ΔRSS_j = x_j²/(G⁻¹)_jj) recovers
  the exact Gray-Scott equations (unit test). Used for all sparse equations.
- **Polynomial libraries under-fit the NCA** (cubic reaction + diffusion reaches R² ≈ 0.6–0.7 on
  spots rules even with the full library), so "RD-likeness" is tested with a
  **function-class test** instead: capacity-matched MLPs restricted to g(s), g(s)+D∇²s,
  g(s,∇²s), rotation-invariant g, and the full input set. Calibrated on Gray-Scott sampled
  along its transient: RD ≈ 0.97, richer classes ≈ 1.0. (A first GS calibration sampled only the
  quasi-steady state, where the update is a 1 % residual of cancelling terms; all MLP fits
  failed there. Sampling transients, as for the NCA, fixed it.)
- **Causal filter ablations** complement the attribution: zero the W1 rows reading the
  Sobel (or Laplacian) inputs and re-measure fitness.
- **Gray-Scott in our regime is not a Turing instability**: for both presets
  F < 4(F+k)², so (u, v) = (1, 0) is the only homogeneous state and it is linearly stable;
  patterns need finite-amplitude seeds (self-replication / nucleation). So "Turing" vs
  "non-Turing" cannot be the yardstick for "is it like the classical model".

## M5 — comparison protocol
- **Damage metric v1 was misleading**: "global score after / before" gave 1.03 for the NCA
  although the regeneration GIF showed the erased hole still partly empty: the global
  statistics barely change when a quarter of the grid is blank. Replaced by a **window
  activity** = min(fill_in/fill_out, std_in/std_out) of the damaged square relative to the
  undamaged tissue, sampled at 0.25, 0.5, 1, 2, 4 × T_form, plus the first sampled time
  reaching 80 % of the pre-damage activity (t80).
- **Two damage modes**: 'rest' (cells set to the model's rest state: NCA zeros, GS u=1 v=0)
  = regrowth must invade from the surrounding tissue; 'reseed' (cells replaced by a fresh
  draw of the model's own initial condition) = naive cells re-pattern in place. Both reported.
- Time is measured in units of each model's formation time (NCA 256 updates, GS 6000 Euler
  steps), because the models have unrelated time scales.
- **Per-step noise is not compared** across models (time scales differ by ~25×, so any
  per-step amplitude is arbitrary); instead a one-shot perturbation (Gaussian noise of
  σ × per-channel std of the formed state) followed by relaxation for T_form.

## M3/M4 — optimizer settings
- **Step sizes from a short sweep** (100 generations, seed 100, spots, best test fitness):
  OpenAI-ES σ=0.05 → 0.349, σ=0.1 → 0.163, σ=0.2 → 0.165; GA mutation 0.05 → 0.23,
  0.1 → 0.21; CMA-ES σ0=0.2 → 0.271. Each algorithm is then used with its best setting
  (OES σ=0.05, lr 0.03; GA mutation 0.05; CMA σ0=0.2) so the ablation compares tuned
  algorithms, not one tuned algorithm against two untuned ones. One seed, 100 generations:
  this sweep is coarse and is itself a source of uncertainty in the algorithm ablation.

## M4 — failures and fixes (flag, labyrinth)
- **French flag v1 failed (2/2 finished seeds, a third was stopped).** The evolved rules
  produce static red/blue salt-and-pepper noise with no bands. They score 0.47 ± 0.01
  because v1 was a *sum*: 0.3·purity + 0.3·coverage + 0.4·band. Noise is maximally
  "covering", has ~0.6 column purity and is perfectly persistent, so it earns about half
  the maximum without any positional information. Kept under `results/runs/flag_v1/` as a
  documented failure.
- **Flag v2, attempt a**: score = gate · profile, gate = ((purity − 1/3)/(2/3))², profile
  = 1 − mean column total-variation distance to an ideal 3-band profile, maximised over the
  6 orderings of the classes (noise 0.04, uniform 0.34, two bands 0.67, flag 1.0). Horizon
  raised from 160 + 96 to 256 + 128 updates: at fire rate 0.5 a signal travels ≈0.5 cells
  per update, so 160 updates barely spans the 64-cell width. A 150-generation trial
  (seed 100) converged to **one class everywhere** (0.34 × alive 0.63 = 0.215), with the
  channels pinned at the clamp; mean = best for 80 generations.
- **Attempt b**: same, but on soft class fractions (softmax of channels 0..2, temperature
  0.5) instead of argmax labels, because with argmax the score is piecewise constant and
  no small rule change alters a label of a uniform tissue. Trial: again a uniform tissue
  (0.34). Diagnosis: the uniform state is easy to reach and outscores every half-formed
  gradient, which necessarily mixes classes within columns and is punished by the
  squared purity gate. The landscape, not the plateau, was the problem.
- **Attempt c (kept)**: score = √(posinfo · profile), with posinfo = I(class; column) / ln 3,
  the mutual information between a cell's (soft) class and its x position. Uniform tissue
  and x-independent noise both score 0, two bands 0.65, many thin bands 0.61, a flag 1.0;
  any x-dependent structure scores above both trivial solutions. Trial (seed 100, 200
  generations): a clean two-band tissue (red | white, boundary at ≈0.4 W, the same for all
  8 test initial conditions), test 0.486. The persistence term and every reported image
  use hard argmax labels; the soft fractions are only used inside the fitness. Trial runs
  (seed 100) are development runs and are not part of the reported results.
- **Labyrinth v1 partly failed**: 2/5 seeds (2, 4) are isotropic labyrinths (anisotropy
  0.04–0.30, GS labyrinth 0.17–0.31), but 3/5 (0, 1, 3) converged to oriented stripes
  (anisotropy 0.80–0.94, the same as the stripes runs). Isotropy was only a 0.30-weight
  additive shape term, so oriented stripes lost little. Kept under
  `results/runs/labyrinth_v1/`.
- **Labyrinth v2**: isotropy becomes a multiplicative gate, 1 for anisotropy ≤ 0.4 with a
  Gaussian fall-off of width 0.25 above (stripes at 0.85 keep ≈4 % of their score). GS
  labyrinths are inside the window, so the baseline scores are unchanged.

## M5/M7 — running
- The flag NCA's boundary is **not** read from a gradient: after the middle third is
  erased, the boundary re-forms ≈20 % of the width further left and stays there (M5
  regeneration GIF). The evolved mechanism is two fronts (one from the source edge, one from
  the zero-padded far edge) that stop where they meet, so the boundary position depends on
  history. Reported as a finding, not fixed.
- M7 runs were split over two processes (`--only pop_64 pop_16 algo_ga` in the second) to
  use idle GPU capacity: the jobs were CPU-bound (GPU ≈ 12 % busy). Each run is seeded, so
  this changes wall time only. Wall times in the ablation table are therefore not
  comparable across rows; the evaluation budget (12,800 rule evaluations) is.
- M7 morphology is classified automatically (anisotropy > 0.5 → stripes, Euler density > 0.5
  → spots) on 8 test initial conditions, `results/m7_ablations/morphology.json`, so "seeds
  that make spots" in the README is a measurement, not a visual judgement.
- OpenAI-ES seeds 3 and 4 were run by a third helper process (same `cfg_for` config and
  `run_one` call as the main script) to finish sooner; identical results to a serial run.

## Pre-publication: Gray-Scott preset test made device-independent

A clean CPU-only install (fresh venv from requirements.txt, torch 2.16 CPU) failed
`test_gray_scott_presets_give_their_pattern[labyrinth]`: the stripes statistic (0.69) beat the
labyrinth statistic (0.64). The test had always run on the GPU here, whose random stream gives
different initial conditions. On CPU, seed 0 gives one of three labyrinth samples that aligns into a
stripe-like domain (anisotropy 0.64), and with only 3 samples that flips the mean; seeds 1-3 give the
expected ranking (labyrinth ≈ 0.80 vs stripes ≈ 0.62-0.66), identically on torch 2.6 and 2.16. The
fixture now always runs on CPU (same samples on every machine) with 8 samples instead of 3. No
reported result depends on this test; M1/M5 numbers were computed separately on more samples.

## M9 — improvement pass (2026-12-21)
- **All v1 results stay where they are.** New runs: `pilot_*`, `<target>_b600`, `flag_v3*`,
  `backprop_spots`; new analyses go to `results/m9_*`.
- **Fair baseline** (`experiments/m9_fair_baseline.py`, same 16 samples as M5). Binarising the
  Gray-Scott patterns at 0.5 lowers their v2 score: spots 0.90 → 0.75, stripes 0.89 → 0.78,
  labyrinth 0.81 → 0.72. The arrangement is unchanged; the loss is the spectral term (spots
  0.95 → 0.75), because sharp edges put power in the harmonics. Both numbers are reported.
- **Fitness v3 (patterns)** = v2 without bimodality, other shape weights divided by 0.8. Checks:
  every preset ranks first on its own target, smooth and binarised; pixel noise scores
  0.03–0.06 (v2: 0.04–0.07). v3 raises smooth GS (0.94 / 0.94 / 0.86) and leaves binarised GS
  where it was (0.75 / 0.78 / 0.71), so it can reward smooth pigment but does not require it.
- **Pilot rule, fixed before any pilot run**: arms CMA-ES v2, CMA-ES v3, OpenAI-ES v3 (σ=0.05,
  lr 0.03 as in M7), spots, pop 64 × 600 generations. Each arm's rules are scored under v2 and
  v3 on 32 initial conditions (seed 3,000,000) used neither in training, checkpoint selection
  nor testing. The arm with the highest mean of (v2 + v3)/2 wins; averaging both metrics avoids
  favouring the arms trained on v3. Two seeds per arm is a small sample: the pilot picks a
  setup, it does not prove one is better.
- **Pilot seeds are 100 and 101**, not 0 and 1: reusing pilot seeds in the final 5 would bias
  the final mean upward, since the arm is chosen because those seeds did well.
- **Flag v3** = v2 × min(1, smallest class fraction / 0.25). The gate fades in linearly over
  the first half of a run warm-started from the same seed's two-band v2 rule. Checkpoint
  selection and testing always use the full gate.
- **Flag v3 pilot, fixed before running** (`configs/flag_v3.yaml`): seeds 1 and 2, the first two
  seeds with a two-band v2 rule (seed 0 makes three ragged bands). σ₀ = 0.05: with random steps
  of that size the population keeps about half of the rule's v2 score (0.52 → 0.29, 0.51 → 0.26),
  while σ = 0.2 destroys it (0.12, 0.09). Under the full gate the v2 rules score 0.01–0.12, so
  two bands stop being a good solution. **A third band counts as appeared** if at least half of
  the 16 test inits show exactly three column-majority bands of three different classes, each at
  least 10 % of the width (`analysis.has_three_bands`), in at least one of the two seeds. Only then are the other seeds run.
- **BLAS threads limited to 2 per process** for the new runs: with 8 threads and several
  processes the CMA-ES eigendecomposition took 0.6 s per generation instead of 0.05 s. Speed
  only; pilots started before this were stopped after 2 minutes and restarted from scratch.
- **Rejected speed-up**: folding the NCA step into batched matrix products instead of grouped
  convolutions gives the same numbers (max difference 3e-6) but is slower on this GPU
  (23–31 ms against 16–18 ms per step under the same load). The engine is unchanged.
- **M5 also evaluates Gray-Scott binarised at 0.5** as a full extra row (persistence, regrowth,
  noise, bigger grids), not only its score.
- **Backprop loss, first version was incomplete**: a 100-step check on development seed 100 gave
  a training loss of 0.14 but a true fitness of 0.04. On the evolved spot rules the soft and the
  true snapshot scores agree (0.54 / 0.58, 0.46 / 0.53, 0.60 / 0.62, same order), so the gap was the
  `alive` term, which the loss ignored. Added as a ramp on the state before the clamp. The state
  clamp now also passes 10 % of the gradient for pinned entries: at learning rate 1e-2 a rule had
  reached a state with exactly zero gradient. The forward dynamics are unchanged (unit-tested).
- **Backprop learning rate**, chosen on development seed 100 (400 steps, 2 initial conditions, v3
  loss, same starting rule): best true fitness on the selection inits 0.13 at 1e-3, 0.38 at 2e-3,
  **0.52 at 4e-3**, 0.44 at 8e-3. The three reported seeds use 4e-3.
- **Interruption (23:27–23:45)**: the laptop ran on battery and cut the GPU to under half its clock
  (about 6× slower), so the pilots were paused in memory for about two minutes and resumed when it
  was plugged in again. Results are unaffected; the wall times of those runs are not
  representative.
- **Checkpoints added**: `evolve` saves its complete state every 25 generations and an interrupted
  run continues with the same result as an uninterrupted one (unit-tested for all three
  optimisers). `cma` needed a fix: a restored optimiser keeps a private copy of numpy's global
  random generator, so its samples differed from the second generation on.
- **Pilot result** (fitness on the 32 validation inits, seeds 100 / 101; mean of v2 and v3):
  OpenAI-ES v3 **0.469** (0.37 / 0.56), CMA-ES v2 0.460 (0.43 / 0.49), CMA-ES v3 0.447 (0.43 / 0.46).
  The fixed rule selects OpenAI-ES v3. The margin (0.009) is far smaller than the spread between
  its two seeds, so this is a choice, not evidence that it is better. Two things did not help:
  v3 alone did not improve CMA-ES, and CMA-ES v3 had stopped moving by generation 400 (step size
  0.007), so its result is not limited by the number of generations.
- **New spot rules (OpenAI-ES, 64 × 600, v3)**: test fitness 0.57, 0.38, 0.57, 0.56, 0.56. Against the
  first rules: 0.40 → 0.53 under v2 and 0.39 → 0.53 under v3 (permutation p = 0.04), pattern score
  0.55 → 0.63. Seed 1 did not improve and scores lower on the 256² grid (0.43) than at 64² (0.53).
- **"Not Turing" needs a qualification for the new spot rules.** Three of five have no uniform steady
  state inside the state range (0 found from 48 starts, confirmed with 1,000), so linear stability
  theory does not apply to them. Seed 1 is unstable without coupling, like the first rules. Seed 2 meets
  the formal Turing criterion (growth 0.88 per step without coupling, up to 4.6 with it), but its
  fastest-growing wavelength is 2.1 px, the grid scale, against 10.8 px observed, and the uniform
  dynamics end far from that state (distance 7.6). Reported as such, not as a Turing pattern.
- **Gradient inputs matter less**: 1/5 new spot rules loses its pattern without them (first rules: 3/5).
- **New stripe and labyrinth rules** (test fitness on v3): stripes 0.51, 0.50, 0.49, 0.46, 0.53; labyrinth
  0.54, 0.51, 0.53, 0.54, 0.40. Before/after under v2: 0.40 → 0.50 (p = 0.008) and 0.38 → 0.51
  (p = 0.024); the same under v3. One of five seeds stays weak for spots and for labyrinths.
- **Budget or setup?** Selection fitness at the old budget (12,800 evaluations = generation 200) and at
  the end: spots 0.40 (first rules) → 0.45 → 0.53, stripes 0.42 → 0.49 → 0.52, labyrinth 0.39 → 0.47 → 0.52.
  So the larger budget explains most of the gain for spots only. "Setup" is optimiser, population and
  fitness version together; this experiment does not separate them. The curves are nearly flat after
  about 25,000 evaluations, so a still larger budget is unlikely to help much.
- **Backprop trainer fixed after 400 of 3,000 steps, all three seeds restarted.** Seed 1 reached a perfectly
  uniform tissue, where the anisotropy term is sqrt(0) and has no gradient. One such sample out of four
  made the whole gradient of that seed undefined, so its steps were skipped and it could not recover.
  The training version now adds 1e-12 under the root (the reported metric is unchanged), with a test.
  Same seeds, learning rate and length as planned; no seed was replaced.
- **Turing criterion over all 15 new rules**: 9 are unstable without coupling (all first rules were), 4 have
  no uniform steady state (spots 0, 3, 4; labyrinth 1), 2 meet the formal criterion (spots 2, and
  labyrinth 3 at the very state its uniform dynamics settle into, growth 0.99 without coupling and 4.96
  with it). In all 11 rules with a steady state linear theory predicts 1.4–2.6 px; the patterns have
  10.6–12.8 px. The README therefore says "linear theory does not set the wavelength" and no longer
  "never a Turing instability" for the new rules.
- **Other mechanism numbers, first → new rules**: reaction + linear diffusion explains 0.41–0.70 → 0.49–0.80
  of the update. Without gradient inputs every stripe rule still fails (5/5); spots 3/5 → 1/5;
  labyrinth 1/5 → 1/5 (partial). Without the Laplacian all 15 fail, as before.
- **A second backprop run with collapse recovery** (`backprop_spots_recover`), added after seeing the plain
  run at step 1,000: seeds 0 and 2 had reached 0.31 and 0.17 and then fallen into a blank tissue, where the
  gradient is exactly zero, so they could not return. A baseline weakened by a known, standard training
  problem would make evolution look better than it is. The recovery rule was fixed before the run and is the
  same for all seeds: if the selection fitness drops below half of the best so far (and the best is above
  0.05), go back to the best rule and halve that seed's learning rate. Seeds and all other settings are
  unchanged. The plain run is kept and both are reported.
- **Flag pilot: the third band appeared.** Gated fitness, warm start from the two-band rules, 64 × 600.
  Seed 2: 0.64, three clean bands on 16/16 test inits. Seed 1: 0.51, 15/16, with a ragged white-red
  boundary; on 16 other inits (the CPU random stream) it passes on 11, so it is close to the limit of the
  check. The first rules score 0.04 ± 0.04 on the same gated metric and pass on none. The criterion fixed
  before the pilot (at least half of the inits in at least one seed) is met, so seeds 0, 3 and 4 are run
  with the same settings and all five are reported.
- **Backprop with recovery** (same seeds): test fitness v3 0.35, 0.64, 0.18; makes spots 1/3. Seed 1 is the highest
  spot fitness of the project, again with smooth pigment (bimodality 0.74): thresholded, its score falls from 0.77 to
  0.62, against 0.66 for the best evolved rule. Conclusion for the README: 0.57 is not a hard limit of the network,
  but most of the extra comes from smooth pigment, and gradient training was less reliable here than evolution.
- **Plain backprop run** (spots, seeds 0–2): test fitness v3 0.31, 0.60, 0.21. Seed 1 has the highest spot
  fitness of the project, but not the best spots: it draws a mix of spots and long smooth stripes (it passes
  the morphology test only because isolated pieces are counted). Its pigment is smooth (bimodality 0.70, evolved
  rules 0.98–1.00). Thresholded at 0.5 its score falls from 0.71 to 0.56, below the evolved rules (0.65). So the
  binarised score is reported next to every backprop number. Seed 2 makes stripes. In seed 0 the gradient was
  infinite at every check from step 1,600 to 3,000, so its steps were skipped and the rule stopped changing.
- **Flag v3, all five seeds**: test fitness 0.30, 0.51, 0.64, 0.34, 0.70. Three clean bands on 6, 69, 100, 0
  and 100 % of the 16 inits, so 3/5 seeds pass (first rules 0/5). Seed 0 makes a ragged third band with red
  leaking into the blue; seed 3 makes diagonal red-white stripes next to blue. The gated fitness rises from
  0.04 to 0.50 (p = 0.008) and the v2 snapshot score from 0.64 to 0.81 (p = 0.04), but the v2 fitness does not
  (0.50 to 0.52, p = 0.83): it includes persistence, and the new bands keep moving. These rules had a warm
  start, so in total 12,800 + 38,400 evaluations. For seed 1 the pass rate depends on the inits (69 % here,
  94 % on the inits of the pilot check); the lower number is reported.
- **How long the third band lasts** (`experiments/m9_flag_bands.py`). The v2 score cannot tell, because two bands already
  score about 0.65, so the strict three-band test was applied after 1, 2, 4 and 8 T and after damage. Only seed 4 keeps
  its bands (16/16 at 8 T, 16/16 after erasing the middle third). Seed 2 goes 100, 88, 75, 0 %, seed 1 69, 44, 0, 0 %.
  "3/5 solved" would overstate this, so the README says "partly solved, one lasting flag".
- **New flags, M5 and M6**: score 0.80 ± 0.12 (first 0.64), persistence 0.55 ± 0.23 (first 0.66), damage recovery 1/5.
  Gradients and Laplacian are needed by all five (≤ 0.19 without). Nothing measured explains why only seed 4 heals.
- **Reproducibility check**: all 40 main rules were measured again. 39 give the stored test fitness to five decimals.
  `flag_v3/seed0` gives 0.307 instead of 0.303 (and 0 instead of 1 of 16 inits with three bands). cuDNN's algorithm
  choice and GPU sharing were tested and are not the cause; it was not found. The stored value is kept in the tables.
- **Long runs of the spot rules** (`experiments/m10_long_run.py`). Found while checking the demo: the best backprop rule
  grew checkerboard patches after a few formation times. It is the rule, not the JavaScript: in PyTorch its score goes
  0.77, 0.65, 0.07, 0.01, 0.01 at 1, 2, 4, 8, 16 T. The best rule of the plain run becomes stripes (0.71 to 0.46). New
  evolved seeds 0, 2, 3, 4 stay at 0.64–0.68; seed 1 moves between 0.38 and 0.53. The conclusion on backprop was
  changed accordingly, and the demo says that this rule breaks down.

## M11 — fixing the evaluation (pre-registered 2026-12-29, before any M11 measurement)
Numbers marked PILOT come from an independent numpy reimplementation and are to be reproduced here, not trusted.
No rule is trained in M11. Rules: first rules (`<target>`), new rules (`<target>_b600`), both backprop runs; every seed is reported.
- **M11.1 Static null.** Hypothesis: a static image that never went through any dynamics scores as high as the evolved rules on
  the snapshot score. Null = white noise x Gaussian in log-wavenumber (applied to the amplitude, centre 11.5 px, sd 0.05, 0.1,
  0.2, 0.3), thresholded at a quantile (fill 0.2, 0.25, 0.3, 0.35, 0.4 for spots; 0.4, 0.45, 0.5 otherwise). Stripes: also a
  Gaussian on the angle, sd 0.25 rad, around one random direction per image. Metric: v2 and v3 snapshot score. The best setting
  is chosen by mean v2 on 64 images (seed 1) and reported on 64 other images (seed 2). Grid 96 x 96 (as the pilot) and 64 x 64.
  Reproduction rule: best null v2 at 96 x 96 within 0.03 of the pilot (0.63 / 0.78 / 0.71). If the null is below every evolved
  rule on all targets, the pilot does not hold: stop.
- **M11.2 Regularity, never used for training.** On the image binarised at 0.5, 96 x 96, 16 inits, 1 T, all on the torus:
  area CV and aspect ratio of components of at least 4 px (spots), nearest-neighbour distance CV of their centroids (spots),
  stripe width CV = CV of the distance transform at its local maxima (stripes, labyrinth), peak power = share of non-DC power
  within 15 % of the peak wavenumber (all). Area CV without the 4 px limit is also reported.
  Unit = one rule (mean of its 16 images); null = 5 independent batches of 16 images at the setting chosen in M11.1.
  Decision rule: a metric separates new rules from the null if the permutation p, Holm-corrected over the targets it is used
  for, is below 0.05 AND the rules lie on the Gray-Scott side of the null. Separation in the wrong direction is reported as such.
- **M11.3 Success as a conjunction.** A sample has the right morphology if classify_morphology gives the target, std > 0.15 and the
  dominant wavelength is 8-16 px (the last two because a blank tissue is otherwise called a labyrinth). A rule passes if:
  (a) forms: at 1 T at least 75 % of 16 inits are right, from noise 0.1 or from a uniform start; (b) keeps: at least 75 % right at
  16 T; (c) regrows: mean window activity back to 80 % within 1 T after erasing the central half; (d) big: at least 3 of 4
  inits right on 256 x 256 after 2 T. a-c on 64 x 64. Gray-Scott is judged from its seeded squares and, separately, from noise 0.1.
  The static null fails (a) and (c) by construction: it has no dynamics. That is the point of the conjunction, not a result.
- **M11.4 Regrowth.** Samples at 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1 T, on 64 x 64 and 96 x 96. t80 = first sample where the mean
  window activity is at least 80 % of its value before damage. Hypothesis (PILOT, spots): Gray-Scott about 0.10 T, evolved
  0.20-0.25 T. Caveat fixed now: T is a convention (256 updates, 6000 Euler steps), so the measured formation time (first sample
  with 90 % of the score at 1 T) is reported too, and t80 is also given in units of it.
- **M11.5 Statistics.** Sample SD (ddof = 1), percentile bootstrap 95 % CI of the mean over seeds (10,000 resamples; too narrow for n = 5,
  said wherever it is shown), Holm over spots / stripes / labyrinth. A README claim "improved" stays only if Holm p < 0.05.

### M11 results (2026-12-29)
- **M11.1: the pilot holds.** Best static null, v2 at 96 x 96 on fresh images: spots 0.62, stripes 0.78, labyrinth 0.71 (pilot 0.63 / 0.78 /
  0.71). New rules: 0.53-0.66, 0.72-0.75, 0.62-0.67. For stripes and labyrinths the null beats all five new rules, for spots it is level
  with them. Binarised Gray-Scott (0.75 / 0.80 / 0.73) is only 0.02 above the null for stripes and labyrinths. The snapshot score
  alone supports no claim about the quality of a rule.
- **M11.2: only the aspect ratio really separates the new rules from the null** (1.64-1.73 against 2.03, Gray-Scott 1.08, Holm p 0.008; the null
  is at 1.91 or more at all 20 settings). Area CV does not (0.44-0.67 against 0.59, p 0.14). On nearest-neighbour distance, peak
  power and stripe width the null is MORE regular than the evolved rules.
  The decision rule was badly written: "on the Gray-Scott side of the null" also says yes when Gray-Scott and the null almost coincide and
  the rules lie far beyond both. That happened for stripes/width CV (rules 0.15-0.20, null 0.06, Gray-Scott 0.08) and labyrinth/peak power
  (0.35-0.42, 0.66, 0.61). `table.md` keeps the literal "yes"; both are counted here as the null being more regular.
  Pilot values: Gray-Scott area CV 0.07 and aspect 1.08 agree; area CV of new rules 0.44-0.67 (pilot 0.43-0.63) agrees; aspect ratios are
  higher here (pilot 1.40-1.46 evolved, 1.6 null), same order. The pilot's definition is not known, so its values are not used.
  Exploratory, not pre-registered: at the fill of the good new rules (about 0.3) the null has area CV 0.73-0.80, above all of them.
- **M11.3:** pass all four: Gray-Scott 3/3 (seeded start; from noise 0.1 it forms in 6-25 % of the inits), first rules 14/15 (labyrinth 1 does
  not keep), new rules 13/15 (spots 1: keeps, big; labyrinth 4: keeps), backprop 0/6. Of the three backprop rules that form spots, none keeps
  them for 16 T. So persistence is common, not universal, among evolved rules, for CMA-ES as well as OpenAI-ES.
- **M11.4: the pre-registered metric is flawed.** Taken literally, 2 of 5 new spot rules and most stripe rules "regrow" at 0.02 T (5 updates). The
  images show unstructured speckle: the erased state is not a rest state of these rules, activity flashes everywhere, then dips. M5 used the
  same activity metric. It also means that regrowth is not only invasion from the edges, as M5 assumed.
  POST HOC correction (`m11_regrowth.py`): activity and the share of power near 11.5 px must both be back to 80 % and stay there.
  Gray-Scott 0.20 / 0.10 / 0.15 T (spots / stripes / labyrinth); new rules 0.25 (4 of 5, seed 1 never) / 0.20-0.25 / 0.15-0.25 T. With lasting
  activity alone, spots give 0.10 against 0.20-0.25 T, which is the pilot. The gap is real but small for spots.
- **M11.5:** first against new rules, Holm over three targets: fitness v2 p = 0.048 / 0.024 / 0.048, score v2 0.032 / 0.024 / 0.032. The improvement
  survives, barely. With ddof = 1 some SDs grow by 0.01 (new spots 0.53 +- 0.08). It is an improvement on a score a static image matches.
- **Speed:** evolution costs the same per rule at any batch size (13.6 min per 64 x 600 run). Backprop gains from batching seeds: 6.8 min per
  seed with 5 seeds at once against 19 min alone (3,000 steps).

## M12 — Gate 1 decisions and checks (logged 2026-12-29, before any new training or M12 measurement)
Changes requested at Gate 1. GPU cap for everything left: 12 h.
- **Seeds.** D (plain backprop), E (pool), F (weight noise): seeds in the fixed order 0, 1, 2, ...; stop when 5 rules form spots at 1 T
  (at least 75 % of 16 inits right, M11.3 definition, from noise 0.1), at most 10. Seeds are trained in batches because that is three times
  cheaper, so the rule is checked after seed 4 and after seed 9, for all three conditions. Every trained seed is reported.
- **Primary outcome, all seeds:** passes "forms and keeps to 16 T". F (8 % noise) against D, two-sided Fisher exact test, with counts.
  Power is low: 0/5 against 3/5 gives p = 0.17, 0/5 against 4/5 p = 0.048.
- **Secondary, conditional on forming spots:** retention = score(16 T) / score(1 T).
- F at 3 % and 15 % only if time remains. OpenAI-ES at sigma 0.01, 5 seeds, otherwise as spots_b600. Other sigmas and ES + pool: skipped.
- A correlation pooled over methods is not evidence for H1 by itself. Key evidence: F against D, then the relation within methods.
- Order: checks, existing rules, then D, E, F 8 %, CMA-ES, ES sigma 0.01, then Phase 2 on spots. If over 12 h, cut F 3 % / 15 %, then CMA-ES, then
  the Phase 2 NCA variants; never D or F 8 %.
- **M12.1 Regrowth, confirmation.** The post hoc metric of M11.4 unchanged, on fresh inits (seed 1007, 32 of them), 64 x 64, samples at 0.05, 0.1, 0.125,
  0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.5, 1 T. 95 % interval of t80 per rule by bootstrap over inits.
- **M12.2 Regrowth or new formation?** The window's contrast and share of power near 11.5 px, relative to the formed pattern (both at least 80 %, lasting), are
  timed after erasing the window and from an all-zero grid. Ratio near 1 = the hole re-forms like empty tissue; well below 1 = the surroundings
  help. Gray-Scott from its rest state is expected never to form.
- **M12.3 Aspect ratio at equal fill.** For every new spot rule: null at the rule's own mean fill, bandwidths 0.05, 0.1, 0.2, 0.3, 5 batches of 16. The claim
  stays only if every rule's aspect ratio is below the null's at its own fill for all four bandwidths.
- **M12.4 Existing rules, EXPLORATORY (the results already exist).** All spot rules with 656 parameters and fire rate 0.5. Persistence: 16 inits (seed 7), 1 to 64 T.
  Flatness: score at 1 T under 32 Gaussian weight perturbations of 1, 3, 8, 15 % of the weight RMS (the same 32 directions for all rules, 8 inits), divided
  by the unperturbed score, median over perturbations. Ceiling check: if more than 80 % of the evolved rules that form spots have retention above 0.95,
  retention is at a ceiling and the continuous measure is used: morphology drift per T = distance between (anisotropy, Euler density,
  fill, wavelength / 11.5) at 1 T and 16 T, divided by 15, mean over inits.

## M13 — the main experiment (pre-registered 2026-12-29, before any tuning or training of E, F or the new evolution runs)
H1: evolution strategies find flatter regions of weight space, and flatness makes a rule keep its pattern. Spots only.
- **D** plain backprop = `backprop_spots` (seeds 0-2, no collapse recovery) extended with the same command. E and F also without recovery, so that D, E
  and F differ only in what is tested. The recovery run is reported in the exploratory set, not as D.
- **E** pool: 64 states per rule; each step takes 4, restarts the one with the lowest score from noise, scores after t1 and t1 + 128 updates, t1 uniform
  in 64-192 (mean 128, so the compute per step equals D), and stores the end states.
- **F** weight noise: every step evaluates the rule at theta + 0.08 x RMS(theta) x N(0, 1), a fresh draw per step and rule. Fixed horizon, no pool.
- All: Adam, 3,000 steps, 4 inits, fitness v3, same initial rule per seed, checkpoint chosen every 50 steps by the hard fixed-horizon
  fitness of the unperturbed rule on the same selection inits. E is therefore not selected for lasting either.
- **Tuning, equal for the three:** learning rate from 1e-3, 2e-3, 4e-3, 8e-3 on development seed 100, 400 steps, 2 inits, highest selection fitness. D was
  tuned that way in M10 (4e-3).
- **C** CMA-ES 64 x 600, v3, seeds 0-4 (`spots_cma_b600`). **B** OpenAI-ES sigma 0.01, otherwise as spots_b600 (`spots_oes_s001`). A = spots_b600.
- Measurements: `m12_flatness.py`, unchanged, for every rule (64 T, 32 perturbations at 1, 3, 8, 15 %).
- **Decision on H1.** Manipulation check first: median flatness at 8 % of F above that of D (exact permutation, one-sided, p < 0.05).
  Within-method relation: Spearman correlation of flatness (8 %) with the persistence measure chosen in M12.4, ranks computed inside each condition,
  averaged, tested by permuting within conditions; rules that form spots only; then repeated with score at 1 T partialled out.
  *Supported*: F passes "forms and keeps" more often than D (Fisher p < 0.05), the manipulation check holds, and the within-method relation has
  the expected sign with p < 0.05.
  *Not supported*: the manipulation check holds and F passes no more often than D; or E beats D (p < 0.05) and F passes no more often than D.
  *Undecided*: anything else.

## M14 — fair baselines on spots (pre-registered 2026-12-29, run after M13 in the remaining GPU time)
Question: do the evolved rules need more than reaction-diffusion? All scored like the other spot rules (v2, v3, binarised, forms / keeps).
- **M14.1 Swift-Hohenberg**, no training: du/dt = r u - (1 + lap / q0^2)^2 u + g u^2 - u^3, q0 = 2 pi / 11.5, semi-implicit spectral, dt 0.5, 400 time units, from
  noise of sd 0.1. Spots: r 0.05, 0.1, 0.2 with g 0.7, 1; labyrinth: r 0.1, 0.2, 0.3 with g 0. Image = u divided by the 99 % quantile of |u| of the
  sample, clipped to [0, 1]. Every setting is reported. PILOT: spots v2 0.80-0.84 smooth, 0.74-0.75 binarised; labyrinth 0.17-0.32.
- **M14.2 RD-constrained rule**: ds = g(s) + D lap(s), g an MLP 8 -> 38 -> 8 (tanh), one diffusion constant per channel in (0, 0.5) (stable), no gradients,
  654 parameters. Same search as spots_b600, seeds 0-4 (`spots_rd_b600`).
- **M14.3 Laplacian-only rule**: the usual network without the two Sobel inputs, 26 hidden units, 650 parameters. Same search, seeds 0-4
  (`spots_nosobel_b600`). Hypothesis for both: they reach the level of spots_b600 (permutation test on test fitness v3; "no difference shown" is
  not equality with 5 seeds, so the difference and its interval are reported).
- **M14.4 Optimised Gray-Scott**: F, k, Du, Dv in the box [0.01, 0.08] x [0.045, 0.07] x [0.1, 0.2] x [0.04, 0.1] (explicit Euler is stable there), OpenAI-ES with the
  same sigma and learning rate on sigmoid coordinates, fitness v3 with snapshots at 3,000 and 6,000 steps, 4 inits from seeded squares, pop 64. Reduced budget:
  40 generations (2,560 evaluations instead of 38,400, for 4 parameters instead of 656), starting at the best of 64 random points, 5 seeds.
- **M13 analysis code** (`m13_analyse.py`) was committed before any E, F, ES 0.01 or CMA-ES 64 x 600 rule existed. Checked on simulated data without a relation
  (600 runs, 2 groups of 8): the within-method test rejects at 0.05 in 4.2 % of cases, 5.7 % with an unrelated control and 8.7 % when a strong
  confounder is partialled out, so p-values "with score at 1 T partialled out" are slightly too small.

### M12 results (2026-12-29)
- **M12.1** t80 on fresh inits: Gray-Scott 0.175 / 0.10 / 0.125 T; new rules 0.20-0.275 / 0.175-0.225 / 0.15-0.25 T (intervals in `m12_checks/table.md`; spots seed 1 has
  no upper limit). **M12.2** Hole / empty grid time ratio 0.86-1.10 for all 15 new rules: the hole re-forms like empty tissue. Gray-Scott never forms from its rest
  state. **M12.3** Aspect ratio below the null at equal fill for 10/10 rules and 4 bandwidths: the claim stays.
- **M12.4, exploratory, 42 existing rules.** Form and keep to 16 T: CMA-ES 19/19 (all to 64 T), OpenAI-ES 9/12, GA 2/5 (0 to 64 T), backprop 0/6 (2 form at 1 T by the
  noise-0.1 criterion). So "evolution keeps its patterns" is not general: it depends on the evolution strategy.
  Ceiling: 32 of 36 evolved rules have retention above 0.95 (their score even rises), so drift per T is the persistence measure for M13, by the rule fixed above.
  Flatness (8 %) against drift within methods: rho -0.41, p 0.016; with score at 1 T partialled out -0.20, p 0.27. Against retention 0.26, p 0.14. The groups mix
  budgets and fitness versions, so this is weak evidence. Counterexamples: OpenAI-ES seeds that lose their pattern are flat (0.94-0.95).
  Share of clamped states goes with more drift (rho 0.48, p 0.003; one of four controls looked at, not corrected).
- **Amendment to M13, made before any E, F, ES 0.01 or CMA-ES 64 x 600 rule existed.** Backprop rules that never form spots are flat for a trivial reason (0.95-1.00: noise
  cannot spoil a score that is already poor), while the two that form spots have 0.79 and 0.27. Over all seeds the manipulation check could therefore not see
  F becoming flatter. It now compares rules that form spots only; the all-seed version is still reported. Everything else is unchanged.

### M13 running notes (2026-12-29)
- OpenAI-ES (sigma 0.01) and CMA-ES 64 x 600 train in a second process beside the backprop pipeline, to save time. Same configurations and seeds as registered.
  Wall times of these runs are therefore not comparable with earlier ones and must not be used for speed claims.
- Both processes stood still once for about 48 min (OpenAI-ES seed 2, generations 120-130). Windows logged no sleep event; cause unknown. Both went on by themselves.
- README: every SD over seeds is now the sample SD (n - 1), recomputed from the saved per-seed values. No mean changed.

## M15 - How does a rule lose its pattern? (Phase 4; written 2026-12-30, before any E or F rule was finished)

The user approved working past Gate 3 overnight. Descriptive case study of two rules, not a test over seeds: it cannot by itself explain a method difference.
- **Rules.** Collapsing: the forming D rule (`backprop_spots`) with the highest fraction of right patterns at 1 T, ties by score at 1 T. Lasting: among E and F rules that form
  and keep to 16 T, the one with the highest score at 1 T (same trainer, so the closest match); if there is none, the `spots_b600` rule with the median test fitness.
- **Run.** 16 fresh inits (seed 31), 64 x 64, 16 T, state looked at every 32 updates.
- **Onset**: first time at or after 1 T from which the median score stays below 80 % of its value at 1 T.
- **Which channel first**: per channel, the mean and spatial SD of each look, in units of their SD over the inits between 0.75 and 1.25 T (at least 0.02). A channel has drifted from the first look
  after 1 T at which the median over inits of the larger of the two is above 3 for the rest of the run. Report the order, and whether hidden channels go before the pigment.
- **Checkerboard**: share of a channel's non-DC power within the outer ring (radius above 0.8 of the Nyquist frequency). "Grows" = the median share, in any channel, at least doubles from 1 T
  AND exceeds 0.10 at or before the onset in the collapsing rule, and no channel does so within 16 T in the lasting rule.
- **Swap** (collapsing rule only): E = state at 1 T, L = state at onset + 2 T (at most 16 T). Four starts: E, L, pigment of E with hidden channels of L, pigment of L with hidden channels of E; 2 T more each.
  "The hidden state carries the collapse" = both mixed starts end nearer (median score) to the run that gave their hidden channels than to the one that gave their pigment. If E itself falls below 80 % within
  these 2 T, or L is not below 80 % of E at the start, the swap is not interpretable and is reported as such.

### M13 results (2026-12-30)

Main outcome, every trained seed. "Keeps" = at least 75 % of 16 inits right at 16 T. Flatness and drift: median over forming rules.

| condition | seeds | form | form and keep to 16 T | flatness 8 % | vs D, Fisher p |
|---|---|---|---|---|---|
| D backprop | 10 | 6 (1, 4, 5, 7, 8, 9) | 3 (5, 7, 9) | 0.91 | |
| E backprop + pool | 5 | 5 | 4 (0, 2, 3, 4) | 0.61 | 0.12 |
| F backprop + 8 % weight noise | 5 | 5 | 4 (0, 1, 2, 4) | 0.99 | 0.12 |
| B OpenAI-ES, sigma 0.01 | 5 | 5 | 4 (1, 2, 3, 4) | 0.94 | 0.12 |
| A OpenAI-ES, sigma 0.05 | 5 | 5 | 4 (0, 2, 3, 4) | 0.97 | 0.12 |
| C CMA-ES | 5 | 5 | 5 | 0.95 | 0.026 (one of five comparisons, not corrected) |

Every rule that keeps its spots to 16 T also keeps them to 64 T.

- **Registered verdict on H1: undecided.** F is flatter than D (forming rules, one-sided p 0.002) and keeps more often (4/5 against 3/10), but Fisher p = 0.12, and flatness
  against drift within methods gives rho -0.14, p 0.48 (expected sign, not significant). Two of the four conditions for "supported" fail; no condition for "not supported" holds.
- With score at 1 T partialled out the within-method relation is rho -0.44, p 0.028 (this version of the test rejects somewhat too often, see the M13 analysis-code note; it was not the registered test).
  Against retention at 16 T: rho -0.21, p 0.30. The answer depends on the measure, so no claim is made from it.
- **Against H1 as a general explanation:** E has the least flat rules of all conditions (median 0.61) and still 4 of 5 keep their spots.
- **The premise of the question is weaker than the pilot said.** The pilot had 0 of 3 backprop rules lasting (seeds 0-2). With 10 seeds, 3 keep their spots to 64 T, and among forming rules F against D is 4/5 against 3/6 (p 0.55).
  "Rules trained by backprop destroy their pattern" is not true in general: 7 of 10 fail, 4 because they never form spots and 3 because they lose them.
- D and F have the same learning rate (0.004, chosen by the same tuning), so their only difference is the noise. E uses 0.002.

### M15 results (2026-12-30), two rules, descriptive

Collapsing: `backprop_spots/1`. Lasting: `backprop_pool/4`.
- Onset of the collapse: 4.6 T. The pigment drifts first (4.0 T), then hidden channel 1 (4.25 T), 4 (10.4 T), 5 (13.25 T): hidden channels do not go before the pigment.
- The lasting rule also drifts by the same criterion (pigment from 1.6 T) without losing its pattern, so drift alone does not mean collapse.
- Checkerboard modes do not grow before the onset (one hidden channel only, from 13.6 T): not the cause here.
- Swap, scores 2 T later: early state 0.64, late state 0.50, early pigment with late hidden channels 0.48, late pigment with early hidden channels 0.52.
  "The hidden state carries the collapse" is **false** by the registered rule: both mixed states end near the late one, so either half of the late state is enough.

### F at 3 % and 15 % weight noise: start (written before they are trained)

Phase 3 used 5.9 of 12 GPU hours, so the two arms that were conditional on time are run: seeds 0-4 each, learning rate 0.004 as in D and F at 8 % (no new tuning), otherwise identical.
Descriptive only: counts "forms and keeps to 16 T", flatness and score per seed at 0, 3, 8, 15 %. They do **not** change the registered verdict. No further seeds for any arm, to avoid stopping when a p-value looks good.
The M14 baselines were started beside the last D seeds instead of after M13; they do not depend on its result.

### F at 3 % and 15 % weight noise: results (descriptive, verdict unchanged)

| weight noise | seeds | form | keep to 16 T | keep to 64 T | median flatness of forming rules | mean score at 1 T, all seeds |
|---|---|---|---|---|---|---|
| 3 % | 5 | 5 | 4 (0, 1, 2, 4) | 3 (0, 1, 2) | 0.87 | 0.67 |
| 15 % | 5 | 4 (0, 2, 3, 4) | 2 (0, 4) | 1 (4) | 0.98 | 0.54 |

- For comparison: no noise 3/10 keep, flatness 0.91; 8 % noise 4/5 keep, flatness 0.99.
- Lasting does not follow flatness across the noise levels: at 3 % the rules are not flatter than without noise, yet 4 of 5 last; at 15 % they are flatter, yet 2 of 5 last.
  This does not support H1, but the counts are small and no test was registered. H1 stays **undecided**.
- No further seeds are run. Every seed: `results/m13_noise/table.md`.

### M14.2 follow-up: can the RD-constrained rule make spots at all? (written before it is run)

Added after seeing seeds 0-3 of `spots_rd_b600` (test fitness v3 0.19-0.21, searches flat from about generation 300), so exploratory. A low score can mean that the rule
type cannot make spots, or that the search does not find them. Test: 1,024 random members of a hand-built activator-inhibitor family that is an exact subset of
the searched network; the best one on 2 starts is scored on 16 fresh starts. If its test fitness v3 is above the best searched seed, the failure is one of the
search and not of the rule type. If not, nothing is concluded (the family is small). One run, ranges fixed in `m14_rd_capacity.py`.

**Result.** Best of 1,024: selection 0.444, test fitness v3 **0.451** on 16 fresh starts, against 0.206 for the best of the evolved seeds 0-3; 1.1 % of the random
members exceed 0.206. By the rule above, the low score of `spots_rd_b600` is a failure of the **search** (OpenAI-ES, these settings, this parametrisation), not a
limit of the rule type. It must not be reported as "reaction-diffusion rules cannot do it". The hand-built family contains prior knowledge, so this is
not a fair comparison of methods. Saved in `results/m14_baselines/rd_capacity.json`.

### M14 results (2026-12-30)

- **M14.1** Swift-Hohenberg, spots: v2 0.873-0.902, v3 0.897-0.928, binarised 0.706-0.719 over 6 settings. Labyrinth with g = 0: v2 0.10 / 0.23 / 0.42, classified as stripes.
- **M14.4** Optimised Gray-Scott, seeds 0-4: v2 0.829, 0.866, 0.896, 0.864, 0.897. Not above the preset (0.90).
- **M14.3** Without Sobel inputs, test fitness v3 0.524, 0.541, 0.548, 0.528, 0.524 against 0.566, 0.376, 0.566, 0.557, 0.561: difference +0.008, 95 % Welch interval
  [-0.095, 0.111], exact permutation p = 1.0. No difference shown. 5/5 form and last to 64 T.
- **M14.2** RD-constrained, 0.191, 0.192, 0.206, 0.204, 0.223: difference -0.322 [-0.425, -0.219], p = 0.008. The hypothesis is **false** for this search. 1/5 form (seed 4),
  0/5 last to 16 T. The hand-built rule (0.451) is also above seed 4, so the conclusion of the follow-up stands.
- The interval method (Welch) was not named in the plan; it was chosen when the comparison was written, after the training scores were known.
- GPU time after Gate 1: about 11 h by wall clock (limit 12).

### Gate 3

Approved by the user on 2026-12-30, with H1 undecided. No push, merge or publication was approved with it.

### First test run on GitHub (2026-12-30)

85 of 86 tests passed on Linux. `test_population_batching_matches_individual_runs` failed: with its large random weights a 1e-7 difference grows about 10,000-fold in
10 steps, so rounding differs visibly between CPUs. It now compares every one of the 10 steps from the same state, with the same tolerance. No model code changed.
