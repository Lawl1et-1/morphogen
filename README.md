# MORPHOGEN: searching for local pattern-forming rules by neuroevolution

<a href="https://lawl1et-1.github.io/morphogen/"><img src="results/figures/demo_preview.gif" width="560" alt="The interactive demo: evolved rules (left) and Gray-Scott (right) growing spots, stripes and labyrinths from noise"></a>

**[Live interactive demo](https://lawl1et-1.github.io/morphogen/)** (runs the evolved rules in the browser next to
Gray-Scott; paint damage with the mouse; English / French). GitHub cannot run it inside this page, so it is served by
GitHub Pages.

![Classical models vs evolved rules](results/figures/hero.png)

*Left column: hand-written classical models (Gray-Scott reaction–diffusion, Wolpert's
positional information). Other columns: one evolved 3 × 3 rule per random seed, each run
from initial noise it never saw during evolution.*

## Key findings

- **Local rules found from statistics alone.** A 656-parameter neural cellular automaton
  (8 channels, 3 × 3 neighbourhood) is evolved by CMA-ES without backprop. Its fitness
  uses pattern statistics only (radial spectrum, Euler number, anisotropy, fill,
  persistence), never a pixel-by-pixel target. It grows spots, oriented stripes and
  isotropic labyrinths from noise in 5/5 seeds each (test fitness 0.40 ± 0.04,
  0.40 ± 0.04, 0.38 ± 0.03 on 16 unseen initial conditions).
- **Less regular than Gray-Scott, similarly robust.**
  - **Score:** 0.55–0.70 for the evolved rules vs 0.81–0.90 for Gray-Scott on the same
    statistics, at the right wavelength but with a broader spectrum.
  - **Regrowth:** erased windows regrow in a median 0.25 formation times, like
    Gray-Scott.
  - **Noise:** the patterns recover from strong noise.
  - **Scale:** they keep their statistics on 256 × 256 grids never seen in training.
- **Driven by the Laplacian, but not reaction–diffusion and not Turing.**
  - Removing the Laplacian input destroys every pattern.
  - Linear diffusion plus reaction explains only 41–70 % of the update, vs 96 %+ for
    Gray-Scott.
  - The uniform state is unstable at all scales, and the random update order breaks the
    symmetry.
  - Seeds share this family of mechanism but differ in details. For example, gradients
    are causally needed by some spot rules and not by others.
- **The French flag was not solved.** 4/5 seeds make one sharp boundary (two bands) and
  1/5 makes three ragged bands. The boundary forms where two fronts meet, not from a
  gradient read by thresholds, so after damage it re-forms elsewhere.
- **Ablations: stochastic updates matter most.**
  - With synchronous updates 0/5 seeds make spots; all get stuck on stripes.
  - At a fixed budget a wide population beats a long run (64 × 200: 0.41 ± 0.02;
    16 × 800: 0.29 ± 0.06).
  - OpenAI-ES ≈ CMA-ES > GA, and 16 channels add nothing over 8.

The limitations are stated in [§5](#5-limitations). Among them, two fitness definitions
had to be repaired after evolution exploited them; the failed versions are kept in
`results/runs/flag_v1` and `results/runs/labyrinth_v1`.

Everything reported, including failed versions, is in `results/`. Design decisions and
every failure are logged in [DECISIONS.md](DECISIONS.md).

## 1. Question

Animal coat patterns (spots, stripes, labyrinths) and the boundaries that split an
embryo into regions come from cells that only talk to their neighbours. Since Turing
(1952) such patterns are usually explained with a hand-written model: two diffusing
chemicals plus reaction terms (reaction–diffusion), or a morphogen gradient read by
thresholds (Wolpert, 1969). This project asks the reverse question. If we only say what
the pattern should look like *statistically*, can black-box search find local rules that
make it? And do those rules work like reaction–diffusion?

## 2. Method (short; details in [docs/method.md](docs/method.md) and [docs/fitness.md](docs/fitness.md))

**Model.** Each cell holds 8 real channels. Every step, every cell runs these stages:
- **Perception:** it reads its 3 × 3 neighbourhood through fixed filters (identity,
  Sobel x/y, 9-point Laplacian).
- **Update:** a shared MLP (32 → 16 → 8, tanh, 656 parameters) proposes an increment.
- **Firing:** the increment is applied to a random half of the cells (stochastic,
  asynchronous updates).

Channel 0 is the visible pigment. For the flag, the cell type is argmax(channels 0–2), and a
fixed source channel is 1 on the left edge.

**Search.** CMA-ES (σ₀ = 0.2, population 32, 400 generations = 12,800 rule evaluations,
≈5 min on a GTX 1660 Ti when the GPU is not shared). Each evaluation runs 4 fresh
noise initial conditions for 256 steps (flag: 384). The rule returned is the best on 8
held-out initial conditions. Reported numbers use 16 other test initial conditions.
OpenAI-ES and a GA are implemented for the ablation.

**Fitness (patterns).**
`score = contrast · spectrum · (0.3 + 0.7 · shape)`
- **contrast:** a contrast gate.
- **spectrum:** a radial-spectrum band score around λ* = 11.5 px.
- **shape:** a weighted sum of isotropy or anisotropy, Euler-number density (spots ≈ 1,
  stripes and labyrinths ≈ 0), fill fraction and bimodality.
- **labyrinth:** multiplied as well by an isotropy gate.

The rollout fitness averages the score at T and T + 128 steps. It is multiplied by a
persistence term (the pattern must not keep changing) and by an alive term (no blow-up).

**Fitness (flag).**
`score = sqrt(positional information · band profile)`
- **Positional information:** the mutual information between a cell's class and its
  column.
- **Band profile:** how well the column class fractions match three equal contiguous
  bands, in any colour order.

**Baselines.**
- **Gray-Scott:** spots F = 0.030, k = 0.062; labyrinth F = 0.037, k = 0.060; stripes are
  the labyrinth reaction with 1.5× faster u-diffusion along x, which orients the pattern.
  The presets were chosen so their wavelength (≈ 11.5 px) defines the target λ*.
- **Wolpert's French flag:** a diffusing, decaying morphogen with two thresholds.
- **Sanity check:** each GS preset scores highest on its own target (spots 0.90, stripes
  0.88, labyrinth 0.78) and the Wolpert flag scores 1.00. The fitness ranks the classical
  patterns correctly.

## 3. Results

### 3.1 Does evolution find the patterns? (M3/M4, 5 seeds each)

| target | test fitness (mean ± std) | per seed | morphology |
|---|---|---|---|
| spots | 0.40 ± 0.04 | 0.41, 0.38, 0.45, 0.40, 0.34 | 5/5 spots (irregular sizes, some elongated) |
| stripes | 0.40 ± 0.04 | 0.34, 0.43, 0.42, 0.38, 0.43 | 5/5 oriented stripes (anisotropy 0.82–0.98); the angle differs per seed |
| labyrinth (v2) | 0.38 ± 0.03 | 0.35, 0.33, 0.42, 0.41, 0.40 | 5/5 isotropic labyrinths (anisotropy 0.11–0.26, GS 0.13–0.25) |
| flag (v2) | 0.50 ± 0.08 | 0.35, 0.51, 0.53, 0.56, 0.53 | 4/5 two bands with one sharp boundary; 1/5 three ragged bands |
| *labyrinth v1 (failed)* | *0.38 ± 0.03 (v1 fitness)* | | *2/5 labyrinths, 3/5 oriented stripes* |
| *flag v1 (failed)* | *0.47 ± 0.01 (v1 fitness)* | | *salt-and-pepper noise, no bands (fitness exploit)* |

Fitness values are not comparable across targets (different terms). Training curves:
![fitness curves](results/figures/fitness_curves.png)

Emergence from noise (NCA left, classical model right):

<table>
<tr>
<td align="center"><img src="results/m5_compare/emergence_spots.gif" width="400" alt="Spots emerging from noise"><br>spots</td>
<td align="center"><img src="results/m5_compare/emergence_stripes.gif" width="400" alt="Stripes emerging from noise"><br>stripes</td>
</tr>
<tr>
<td align="center"><img src="results/m5_compare/emergence_labyrinth.gif" width="400" alt="Labyrinth emerging from noise"><br>labyrinth</td>
<td align="center"><img src="results/m5_compare/emergence_flag.gif" width="400" alt="French flag forming from noise"><br>flag</td>
</tr>
</table>

**Failures and what fixed them** (full log in [DECISIONS.md](DECISIONS.md)):

1. **Fitness v1 for all patterns (spots run).** Evolution found flickering high-contrast
   pixel noise, which collected the isotropy, fill and bimodality terms. Fix: the
   spectrum became a multiplicative gate.
2. **Labyrinth v1.** Isotropy was one additive term, so 3/5 seeds settled on oriented
   stripes. Fix: a multiplicative isotropy gate.
3. **Flag v1** (sum of purity, coverage and band terms). Static salt-and-pepper noise
   earned 0.47.
4. **Flag v2a/b** (purity-gated). The population collapsed to one uniform class,
   because a half-formed gradient mixes classes inside columns and scores below a
   uniform tissue.
5. **Flag v2.** Mutual information with x position: uniform tissue and noise both score
   0. This gave sharp boundaries but not three bands.

### 3.2 Evolved rules vs classical models (M5)

![comparison](results/m5_compare/comparison.png)

| target | model | #params | score (L=64) | wavelength (px) | spectrum similarity | persistence (8T) | erased window at 1T | t80 (T) | noise σ=1 recovered | bigger grid |
|---|---|---|---|---|---|---|---|---|---|---|
| spots | Gray-Scott | 4 | 0.90 | 11.5 | 1 (ref) | 0.91 | 1.01 | 0.25 | 0.90 | 0.92 (256²) |
| spots | NCA (5 seeds) | 656 | 0.55 ± 0.03 | 12.0 ± 0.3 | 0.42 ± 0.04 | 0.60 ± 0.03 | 1.00 ± 0.13 | 0.25 | 0.58 ± 0.03 | 0.58 ± 0.03 (256²) |
| stripes | Gray-Scott | 5 | 0.89 | 11.5 | 1 (ref) | 0.92 | 1.00 | 0.25 | 0.91 | 0.92 (256²) |
| stripes | NCA | 656 | 0.70 ± 0.01 | 11.6 ± 0.5 | 0.54 ± 0.04 | 0.76 ± 0.01 | 1.00 ± 0.01 | 0.25 | 0.73 ± 0.01 | 0.73 ± 0.01 (256²) |
| labyrinth | Gray-Scott | 4 | 0.81 | 11.8 | 1 (ref) | 0.79 | 0.99 | 0.25 | 0.81 | 0.86 (256²) |
| labyrinth | NCA | 656 | 0.59 ± 0.03 | 12.0 ± 0.5 | 0.53 ± 0.04 | 0.57 ± 0.12 | 0.97 ± 0.06 | 0.25 | 0.61 ± 0.03 | 0.63 ± 0.03 (256²) |
| flag | Wolpert | 4 | 1.00 | – | – | 1.00 | 1.00 | 0.25 | 1.00 | 0.63 (W=128) |
| flag | NCA | 656 | 0.64 ± 0.04 | – | – | 0.66 ± 0.02 | 0.53 ± 0.15 | never (4/5) | 0.66 ± 0.03 | 0.51 ± 0.05 (W=128) |

How to read the columns (full protocol in [docs/method.md](docs/method.md) §4):

- **T (formation time):** each model's own formation time, 256–384 NCA updates or 6000
  Gray-Scott Euler steps. All times are in units of T because the two models have
  unrelated time scales.
- **score:** the snapshot score (fitness without the persistence term) after T.
- **erased window:** the central 50 % × 50 % square is reset to the rest state. The
  number is the damaged window's activity relative to the intact tissue (fill and
  contrast ratio, 1 = healed).
- **t80:** the first sampled time with ≥ 80 % recovery.
- **noise σ=1:** one-shot Gaussian noise of one channel standard deviation, then T steps
  of relaxation.
- **bigger grid:** the same rule on a 256² torus (flag: width 128) with no retraining.

What the comparison shows:

- **Similarity.** The evolved patterns have the right wavelength (12.0 / 11.6 / 12.0 px vs
  the 11.5 target) but a broader spectrum: power leaks to neighbouring wavenumbers
  ([spectra](results/m5_compare/spectra.png)). Gray-Scott makes near-perfect hexagonal
  spots. The NCA makes spots of irregular size, some elongated into short worms, which
  costs it on the topology and spectrum terms. The NCA's binary, saturated pigment (it
  pushes channel 0 to the clamp) makes edges sharp, whereas GS fields are smooth.
- **Robustness.** For all three periodic patterns, the evolved rules match Gray-Scott on
  regeneration: median t80 = 0.25 T, the first sampled time. Per seed it is 0.25–1 T for
  spots, 0.25 T for all stripes and 0.25–0.5 T for labyrinths. Strong noise does
  not destroy them, and they keep their statistics on grids 16× larger in area. The
  patterns are local, translation-invariant mechanisms, not memorised layouts. One
  caveat: the regeneration GIFs (96² grid, 48-px hole) show the NCA healing visibly more
  slowly than Gray-Scott inside that first T. The hole fills by invasion from its edges.
- **Persistence.** NCA patterns keep changing slowly. Persistence at 8T is 0.57–0.76 vs
  0.79–0.92 for GS, and labyrinth seeds differ the most (± 0.12). The NCA patterns are
  quasi-stable: they keep slowly rearranging.
- **Flag.** Wolpert's model is perfect by construction on the training width. But its
  decay length is fixed, so on a twice-wider tissue the bands do not rescale (0.63).
  The evolved flags lose less on the wider tissue relative to their own score (0.64 →
  0.51). They fail the damage test: 4/5 seeds never get back to 80 % of their pre-damage
  layout. In the regeneration GIF below the boundary re-forms ≈20 % of the width away from
  where it was and stays there.

  <img src="results/m5_compare/regeneration_flag.gif" width="400" alt="French flag regrowing after damage">

  Positional information that depends on history is the clearest sign that the evolved
  flag mechanism is not gradient + threshold. Both edges matter: the source edge and the
  zero-padded far edge each launch a front, and the boundary forms where the fronts meet.
- **Parameters.** 4–5 for the classical models vs 656 for the NCA. The NCA's extra
  parameters buy generality (one architecture for all targets) but not quality on any
  single target.

### 3.3 What did evolution find? Interpretation (M6)

Each rule was probed four ways ([results/m6_interpret/summary.md](results/m6_interpret/summary.md)).
The same pipelines were first checked on Gray-Scott, where they recover the exact
equations (4 terms per species, RD R² ≥ 0.96).

**1. Function classes.** Small MLPs were fitted to (state, perception) → update samples
from real rollouts, each restricted to one class:

- **R**: reaction only, `g(s)`;
- **RD**: reaction plus linear diffusion, `g(s) + D·∇²s`;
- **RDnl**: reaction nonlinear in the Laplacian, `g(s, ∇²s)`;
- **ISO**: adds rotation-invariant gradient products;
- **FULL**: `g(s, ∇²s, ∇s)`.

![function classes](results/m6_interpret/function_classes.png)

| held-out R² of the pigment update | R | RD | RDnl | ISO | FULL |
|---|---|---|---|---|---|
| Gray-Scott (3 presets, u and v) | 0.59–0.80 | **0.96–0.995** | ≈1 | ≈1 | ≈1 |
| spots NCA (5 seeds) | 0.18–0.50 | 0.41–0.70 | 0.74–0.86 | 0.70–0.83 | 0.99–1.00 |
| stripes NCA | 0.14–0.32 | 0.46–0.64 | 0.68–0.79 | 0.68–0.82 | 0.99–1.00 |
| labyrinth NCA | 0.34–0.41 | 0.57–0.66 | 0.78–0.85 | 0.75–0.85 | 1.00 |

**The evolved rules are not reaction–diffusion in the strict sense.** Linear diffusion
plus any local reaction explains only 41–70 % of the update's variance. Letting the
reaction depend nonlinearly on the Laplacian raises this to 68–86 %. The last 15–30 % needs
the oriented gradients, and for stripes it needs them most. The fixed filters allow a
cleaner RD rule, but evolution did not find one.

**2. Causal filter ablation.** The Laplacian or the gradient inputs were zeroed in the
evolved rule, which was then re-run from noise. Test fitness:

| target | intact | −gradients | −Laplacian |
|---|---|---|---|
| spots | 0.33–0.45 | **3/5 collapse** (≤ 0.01); seeds 2, 3 unaffected (0.43, 0.41) | all collapse (≤ 0.05) |
| stripes | 0.33–0.44 | **5/5 collapse** (≤ 0.07) | all collapse (≤ 0.02) |
| labyrinth | 0.32–0.43 | 4/5 unaffected; seed 1 0.32 → 0.13 | all collapse (≤ 0.02) |

The Laplacian is essential everywhere and is also the largest first-order attribution
(0.52–0.62 of the update, [filter importance](results/m6_interpret/filter_importance.png)).
Gradients are essential for every oriented-stripe rule. An isotropic Laplacian cannot
choose a direction, so this is the expected mechanism for orientation. Most labyrinth
rules do not need gradients. Spot rules split, so the seeds do not share one mechanism.

**3. Not a Turing instability.** In Turing's mechanism the uniform state is stable
without diffusion and is destabilised by it at a finite wavelength. For every evolved
rule:

- every homogeneous fixed point (1–4 per rule, found by Newton from 48 starts) is
  already unstable without spatial coupling (growth factor 1.1–3.6 per step at k = 0);
- the instability is strongest at the grid scale, so linear theory predicts λ ≈ 1.6 px,
  while the observed λ is 10.8–13.5 px;
- the uniform (mean-field) dynamics oscillate in 12/15 rules and saturate several
  channels at the ±5 clamp in the others.

The wavelength is therefore set by nonlinear saturation and smoothing, not by a linear
instability. ([dispersion](results/m6_interpret/dispersion.png)). Gray-Scott in the
regimes used here is not Turing either: its only uniform state (u, v) = (1, 0) is
linearly stable, and patterns need a finite seed.

**4. Symmetry breaking.** Started from exactly zero (a = 0), every pattern-target rule
still forms its pattern. Its fitness is within 0.09 of the value at the trained amplitude
(0.1), across amplitudes 0 to 1. The stochastic update
mask alone breaks the symmetry. Gray-Scott forms nothing from small uniform noise (score
0.00 at a ≤ 0.01) and needs its seeded squares.

Further measurements:

- **Effective dimensionality:** the participation ratio of the 8 channels is 2.3–5.3.
- **Sparse polynomial regression:** a sparse cubic polynomial in all 8 channels and
  their Laplacians needs 73–106 terms for R² 0.42–0.70. No compact closed form was found.
  The one term every rule shares is a positive self-diffusion of the pigment
  (+0.16 to +0.47 · ∇²s₀).

**Flag rules.** The same picture holds, with one difference:

- **Inputs:** removing either the gradients or the Laplacian destroys all five flags
  (fitness ≤ 0.12). Moving a front toward or away from an edge needs a direction.
- **Dimensionality:** the flag rules are the lowest-dimensional, with 1.7–2.9 effective
  channels.
- **Function classes:** RD R² is 0.58–0.72 and RDnl R² 0.76–0.88.
- **Noise sensitivity:** two seeds depend on the initial noise. Seed 1 needs noise of
  amplitude ≥ 0.1 (fitness 0.17 from a zero start), and seed 2 fails at amplitude 1
  (0.09). The pattern-target rules are much less sensitive (see point 4).


### 3.4 Do different seeds converge to the same mechanism?

**Partly: the same family, different implementations.** All 15 pattern rules share
these features:

- the Laplacian dominates the update and is causally necessary;
- the pigment diffuses positively;
- the uniform state is unstable at all scales;
- 2–5 effective channels;
- updates nonlinear in the Laplacian.

They differ in these:

- **Gradients:** whether gradients are needed (spots: 3/5 seeds yes, 2/5 no; labyrinth:
  1/5 yes).
- **Homogeneous states:** how many there are (1 to 4).
- **Mean-field dynamics:** whether the uniform dynamics oscillate or sit at the clamp.
- **Coupling:** which hidden channels couple to the pigment and with what sign. The
  sparse equations share almost no terms beyond ∇²s₀. The channels have no fixed
  meaning across seeds (any permutation of the hidden channels is an equivalent rule),
  so this comparison is only coarse.
- **Flag:** different seeds pick different colour pairs and boundary positions.


## 4. Ablations (M7, spots target, 5 seeds each, same budget of 12,800 rule evaluations)

![ablations](results/m7_ablations/ablations.png)

| change from the default | test fitness | per seed | seeds that make spots |
|---|---|---|---|
| **default** (C = 8, 3×3, fire rate 0.5, CMA-ES, pop 32 × 400) | 0.40 ± 0.04 | 0.41, 0.38, 0.45, 0.40, 0.34 | 5/5 |
| C = 4 channels (336 params) | 0.32 ± 0.07 | 0.26, 0.35, 0.26, 0.43, 0.28 | 3/5 (2 make stripes) |
| C = 16 channels (1,296 params) | 0.39 ± 0.04 | 0.35, 0.41, 0.45, 0.40, 0.36 | 5/5 |
| 5×5 perception | 0.33 ± 0.12 | 0.24, 0.47, 0.25, 0.22, 0.48 | 2/5 (3 make stripes) |
| synchronous updates (fire rate 1) | 0.27 ± 0.02 | 0.23, 0.28, 0.29, 0.27, 0.28 | **0/5** (all make stripes) |
| OpenAI-ES (σ 0.05, Adam lr 0.03) | 0.42 ± 0.09 | 0.50, 0.31, 0.48, 0.49, 0.31 | 5/5 |
| GA (truncation + elitism) | 0.34 ± 0.02 | 0.33, 0.34, 0.37, 0.35, 0.33 | 5/5 |
| pop 16 × 800 generations | 0.29 ± 0.06 | 0.36, 0.31, 0.22, 0.35, 0.21 | 5/5 |
| pop 64 × 200 generations | 0.41 ± 0.02 | 0.38, 0.42, 0.41, 0.39, 0.44 | 5/5 |

"Makes spots" is measured, not judged by eye: anisotropy < 0.5 and Euler density > 0.5 on
8 test initial conditions (`results/m7_ablations/morphology.json`). With 5 seeds a
difference of about 0.05 in the mean is within noise. Only the effects below are large
compared with the seed-to-seed spread.

- **Stochastic updates matter most.** With synchronous updates every seed got stuck on
  oriented stripes, which the spots fitness scores at about 0.25. This fits M6, where the
  random update mask was the symmetry breaker: evolved rules form patterns even from an
  exactly uniform start. Without the mask, stripes along a lattice direction are the
  easy solution.
- **A failure mode, not a capacity limit.** The stripes trap shows up whenever the
  search is harder: 2/5 seeds with 4 channels and 3/5 with 5×5 perception. The two 5×5
  seeds that escaped are among the best spot rules of the study (0.47, 0.48; only one
  OpenAI-ES seed is higher, 0.50), so the larger neighbourhood helps when it does not hurt. 16 channels change nothing, so the
  default 8 channels are not the bottleneck at this budget.
- **Optimiser.** At equal budget OpenAI-ES (tuned σ) has the best mean, but it splits into
  very good (≈0.49) and mediocre (≈0.31) seeds. CMA-ES is between them and more
  reliable. The GA is consistent but lower. A one-seed step-size sweep preceded this
  (DECISIONS.md), so the ranking OES ≈ CMA-ES > GA is tentative.
- **Population size.** At a fixed budget, wider populations with fewer generations work
  better (pop 64 × 200: 0.41 ± 0.02, the lowest spread) than narrow ones with more
  generations (pop 16 × 800: 0.29 ± 0.06). The landscape rewards exploration more than
  long refinement.


## 5. Limitations

- **The French flag was not solved.** No seed produced three clean bands (§3.1, §3.2),
  and the evolved boundary is history-dependent.
- **Fitness repairs.** The labyrinth fitness was repaired once (v1: 3/5 seeds made
  stripes, kept in `results/runs/labyrinth_v1`). The flag fitness was repaired after two
  exploits: v1's salt-and-pepper noise is kept in `results/runs/flag_v1`, and the
  purity-gated version is documented in DECISIONS.md.
- **The fitness defines the task.** Every target needed at least one round of fitness
  repair after evolution exploited a loophole (pixel noise, stripes-as-labyrinth,
  salt-and-pepper flags, uniform tissue). The final definitions were fixed after
  inspecting failures, never per seed. Still, they were designed by looking at what
  evolution produced, and a new target would need the same iteration.
- **Small budgets.** 12,800 rule evaluations per run with 4 initial conditions per
  evaluation. The `_large` configs (≈10× budget) exist but were not run, so "the flag
  was not solved" is a statement about this budget.
- **Scores are not perceptual similarity.** A score of 0.55 vs 0.90 means "further from
  the statistics of an ideal GS pattern", not "looks 40 % worse". The hero figure is the
  better judge.
- **Comparisons are per formation time.** NCA and GS time scales are unrelated (1 NCA
  update vs 6000 Euler steps per T), so speed comparisons are made in units of each
  model's own T. Per-step noise is therefore not compared across models (DECISIONS.md, M5).
- **One GPU, one machine.** Results are deterministic on this machine (seeded, cuDNN
  deterministic), but not guaranteed bit-identical on other GPUs.
- **No backprop baseline.** The optional differentiable-NCA baseline was not built, so
  the cost of evolution vs gradient training is not measured here.

## 6. What I learned

- **Statistical fitness functions get exploited first.** In this project,
  evolution's first answer to every target was a cheap statistical forgery: pixel noise
  that is "isotropic and bimodal", stripes that are "labyrinth-like enough", noise with
  high column purity. Multiplicative gates (no structure → no score) worked better than
  extra additive terms every time.
- **Plateaus vs landscapes.** The flag failure with a purity gate was not a flat plateau
  that soft labels could fix: it was a landscape where the trivial solution (uniform
  tissue) beats every intermediate step toward the real one. Choosing a fitness that
  scores both trivial solutions at exactly 0 (mutual information) mattered more than
  any optimiser setting.
- **Regeneration comes almost for free for periodic patterns.** Rules evolved only to
  *form* a pattern from noise also re-form it after damage, at a similar speed to
  Gray-Scott when measured in formation times.
  The same is not true for the flag: a pattern that depends on global position needs a
  mechanism that stores position, and the evolved one does not.
- **"Looks like reaction–diffusion" is a testable claim.** It is best tested causally
  (ablate the gradient or Laplacian inputs and watch the pattern) and by function class
  (how much of the update an additive Laplacian model explains), not by eye.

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
install downloads about 4 minutes' worth of packages, the 38 tests take about 20 s, and the last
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
.venv\Scripts\python -m pytest -q                                 # 38 unit tests, ~30 s

.venv\Scripts\python experiments\m1_baselines.py                  # Gray-Scott / Wolpert + fitness sanity check
.venv\Scripts\python -u experiments\evolve.py --config configs\spots.yaml      # 5 seeds, ~5 min each on a GTX 1660 Ti
.venv\Scripts\python -u experiments\evolve.py --config configs\stripes.yaml
.venv\Scripts\python -u experiments\evolve.py --config configs\labyrinth.yaml
.venv\Scripts\python -u experiments\evolve.py --config configs\flag.yaml
.venv\Scripts\python experiments\m5_compare.py                    # comparison + robustness (~40 min)
.venv\Scripts\python experiments\m6_interpret.py                  # rule interpretation (~1 h)
.venv\Scripts\python -u experiments\m7_ablations.py               # 40 runs (~4 h)
.venv\Scripts\python experiments\m8_figures.py                    # README figures
.venv\Scripts\python experiments\m8_export_web.py                 # demo/index.html
```

- **Single seed or overrides:**
  `--seeds 0 --set evo.generations=100 nca.channels=16 --name my_run`.
- **Larger budget:** `configs/<target>_large.yaml` (population 64 × 1000 generations,
  8 initial conditions per evaluation, ≈10× the small config).
- **Re-runs:** finished seeds are skipped.
- **Determinism:** every run is seeded (`evo.seed`, initial conditions from fixed
  generators), so a rerun on the same machine reproduces the numbers.

**Interactive demo.** Live at [lawl1et-1.github.io/morphogen](https://lawl1et-1.github.io/morphogen/),
or download [demo/index.html](demo/index.html) and open it locally in a browser (no server needed). GitHub shows
that file as source code and never runs its JavaScript; GitHub Pages serves it through
`.github/workflows/pages.yml`. It runs the evolved rules and Gray-Scott side by side in JavaScript. You can paint
damage with the mouse and change noise, fire rate and speed. Below the canvases the page gives a short method summary and the key
results table. EN | FR and Light | Dark toggles sit in the top-right corner (defaults: English,
light); a choice the visitor makes is remembered in the browser's localStorage.

## 8. Future work

- **Flag:** a curriculum (two bands first, then three), the large budget, or a fitness
  term for boundary *position* across damaged and undamaged runs, which would select
  directly for gradient-like positional information.
- **Regularity:** adding a regularity term (peak sharpness of the spectrum) and checking
  whether more regular spots need more channels or a different perception.
- **Backprop baseline:** the same NCA trained through time by gradient descent on the
  same statistics (they are differentiable except the Euler number), to compare cost
  and solution type.
- **Symbolic distillation:** fitting a small closed-form RD-like model to an evolved rule
  and checking whether it still makes the pattern.
- **Other patterns:** FitzHugh–Nagumo (travelling waves, spirals) as an extra baseline,
  and targets defined by moving rather than static statistics.

## Repository layout

```
configs/        YAML configs (default + per target, *_large, baselines)
morphogen/      nca.py, evolution.py (CMA-ES / OpenAI-ES / GA), fitness.py, tasks.py,
                baselines.py (Gray-Scott, Wolpert), analysis.py (M5 tests),
                interpret.py (M6), runs.py, viz.py, utils.py
experiments/    m1_baselines, evolve, m5_compare, m6_interpret, m7_ablations, m8_*
tests/          pytest: grid update & locality, fitness metrics, Gray-Scott sanity, ...
docs/           method.md, fitness.md
results/        runs/<target>/seed<k>/ (rule best.npz, config, log, history, final.png;
                emergence.gif is regenerated by the scripts and not versioned),
                m1_baselines, m5_compare, m6_interpret, m7_ablations, figures
demo/           index.html (self-contained interactive demo)
PLAN.md, PROGRESS.md, DECISIONS.md, FINAL_SUMMARY.md
```

## License

MIT, see [LICENSE](LICENSE).
