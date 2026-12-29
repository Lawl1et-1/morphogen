# MORPHOGEN: searching for local pattern-forming rules by neuroevolution

<a href="https://lawl1et-1.github.io/morphogen/"><img src="results/figures/demo_preview.gif" width="560" alt="The interactive demo: evolved rules (left) and Gray-Scott (right) growing spots, stripes and labyrinths from noise"></a>

**[Live interactive demo](https://lawl1et-1.github.io/morphogen/)** (runs the evolved rules in the browser next to
Gray-Scott; paint damage with the mouse; English / French). GitHub cannot run it inside this page, so it is served by
GitHub Pages.

![Classical models vs evolved rules](results/figures/hero_b600.png)

*Left column: a hand-written classical model (Gray-Scott reaction–diffusion). Other columns: one evolved 3 × 3 rule per random seed (second round, all
five seeds, weak ones included), each run from initial noise it never saw during evolution. The first
round, with the French flag, is in [hero.png](results/figures/hero.png).*

## Key findings

- **Evolved rules form, keep and re-form patterns from local dynamics; the snapshot score alone does not show this.**
  - *The score is weak.* A static image (white noise filtered around 11.5 px, then thresholded) that never went through
    any dynamics scores 0.62 / 0.78 / 0.71 on spots / stripes / labyrinths, against 0.63 / 0.74 / 0.66 for the evolved rules.
  - *The dynamics are the evidence.* 13 of 15 new rules (14 of 15 first rules) pass four tests together: they form the
    pattern from noise, still have it after 16 formation times, re-form it after damage and work on 256 × 256 grids. A
    static image cannot pass the first or the third.
  - *Regularity, never used in training.* At equal fill, evolved spots are rounder than those of the static image (aspect
    ratio 1.64–1.73 against 1.85–2.15; Gray-Scott 1.08). On the other measures they are no better or less regular.
    [Details](#static-image-control).
- **Local rules found from statistics alone.** A 656-parameter neural cellular automaton
  (8 channels, 3 × 3 neighbourhood) is evolved without backprop. Its fitness uses pattern
  statistics only (radial spectrum, Euler number, anisotropy, fill, persistence), never a
  pixel-by-pixel target. It grows spots, oriented stripes and isotropic labyrinths from noise in
  5/5 seeds each.
- **A second round raised the scores of all three patterns.** Test fitness on 16 unseen initial conditions, same
  metric (v2) for both rounds; the gains are the same under the new metric (v3). They barely pass a Holm correction over
  the three targets, and they are gains on a score that a static image also reaches:

  | | first rules | new rules | permutation p, Holm |
  |---|---|---|---|
  | spots | 0.40 ± 0.04 | **0.53 ± 0.08** | 0.048 |
  | stripes | 0.40 ± 0.04 | **0.50 ± 0.03** | 0.024 |
  | labyrinth | 0.38 ± 0.04 | **0.51 ± 0.06** | 0.048 |

  One spot seed (0.38) and one labyrinth seed (0.40) did not get past the level of the first round.
- **Still less regular than Gray-Scott, and on most measures less regular than filtered noise.** Evolved pigment is almost
  black and white, and sharp edges alone cost Gray-Scott 0.10–0.15 points. Pattern score (v2):

  | | Gray-Scott | Gray-Scott, binarised | first rules | new rules |
  |---|---|---|---|---|
  | spots | 0.90 | 0.75 | 0.55 ± 0.03 | 0.63 ± 0.05 |
  | stripes | 0.89 | 0.78 | 0.70 ± 0.02 | 0.74 ± 0.01 |
  | labyrinth | 0.81 | 0.72 | 0.59 ± 0.03 | 0.65 ± 0.02 |

- **Re-formation after damage is comparable to Gray-Scott or slower, depending on the pattern and the metric.** Structure
  at the right wavelength is back to 80 % after 0.20–0.28 T for the new spot rules (Gray-Scott 0.18 T), 0.18–0.23 T for
  stripes (0.10 T) and 0.15–0.25 T for labyrinths (0.13 T). The two tests are not equivalent: the erased area of an
  evolved rule re-forms its pattern from scratch, as fast as an empty grid does (time ratio 0.86–1.10), while Gray-Scott's
  erased state is stable, so its pattern has to invade from the edges ([table](results/m12_checks/table.md)). Patterns also
  recover from strong noise, and they keep their statistics on 256 × 256 grids never seen in training (one weak spot rule
  of the second round does not).
- **The limit is not only the network.** Trained by gradient descent, the same network reached a higher spot
  fitness in its best run (0.64 against 0.57 for the best evolved rule), but only 1 of 3 seeds worked, most of the gain
  is smooth pigment, and that rule destroys its own pattern when left running. Evolved rules were more reliable
  (0.53 ± 0.08 against 0.39 ± 0.23) and 4/5 keep their score for 16 formation times (§3.5).
- **Driven by the Laplacian, but not classical reaction–diffusion.**
  - Removing the Laplacian input destroys every pattern (30/30 rules).
  - Reaction plus linear diffusion explains 41–80 % of the update, vs 96 %+ for Gray-Scott.
  - Linear stability theory does not set the pattern size: wherever it applies it predicts about
    1.4–2.6 px, against 10.6–13.5 px observed. Two of the 15 new rules meet Turing's formal criterion,
    but also at the grid scale.
  - The random update order breaks the symmetry: patterns form even from an exactly uniform start.
  - Seeds share this family of mechanism but differ in details. For example, gradients
    are causally needed by some spot rules and not by others.
- **The French flag is partly solved.** In the first round 0/5 seeds made three clean bands. With a gate on the
  smallest colour fraction and a warm start, 3/5 do (§3.6), but only one of them keeps its flag for eight formation
  times and regrows it after damage. The other two lose the third band again.
- **Ablations (first round): stochastic updates matter most.**
  - With synchronous updates 0/5 seeds make spots; all get stuck on stripes.
  - At a fixed budget a wide population beats a long run (64 × 200: 0.41 ± 0.02;
    16 × 800: 0.29 ± 0.07).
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

**Search.** Two rounds were run and both are reported:

| | optimiser | population × generations | rule evaluations | fitness |
|---|---|---|---|---|
| **first rules** | CMA-ES (σ₀ = 0.2) | 32 × 400 | 12,800 (≈5 min on a GTX 1660 Ti) | v2 |
| **new rules** | OpenAI-ES (σ = 0.05, Adam lr 0.03) | 64 × 600 | 38,400 (≈15 min) | v3 |

The new flag rules are the exception: CMA-ES, 64 × 600, v3, started from the first rules (§3.6). For the patterns, the
setup of the second round was chosen in a pilot ([§3.5](#35-is-the-limit-the-network-or-the-search)).
Each evaluation runs 4 fresh noise initial conditions for 256 steps (flag: 384). The rule returned
is the best on 8 held-out initial conditions. Reported numbers use 16 other test initial
conditions. A GA is implemented for the ablation.

**Fitness (patterns).**
`score = contrast · spectrum · (0.3 + 0.7 · shape)`
- **contrast:** a contrast gate.
- **spectrum:** a radial-spectrum band score around λ* = 11.5 px.
- **shape:** a weighted sum of isotropy or anisotropy, Euler-number density (spots ≈ 1,
  stripes and labyrinths ≈ 0), fill fraction and, in v2 only, bimodality.
- **labyrinth:** multiplied as well by an isotropy gate.

*Version 3* drops the bimodality term. It rewarded black-and-white pigment, while the sharp edges
of such pigment put power in the harmonics that the spectral term punishes, so the two terms pulled
against each other. Changing a metric changes scores by itself, so **old and new rules are always
scored with both versions**.

The rollout fitness averages the score at T and T + 128 steps. It is multiplied by a
persistence term (the pattern must not keep changing) and by an alive term (no blow-up).

**Fitness (flag).**
`score = sqrt(positional information · band profile)`
- **Positional information:** the mutual information between a cell's class and its
  column.
- **Band profile:** how well the column class fractions match three equal contiguous
  bands, in any colour order.

Two bands already score 0.65 here. *Version 3* multiplies the score by
`min(1, smallest class fraction / 0.25)`, so two bands no longer pay (§3.6).

**Baselines.**
- **Gray-Scott:** spots F = 0.030, k = 0.062; labyrinth F = 0.037, k = 0.060; stripes are
  the labyrinth reaction with 1.5× faster u-diffusion along x, which orients the pattern.
  The presets were chosen so their wavelength (≈ 11.5 px) defines the target λ*. They are
  reported **smooth and binarised at 0.5**: the evolved pigment is almost black and white, and sharp
  edges alone cost Gray-Scott 0.10–0.15 points, so only the binarised column compares like with like.
- **Wolpert's French flag:** a diffusing, decaying morphogen with two thresholds.
- **Sanity check:** each GS preset scores highest on its own target (spots 0.90, stripes
  0.88, labyrinth 0.78) and the Wolpert flag scores 1.00. The fitness ranks the classical
  patterns correctly.

## 3. Results

### 3.1 Does evolution find the patterns? (5 seeds each)

**First rules** (CMA-ES, 32 × 400, fitness v2):

| target | test fitness (mean ± std) | per seed | morphology |
|---|---|---|---|
| spots | 0.40 ± 0.04 | 0.41, 0.38, 0.45, 0.40, 0.34 | 5/5 spots (irregular sizes, some elongated) |
| stripes | 0.40 ± 0.04 | 0.34, 0.43, 0.42, 0.38, 0.43 | 5/5 oriented stripes (anisotropy 0.82–0.98); the angle differs per seed |
| labyrinth | 0.38 ± 0.04 | 0.35, 0.33, 0.42, 0.41, 0.40 | 5/5 isotropic labyrinths (anisotropy 0.11–0.26, GS 0.13–0.25) |
| flag | 0.50 ± 0.09 | 0.35, 0.51, 0.53, 0.56, 0.53 | 4/5 two bands with one sharp boundary; 1/5 three ragged bands |
| *labyrinth v1 (failed)* | *0.38 ± 0.03 (v1 fitness)* | | *2/5 labyrinths, 3/5 oriented stripes* |
| *flag v1 (failed)* | *0.47 ± 0.02 (v1 fitness, 2 seeds)* | | *salt-and-pepper noise, no bands (fitness exploit)* |

**New rules** (OpenAI-ES, 64 × 600, fitness v3), with old and new rules scored under both versions. The
Gray-Scott rows show the pattern score only, smooth and binarised at 0.5:

| target | model | makes the pattern | test fitness, v2 | test fitness, v3 | pattern score, v2 | pattern score, v3 | score, v2, binarised |
|---|---|---|---|---|---|---|---|
| spots | Gray-Scott | | – | – | 0.90 | 0.94 | 0.75 |
| spots | Gray-Scott, binarised | | – | – | 0.75 | 0.75 | 0.75 |
| spots | NCA, first rules | 5/5 | 0.40 ± 0.04 | 0.39 ± 0.04 | 0.55 ± 0.03 | 0.54 ± 0.03 | 0.54 ± 0.03 |
| spots | **NCA, new rules** | 5/5 | 0.53 ± 0.08 | 0.53 ± 0.08 | 0.63 ± 0.05 | 0.62 ± 0.05 | 0.62 ± 0.06 |
| spots | same NCA, backprop | 2/3 | 0.38 ± 0.18 | 0.37 ± 0.20 | 0.51 ± 0.18 | 0.49 ± 0.20 | 0.44 ± 0.11 |
| spots | same NCA, backprop with collapse recovery | 1/3 | 0.39 ± 0.22 | 0.39 ± 0.23 | 0.57 ± 0.17 | 0.57 ± 0.20 | 0.49 ± 0.11 |
| stripes | Gray-Scott | | – | – | 0.89 | 0.94 | 0.78 |
| stripes | Gray-Scott, binarised | | – | – | 0.78 | 0.78 | 0.78 |
| stripes | NCA, first rules | 5/5 | 0.40 ± 0.04 | 0.40 ± 0.04 | 0.70 ± 0.02 | 0.69 ± 0.02 | 0.68 ± 0.02 |
| stripes | **NCA, new rules** | 5/5 | 0.50 ± 0.03 | 0.50 ± 0.03 | 0.74 ± 0.01 | 0.74 ± 0.01 | 0.72 ± 0.01 |
| labyrinth | Gray-Scott | | – | – | 0.81 | 0.86 | 0.72 |
| labyrinth | Gray-Scott, binarised | | – | – | 0.72 | 0.71 | 0.72 |
| labyrinth | NCA, first rules | 5/5 | 0.38 ± 0.04 | 0.37 ± 0.04 | 0.59 ± 0.03 | 0.58 ± 0.03 | 0.58 ± 0.03 |
| labyrinth | **NCA, new rules** | 5/5 | 0.51 ± 0.06 | 0.50 ± 0.06 | 0.65 ± 0.02 | 0.64 ± 0.02 | 0.63 ± 0.02 |

- All three targets improve under both versions, so the gain is not a change of metric (permutation
  test over seeds: spots p = 0.04, stripes p = 0.008, labyrinth p = 0.02; with five seeds per group the
  smallest possible p is 0.008).
- Per seed (v3): spots 0.57, 0.38, 0.57, 0.56, 0.56; stripes 0.51, 0.50, 0.49, 0.46, 0.53; labyrinth 0.54, 0.51,
  0.53, 0.54, 0.40. Spot seed 1 and labyrinth seed 4 stayed near the level of the first round.
- Fitness (which includes persistence) rises more than the snapshot score: 0.10–0.13 against 0.04–0.08.

![before and after](results/figures/before_after.png)

*Median seed of each group, not the best one.*

Fitness values are not comparable across targets (different terms). Training curves:
[first rules](results/figures/fitness_curves.png), [new rules](results/figures/fitness_curves_b600.png).

Emergence from noise (NCA left, classical model right; new rules, best seed of each target; for the flag that is seed 4,
the only one whose bands last, see §3.6):

<table>
<tr>
<td align="center"><img src="results/m5_compare_b600/emergence_spots.gif" width="400" alt="Spots emerging from noise"><br>spots</td>
<td align="center"><img src="results/m5_compare_b600/emergence_stripes.gif" width="400" alt="Stripes emerging from noise"><br>stripes</td>
</tr>
<tr>
<td align="center"><img src="results/m5_compare_b600/emergence_labyrinth.gif" width="400" alt="Labyrinth emerging from noise"><br>labyrinth</td>
<td align="center"><img src="results/m5_compare_flag_v3/emergence_flag.gif" width="400" alt="French flag forming from noise"><br>flag</td>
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

| target | model | #params | score (L=64) | wavelength (px) | spectrum similarity | persistence (8T) | erased window at 1T | t80 (T) | noise σ=1 recovered | bigger grid |
|---|---|---|---|---|---|---|---|---|---|---|
| spots | Gray-Scott | 4 | 0.90 | 11.5 | 1 (ref) | 0.91 | 1.01 | 0.25 | 0.90 | 0.92 (256²) |
| spots | Gray-Scott, binarised | 4 | 0.75 | 11.4 | 0.70 | 0.76 | 1.01 | 0.25 | 0.75 | 0.76 (256²) |
| spots | NCA, first rules | 656 | 0.55 ± 0.03 | 12.0 ± 0.3 | 0.42 ± 0.05 | 0.60 ± 0.03 | 1.00 ± 0.14 | 0.25 | 0.58 ± 0.03 | 0.58 ± 0.04 (256²) |
| spots | **NCA, new rules** | 656 | 0.63 ± 0.05 | 11.1 ± 0.5 | 0.51 ± 0.06 | 0.63 ± 0.09 | 0.99 ± 0.07 | 0.25 | 0.62 ± 0.08 | 0.62 ± 0.11 (256²) |
| stripes | Gray-Scott | 5 | 0.89 | 11.5 | 1 (ref) | 0.92 | 1.00 | 0.25 | 0.91 | 0.92 (256²) |
| stripes | Gray-Scott, binarised | 5 | 0.78 | 11.5 | 0.71 | 0.80 | 1.00 | 0.25 | 0.80 | 0.81 (256²) |
| stripes | NCA, first rules | 656 | 0.70 ± 0.02 | 11.6 ± 0.6 | 0.54 ± 0.04 | 0.76 ± 0.02 | 1.00 ± 0.01 | 0.25 | 0.73 ± 0.01 | 0.73 ± 0.01 (256²) |
| stripes | **NCA, new rules** | 656 | 0.74 ± 0.01 | 11.5 ± 0.3 | 0.63 ± 0.02 | 0.78 ± 0.01 | 1.00 ± 0.01 | 0.25 | 0.76 ± 0.01 | 0.76 ± 0.01 (256²) |
| labyrinth | Gray-Scott | 4 | 0.81 | 11.8 | 1 (ref) | 0.79 | 0.99 | 0.25 | 0.81 | 0.86 (256²) |
| labyrinth | Gray-Scott, binarised | 4 | 0.72 | 11.9 | 0.71 | 0.70 | 0.99 | 0.25 | 0.72 | 0.75 (256²) |
| labyrinth | NCA, first rules | 656 | 0.59 ± 0.03 | 12.0 ± 0.6 | 0.53 ± 0.04 | 0.57 ± 0.14 | 0.97 ± 0.06 | 0.25 | 0.61 ± 0.04 | 0.63 ± 0.03 (256²) |
| labyrinth | **NCA, new rules** | 656 | 0.65 ± 0.02 | 11.6 ± 0.6 | 0.61 ± 0.01 | 0.65 ± 0.04 | 0.98 ± 0.05 | 0.25 | 0.65 ± 0.02 | 0.68 ± 0.02 (256²) |
| flag | Wolpert | 4 | 1.00 | – | – | 1.00 | 1.00 | 0.25 | 1.00 | 0.63 (W=128) |
| flag | NCA, first rules | 656 | 0.64 ± 0.04 | – | – | 0.66 ± 0.02 | 0.53 ± 0.17 | never (4/5) | 0.66 ± 0.03 | 0.51 ± 0.05 (W=128) |
| flag | **NCA, new rules** | 656 | 0.80 ± 0.13 | – | – | 0.55 ± 0.26 | 0.42 ± 0.29 | never (4/5) | 0.77 ± 0.14 | 0.59 ± 0.03 (W=128) |

How to read the columns (full protocol in [docs/method.md](docs/method.md) §4):

- **T (formation time):** each model's own formation time, 256–384 NCA updates or 6000
  Gray-Scott Euler steps. All times are in units of T because the two models have
  unrelated time scales.
- **score:** the v2 snapshot score (fitness without the persistence term) after T.
- **binarised:** the same Gray-Scott runs thresholded at 0.5 before every measurement.
- **erased window:** the central 50 % × 50 % square is reset to the rest state. The
  number is the damaged window's activity relative to the intact tissue (fill and
  contrast ratio, 1 = healed).
- **t80:** the first sampled time with ≥ 80 % recovery.
- **noise σ=1:** one-shot Gaussian noise of one channel standard deviation, then T steps
  of relaxation.
- **bigger grid:** the same rule on a 256² torus (flag: width 128) with no retraining.

<a id="static-image-control"></a>
**Static image control** (`experiments/m11_static.py`, 96 × 96, all seeds in
[the table](results/m11_static/table.md)). Bands: range over the five new rules.

| | static image | new rules | Gray-Scott, binarised |
|---|---|---|---|
| score v2, spots / stripes / labyrinth | 0.62 / 0.78 / 0.71 | 0.53–0.66 / 0.72–0.75 / 0.62–0.67 | 0.75 / 0.80 / 0.73 |
| spots: aspect ratio | 2.03 | **1.64–1.73** | 1.08 |
| spots: area CV | 0.59 | 0.44–0.67 | 0.07 |
| spots: nearest-neighbour distance CV | 0.09 | 0.11–0.16 | 0.04 |
| stripes / labyrinth: width CV | 0.06 / 0.19 | 0.15–0.20 / 0.19–0.25 | 0.08 / 0.06 |
| power in the spectral peak, three targets | 0.57 / 0.75 / 0.66 | 0.24–0.44 / 0.54–0.58 / 0.35–0.42 | 0.64 / 0.75 / 0.61 |

The static image is band-pass filtered at the target wavelength, so its lead on spectral peak power is partly built in. The
control shows that the score is weak; it does not show that the rules are bad.

What the comparison shows:

- **Similarity.** The evolved patterns have the right wavelength (new rules 11.1 / 11.5 / 11.6 px, target
  11.5) but a broader spectrum: power leaks to neighbouring wavenumbers
  ([spectra](results/m5_compare_b600/spectra.png)). Gray-Scott makes near-perfect hexagonal spots. The NCA
  makes spots of irregular size, some elongated into short worms. Spectrum similarity rose from
  0.42 / 0.54 / 0.53 to 0.51 / 0.63 / 0.61. Binarised Gray-Scott reaches only 0.70–0.71 on this measure, so
  about 0.7 is the practical ceiling for black-and-white pigment.
- **How much of the gap was the metric?** Against smooth Gray-Scott the first rules were 0.35 / 0.20 / 0.23
  behind (spots / stripes / labyrinth). Against binarised Gray-Scott they were 0.20 / 0.08 / 0.13 behind, and
  the new rules are 0.12 / 0.04 / 0.07 behind. The rest of the gap is real.
- **Robustness.** The t80 column cannot separate the models: 0.25 T is the first sampled time. Finer sampling shows
  that they are comparable or slower, depending on the pattern and the metric (`experiments/m12_checks.py`). Strong noise does not destroy them, and they
  keep their statistics on grids 16× larger in area. The patterns are local, translation-invariant
  mechanisms, not memorised layouts. One exception: the weak new spot rule (seed 1) drops from 0.53 to 0.43
  on the 256² grid. In the regeneration GIFs (96² grid, 48-px hole) Gray-Scott fills the hole from its edges, while the
  evolved rules first flash with speckle everywhere in it and then form the pattern again.
- **Persistence.** NCA patterns keep changing slowly. Persistence at 8T is 0.63–0.78 for the new rules
  (first rules 0.57–0.76) vs 0.79–0.92 for Gray-Scott and 0.70–0.80 for its binarised version. For spots the
  change between rounds (0.60 ± 0.03 to 0.63 ± 0.09) is within the seed-to-seed spread.
- **Flag (first rules; the second attempt is in §3.6).** Wolpert's model is perfect by construction on the training width. But its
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

Each rule was probed four ways (first rules: [summary](results/m6_interpret/summary.md), new rules:
[summary](results/m6_interpret_b600/summary.md)). The text describes the first rules; what changed is at the end
of this section.
The same pipelines were first checked on Gray-Scott, where they recover the exact
equations (4 terms per species, RD R² ≥ 0.96).

**1. Function classes.** Small MLPs were fitted to (state, perception) → update samples
from real rollouts, each restricted to one class:

- **R**: reaction only, `g(s)`;
- **RD**: reaction plus linear diffusion, `g(s) + D·∇²s`;
- **RDnl**: reaction nonlinear in the Laplacian, `g(s, ∇²s)`;
- **ISO**: adds rotation-invariant gradient products;
- **FULL**: `g(s, ∇²s, ∇s)`.

![function classes](results/m6_interpret_b600/function_classes.png)

*New rules; the [same plot for the first rules](results/m6_interpret/function_classes.png).*

| held-out R² of the pigment update | R | RD | RDnl | ISO | FULL |
|---|---|---|---|---|---|
| Gray-Scott (3 presets, u and v) | 0.59–0.80 | **0.96–0.995** | ≈1 | ≈1 | ≈1 |
| spots NCA, first rules | 0.18–0.50 | 0.41–0.70 | 0.74–0.86 | 0.70–0.83 | 0.99–1.00 |
| spots NCA, new rules | 0.27–0.54 | 0.59–0.80 | 0.78–0.93 | 0.78–0.92 | 1.00 |
| stripes NCA, first rules | 0.14–0.32 | 0.46–0.64 | 0.68–0.79 | 0.68–0.82 | 0.99–1.00 |
| stripes NCA, new rules | 0.12–0.37 | 0.49–0.76 | 0.61–0.90 | 0.65–0.91 | 0.99–1.00 |
| labyrinth NCA, first rules | 0.34–0.41 | 0.57–0.66 | 0.78–0.85 | 0.75–0.85 | 1.00 |
| labyrinth NCA, new rules | 0.21–0.35 | 0.53–0.74 | 0.75–0.87 | 0.78–0.85 | 0.99–1.00 |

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

**3. Not a Turing instability (first rules).** In Turing's mechanism the uniform state is stable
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
still forms its pattern. Its fitness is within 0.10 of the value at the trained amplitude
(0.1), across amplitudes 0 to 1. The stochastic update
mask alone breaks the symmetry. Gray-Scott forms nothing from small uniform noise (score
0.00 at a ≤ 0.01) and needs its seeded squares.

Further measurements:

- **Effective dimensionality:** the participation ratio of the 8 channels is 2.3–5.3.
- **Sparse polynomial regression:** a sparse cubic polynomial in all 8 channels and
  their Laplacians needs 73–106 terms for R² 0.42–0.70. No compact closed form was found.
  The one term every rule shares is a positive self-diffusion of the pigment
  (+0.16 to +0.47 · ∇²s₀).

**What changed in the new rules.** The picture is the same, with these differences:

- **Function classes:** reaction plus linear diffusion explains more of the update (0.49–0.80, first rules
  0.41–0.70), still far from Gray-Scott's 0.96+.
- **Filter ablation:** removing the Laplacian still destroys all 15 rules (≤ 0.04). Without gradients all five
  stripe rules still fail (≤ 0.06), but only one spot rule does (seed 1, 0.39 → 0.19; first rules 3/5), and one
  labyrinth rule is halved (seed 4, 0.41 → 0.24). Those are the two weak seeds.
- **Turing's criterion:** 9 rules are unstable without coupling, like all first rules. Four have no uniform
  steady state inside the state range, so linear theory does not apply (checked for spots with 1,000 Newton
  starts). Two meet the formal criterion, stable alone and unstable with coupling (spots seed 2, labyrinth
  seed 3). Linear theory still fails to give the wavelength: 1.4–2.6 px predicted in all 11 rules with a
  steady state, 10.6–12.8 px observed.
- **Symmetry breaking:** all 15 still form their pattern from an exactly uniform start.

**Flag rules (first round; the new ones behave the same, §3.6).** The same picture holds as for the first pattern
rules, with one difference:

- **Inputs:** removing either the gradients or the Laplacian destroys all five flags
  (fitness ≤ 0.12). Moving a front toward or away from an edge needs a direction.
- **Dimensionality:** the flag rules are the lowest-dimensional, with 1.7–2.9 effective
  channels.
- **Function classes:** RD R² is 0.58–0.72 and RDnl R² 0.76–0.88.
- **Noise sensitivity:** two seeds depend on the initial noise. Seed 1 needs noise of
  amplitude ≥ 0.1 (fitness 0.17 from a zero start), and seed 2 fails at amplitude 1
  (0.09). The pattern-target rules are much less sensitive (see point 4).


### 3.4 Do different seeds converge to the same mechanism?

**Partly: the same family, different implementations.** All 15 pattern rules of the first round share
these features (in the second round the third holds for 9 of 15 rules, see above; the others hold for all):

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

### 3.5 Is the limit the network or the search?

The first rules were still improving when their budget ran out. A second round therefore changed the
budget, the fitness and the optimiser, and the same network was also trained by gradient descent.

**Fitness v3** drops the bimodality term (§2). Every Gray-Scott preset still ranks first on its own target,
smooth and binarised, and pixel noise scores 0.03–0.06
([table](results/m9_fair_baseline/table.md)).

**Pilot** (spots, two seeds that are not used again). The rule for choosing was written down before the
runs: highest mean of v2 and v3 fitness on 32 validation initial conditions, used neither for training, nor
for selecting a run's best rule, nor for testing.

| setup (64 × 600) | seed 100 | seed 101 | mean of v2 and v3 |
|---|---|---|---|
| OpenAI-ES, v3 | 0.37 | 0.56 | **0.469** |
| CMA-ES, v2 | 0.43 | 0.49 | 0.460 |
| CMA-ES, v3 | 0.43 | 0.46 | 0.447 |

OpenAI-ES won by 0.009, far less than the difference between its own two seeds. This is a choice, not
evidence that it is better. Fitness v3 alone did not help CMA-ES.

**Budget.** The final runs (5 new seeds per target) show where the gain came from. Best-so-far fitness on
the selection initial conditions:

| | first rules, 12,800 evaluations | new setup, 12,800 | new setup, 38,400 |
|---|---|---|---|
| spots | 0.40 | 0.45 | 0.53 |
| stripes | 0.42 | 0.49 | 0.52 |
| labyrinth | 0.39 | 0.47 | 0.52 |

![budget](results/m9_budget/budget_curves.png)

The larger budget explains most of the gain for spots, the new setup most of it for stripes and
labyrinths. "Setup" is optimiser, population and fitness together; this experiment does not separate them.
The curves are nearly flat after about 25,000 evaluations, so more of the same search would add little.

**The same network trained by backprop.** The 656 parameters were trained by gradient descent through the whole
rollout on a differentiable version of fitness v3 (Adam, 3,000 steps, 3 seeds;
[docs/method.md](docs/method.md) §2b), and scored with the original fitness. In the plain run seeds 0 and 2
collapsed within the first 700 steps, into states with almost no usable gradient, and improved little afterwards. A second run with the same seeds therefore goes back to the
best rule after a collapse and halves the learning rate. Both are reported:

| spots | per seed (v3) | test fitness, v3 | pattern score, v2 | score, v2, binarised | makes spots |
|---|---|---|---|---|---|
| evolved, new rules | 0.57, 0.38, 0.57, 0.56, 0.56 | 0.53 ± 0.08 | 0.63 ± 0.05 | 0.62 ± 0.06 | 5/5 |
| backprop | 0.31, 0.60, 0.21 | 0.37 ± 0.20 | 0.51 ± 0.18 | 0.44 ± 0.11 | 2/3 |
| backprop, collapse recovery | 0.35, 0.64, 0.18 | 0.39 ± 0.23 | 0.57 ± 0.17 | 0.49 ± 0.11 | 1/3 |

- **The network can score higher than evolution found:** 0.64 against 0.57. So 0.57 is not a hard limit of the
  architecture for the fitness that was optimised, which looks at T and T + 128 steps only.
- **That gain comes mostly from smooth pigment.** The best gradient-trained rule draws soft spots mixed with worms
  ([image](results/runs/backprop_spots_recover/seed1/final.png)). Thresholded at 0.5 it scores 0.62, the best evolved
  rule 0.66. All evolved rules make almost black-and-white pigment
  (bimodality ≥ 0.96, against 0.74 here).
- **Gradient training was less reliable.** In each run one seed of three reached the level of the evolved rules. The
  others collapsed or stalled, and seed 0 of the plain run had infinite gradients from step 1,600 on.
- **Its good rules do not last.** Left running, the best rule turns into a pixel checkerboard (score 0.77 at 1 T, 0.07
  at 4 T, 0.01 at 8 T) and the best rule of the plain run turns into stripes (0.71 → 0.46 at 16 T). Four of the five new
  evolved rules keep their score for 16 T (0.64–0.66 → 0.66–0.68); the weak seed 1 moves between 0.38 and 0.53. Both
  methods saw the same time window in training. Why evolution finds the lasting rules was not tested.
- **What this does not show:** three seeds, one learning rate and one target are too few to rank the two methods in
  general.

![long run](results/m10_long_run/long_run.png)

*The two best gradient-trained rules and a new evolved rule, left running (`experiments/m10_long_run.py`).*

### 3.6 The French flag, second attempt

In the first round two bands already scored 0.65, a local optimum that four of five seeds fell into. Fitness v3 multiplies the
flag score by `min(1, smallest class fraction / 0.25)`. The gate is faded in over the first half of the run, and every
seed starts from its own first-round rule (CMA-ES, 64 × 600, so 12,800 + 38,400 evaluations in total). Noise and uniform
tissue still score about 0. Two pilot seeds (1 and 2) were run first; both made a third band, so the other three
followed.

| seed | test fitness, v3 | three clean bands after 1 T | 2 T | 4 T | 8 T | 4 T after erasing the middle third |
|---|---|---|---|---|---|---|
| 0 | 0.30 | 0 % | 0 % | 0 % | 0 % | 0 % |
| 1 | 0.51 | 69 % | 44 % | 0 % | 0 % | 0 % |
| 2 | 0.64 | 100 % | 88 % | 75 % | 0 % | 25 % |
| 3 | 0.34 | 0 % | 6 % | 0 % | 0 % | 0 % |
| 4 | 0.70 | 100 % | 100 % | 100 % | **100 %** | **100 %** |

*Share of 16 unseen starts (`experiments/m9_flag_bands.py`). First rules: 0 % everywhere. "Three clean bands" means exactly
three contiguous bands of three different colours, each at least 10 % of the width.*

![new flag rules](results/runs/flag_v3/seeds.png)

- **Better:** 3/5 seeds make three clean bands on most test starts (first round 0/5). Gated fitness 0.04 ± 0.04 →
  0.50 ± 0.17 (p = 0.008), v2 snapshot score 0.64 ± 0.04 → 0.81 ± 0.13 (p = 0.04).
- **Not better:** the v2 fitness, which includes persistence, stays at 0.50 → 0.52 (p = 0.83), because most of the
  new flags do not last. Seed 1 loses its third band within 4 T, seed 2 within 8 T. Seed 0 has a ragged third band
  and seed 3 makes diagonal red-white stripes.
- **One robust flag:** seed 4 keeps its bands for all 8 T and regrows the erased middle third in the right place
  ([animation](results/m5_compare_flag_v3/regeneration_flag.gif)). The other four do not. It was not selected for this:
  the fitness contains no damage and no long runs.
- **Scale:** on a tissue twice as wide the bands do not rescale (0.59, first rules 0.51, Wolpert 0.63).
- **Mechanism:** as in the first round, removing the gradients or the Laplacian breaks all five flags (fitness ≤ 0.19).
  None of the measurements explains why only seed 4 heals.

## 4. Ablations (first round: spots, 5 seeds each, same budget of 12,800 rule evaluations)

![ablations](results/m7_ablations/ablations.png)

| change from the default | test fitness | per seed | seeds that make spots |
|---|---|---|---|
| **default** (C = 8, 3×3, fire rate 0.5, CMA-ES, pop 32 × 400) | 0.40 ± 0.04 | 0.41, 0.38, 0.45, 0.40, 0.34 | 5/5 |
| C = 4 channels (336 params) | 0.32 ± 0.07 | 0.26, 0.35, 0.26, 0.43, 0.28 | 3/5 (2 make stripes) |
| C = 16 channels (1,296 params) | 0.39 ± 0.04 | 0.35, 0.41, 0.45, 0.40, 0.36 | 5/5 |
| 5×5 perception | 0.33 ± 0.13 | 0.24, 0.47, 0.25, 0.22, 0.48 | 2/5 (3 make stripes) |
| synchronous updates (fire rate 1) | 0.27 ± 0.02 | 0.23, 0.28, 0.29, 0.27, 0.28 | **0/5** (all make stripes) |
| OpenAI-ES (σ 0.05, Adam lr 0.03) | 0.42 ± 0.10 | 0.50, 0.31, 0.48, 0.49, 0.31 | 5/5 |
| GA (truncation + elitism) | 0.34 ± 0.02 | 0.33, 0.34, 0.37, 0.35, 0.33 | 5/5 |
| pop 16 × 800 generations | 0.29 ± 0.07 | 0.36, 0.31, 0.22, 0.35, 0.21 | 5/5 |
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
  generations (pop 16 × 800: 0.29 ± 0.07). The landscape rewards exploration more than
  long refinement.


## 5. Limitations

- **The French flag is only partly solved.** 3/5 seeds make three clean bands in the second round, and only one of them
  keeps them and regrows them after damage (§3.6).
- **Fitness repairs.** The labyrinth fitness was repaired once (v1: 3/5 seeds made
  stripes, kept in `results/runs/labyrinth_v1`). The flag fitness was repaired after two
  exploits: v1's salt-and-pepper noise is kept in `results/runs/flag_v1`, and the
  purity-gated version is documented in DECISIONS.md. The second round changed both again (v3, §2).
- **The fitness defines the task.** Every target needed at least one round of fitness
  repair after evolution exploited a loophole (pixel noise, stripes-as-labyrinth,
  salt-and-pepper flags, uniform tissue). The final definitions were fixed after
  inspecting failures, never per seed. Still, they were designed by looking at what
  evolution produced, and a new target would need the same iteration.
- **The second round changed several things at once.** Optimiser, population, budget and fitness version differ from the
  first round, and the setup was picked from a two-seed pilot by a small margin. The gain is measured; its split between
  these causes is only partly known (§3.5).
- **Some seeds still fail.** One of five seeds stays near the first-round level for spots and for labyrinths, and more
  generations do not free it.
- **Fitness and looks can disagree.** The highest spot fitness of the project belongs to a gradient-trained rule that
  mixes spots and worms and breaks down after 2–4 formation times. The fitness sees only T and T + 128 steps and
  rewards smooth pigment, so binarised scores and long runs are reported next to it.
- **Scores are not perceptual similarity.** A score of 0.55 vs 0.90 means "further from
  the statistics of an ideal GS pattern", not "looks 40 % worse". The hero figure is the
  better judge.
- **Comparisons are per formation time.** NCA and GS time scales are unrelated (1 NCA
  update vs 6000 Euler steps per T), so speed comparisons are made in units of each
  model's own T. Per-step noise is therefore not compared across models (DECISIONS.md, M5).
- **One GPU, one machine.** Runs are seeded and use deterministic GPU algorithms. Re-measuring all 40 main rules gave
  the stored test fitness to five decimals for 39 of them; one flag rule differs by 0.003, for a reason that was not
  found. Other GPUs may differ more.
- **Small backprop baseline.** Three seeds, one target, one learning rate. It shows what the network can reach, not
  which method is better in general.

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
  *form* a pattern from noise also re-form it after damage, because an erased area is just empty
  tissue to them, and they form their pattern from empty tissue.
  The same is not true for the flag: a pattern that depends on global position needs a
  mechanism that stores position. 8 of the 10 evolved flag rules (both rounds) have none.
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
.venv\Scripts\python experiments\m8_demo_preview.py               # animated preview at the top of this page
```

- **Single seed or overrides:**
  `--seeds 0 --set evo.generations=100 nca.channels=16 --name my_run`.
- **Larger budget:** `configs/<target>_large.yaml` (population 64 × 1000 generations,
  8 initial conditions per evaluation, ≈10× the small config).
- **Re-runs:** finished seeds are skipped, and an interrupted run continues from its last checkpoint
  (every 25 generations) with the same result as an uninterrupted one.
- **Determinism:** every run is seeded (`evo.seed`, initial conditions from fixed
  generators), so a rerun on the same machine reproduces the numbers
  (one small exception is described in §5).

**Interactive demo.** Live at [lawl1et-1.github.io/morphogen](https://lawl1et-1.github.io/morphogen/),
or download [demo/index.html](demo/index.html) and open it locally in a browser (no server needed). GitHub shows
that file as source code and never runs its JavaScript; GitHub Pages serves it through
`.github/workflows/pages.yml`. It runs the evolved rules and Gray-Scott side by side in JavaScript. You can paint
damage with the mouse and change noise, fire rate and speed. Below the canvases the page gives a short method summary and the key
results table. EN | FR and Light | Dark toggles sit in the top-right corner (defaults: English,
light); a choice the visitor makes is remembered in the browser's localStorage.

## 8. Future work

- **Flag:** a fitness term for boundary *position* across damaged and undamaged runs, which would select directly for
  the healing that only one of five seeds shows now, and an analysis of what that seed does differently.
- **Regularity:** adding a regularity term (peak sharpness of the spectrum) and checking
  whether more regular spots need more channels or a different perception.
- **Hybrid search:** gradient descent started from evolved rules, with longer rollouts in the loss so that the
  result has to last.
- **Symbolic distillation:** fitting a small closed-form RD-like model to an evolved rule
  and checking whether it still makes the pattern.
- **Other patterns:** FitzHugh–Nagumo (travelling waves, spirals) as an extra baseline,
  and targets defined by moving rather than static statistics.

## Repository layout

```
configs/        YAML configs (default + per target, *_large, baselines)
morphogen/      nca.py, evolution.py (CMA-ES / OpenAI-ES / GA), fitness.py, tasks.py,
                baselines.py (Gray-Scott, Wolpert), analysis.py (M5 tests),
                interpret.py (M6), softfit.py (differentiable fitness), runs.py, viz.py, utils.py
experiments/    m1_baselines, evolve, m5_compare, m6_interpret, m7_ablations, m8_*,
                m9_* (fair baseline, budget, before/after, flag bands), m10_* (backprop, long runs)
tests/          pytest: grid update & locality, fitness metrics, Gray-Scott sanity, ...
docs/           method.md, fitness.md
results/        runs/<target>/seed<k>/ (rule best.npz, config, log, history, final.png;
                emergence.gif is regenerated by the scripts and not versioned),
                <target>_b600 = new rules, flag_v3, pilot_*, backprop_spots(_recover);
                m1_baselines, m5_compare, m6_interpret, m7_ablations, m9_*, figures
demo/           index.html (self-contained interactive demo)
PLAN.md, PROGRESS.md, DECISIONS.md, FINAL_SUMMARY.md
```

## License

MIT, see [LICENSE](LICENSE).
