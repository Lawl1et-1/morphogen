# Fitness definitions

Code: `morphogen/fitness.py` (statistics and scores) and `morphogen/tasks.py` (rollouts).
**No term compares a pattern to a target image pixel by pixel.** All terms are functions of
summary statistics, so they don't care where a spot or stripe sits, and a rule is free to
put its pattern anywhere.

## 1. Rollout protocol (all targets)

For each individual (rule parameters θ) and each of `n_init` random initial conditions
(state ~ N(0, 0.1²) in every channel, i.e. "small noise", no seed structure):

1. run T = `task.steps` updates → snapshot s₁;
2. run `task.extra_steps` more updates → snapshot s₂;
3. fitness of the rollout:

```
f = ½ (score(s₁) + score(s₂)) · (0.4 + 0.6 · stability(s₁, s₂)) · alive(s₂)
```

The fitness of an individual is the mean of f over its `n_init` initial conditions. All
individuals of a generation share the same initial conditions (common random numbers), and
every generation draws new ones, so selection favours rules that work from *any* small noise.

- `stability = clip(1 − mean|x₂ − x₁| / 0.3, 0, 1)` on the visible image (for the flag:
  `1 − (fraction of cells whose label changed)/0.3`). A pattern must persist, not just pass
  through the right statistics at time T.
- `alive = 1[all finite] · (1 − fraction of state entries pinned at the clamp ±5)`.
  States are clamped to [−5, 5] for numerical safety; rules that run into the clamp
  (blow-up) are penalised in proportion.
- Default T = 128, extra = 128 (pattern targets); T = 256, extra = 128 (flag; v1 used 160 + 96).

## 2. Pattern targets (spots, stripes, labyrinth)

Visible image `x = clip(s[channel 0], 0, 1)`, binary image `b = x > 0.5`, grid L × L
(L = 64 in training), target wavelength λ* = 11.5 px (the measured wavelength of the
Gray-Scott presets, so NCA and Gray-Scott patterns are comparable), k* = L / λ*.

### Statistics
| Symbol | Definition |
|---|---|
| P(k) | `|FFT2(x − mean x)|²` |
| S_w(λ*) | spectral band score: `Σ_k G_w(k) P(k) / Σ_k P(k)`, with `G_w(k) = exp(−ln²(|k|/k*) / 2w²)`, DC excluded |
| spec | `½ S_0.25 + ½ S_0.6` (narrow band = precision, wide band = shaping signal far from the target) |
| A | orientation anisotropy `|Σ G P e^{2iθ}| / Σ G P` (θ = wave-vector angle, G with w = 0.35). 0 = isotropic, 1 = parallel stripes |
| χ | Euler characteristic of b (8-connectivity, periodic), by 2×2 quad counting |
| e | Euler density `χ / N*`, `N* = L² / (2/√3 · λ*²)` = number of spots of a hexagonal lattice with row spacing λ*. Spots → e ≈ 1, holes → e ≈ −1, stripes/labyrinths → e ≈ 0 |
| fill | mean(b) |
| bimodality | mean(|2x − 1|) (1 = pure black/white) |
| gate | `clip(std(x) / 0.3, 0, 1)` (a flat image scores 0) |

### Terms (each in [0, 1])
| Target | orientation term | topology term `topo` | fill term |
|---|---|---|---|
| spots | iso = 1 − A | N(e; μ=1, σ=0.35) | window(fill; 0.08–0.45) |
| stripes | aniso = A | N(e; μ=0, σ=0.25) | window(fill; 0.3–0.7) |
| labyrinth | iso = 1 − A | N(e; μ=0, σ=0.25) | window(fill; 0.3–0.7) |

`N(v; μ, σ) = exp(−(v − μ)² / 2σ²)`; `window(v; lo–hi) = exp(−(d / 0.1)²)` with d the distance
outside [lo, hi].

### Snapshot score
```
shape = Σ_k w_k term_k
score = gate · spec · (0.3 + 0.7 · shape)
```
| weights | orientation | topo | fill | bimodality |
|---|---|---|---|---|
| spots | 0.25 | 0.40 | 0.15 | 0.20 |
| stripes | 0.45 | 0.20 | 0.15 | 0.20 |
| labyrinth | 0.30 | 0.35 | 0.15 | 0.20 |

For the labyrinth the score is further multiplied by an isotropy gate,
`window(A; 0–0.4)` with fall-off width 0.25 (v2). In v1 isotropy was only the additive
0.30-weight term above, and 3 of 5 seeds converged to oriented stripes (A ≈ 0.85) that
lost little score for it (DECISIONS.md, M4). GS labyrinths have A = 0.17–0.31 and are
unaffected; oriented stripes keep about 4 % of their score.

The spectrum multiplies everything else. In a first version it was one additive term
among five, and evolution found high-contrast pixel noise that collected the isotropy,
fill and bimodality terms (score ≈ 0.3) with no spatial structure (DECISIONS.md, M2).

### Version 3: no bimodality term
Everything above is **v2**, the fitness of the first runs. **v3** drops bimodality and divides
the other weights by 0.8:

| weights (v3) | orientation | topo | fill |
|---|---|---|---|
| spots | 0.3125 | 0.50 | 0.1875 |
| stripes | 0.5625 | 0.25 | 0.1875 |
| labyrinth | 0.375 | 0.4375 | 0.1875 |

Why: bimodality rewards a pure black/white image, while the sharp edges of such an image put
power in the harmonics of k*, which `spec` counts as power in the wrong place. The two terms
pull against each other. Effect on the baseline (`experiments/m9_fair_baseline.py`, 16 samples,
mean score on the preset's own target):

| target | GS smooth, v2 | GS binarised, v2 | GS smooth, v3 | GS binarised, v3 |
|---|---|---|---|---|
| spots | 0.90 | 0.75 | 0.94 | 0.75 |
| stripes | 0.89 | 0.78 | 0.94 | 0.78 |
| labyrinth | 0.81 | 0.72 | 0.86 | 0.71 |

Under v3, smooth and binarised presets still rank first on their own target, and pixel noise
scores 0.03–0.06. Because v3 raises the score of smooth patterns by itself, rules are always
compared under both versions (`experiments/m9_before_after.py`). A run stores its version in
`task.fitness_version` (missing = 2).

### Sanity check on the classical patterns
Gray-Scott presets (M1, L = 64, mean of 8 runs) scored with each target's snapshot score:

| GS preset → scored as | spots | stripes | labyrinth |
|---|---|---|---|
| spots | **0.90** | 0.46 | 0.66 |
| stripes (anisotropic) | 0.44 | **0.88** | 0.01 |
| labyrinth | 0.55 | 0.64 | **0.78** |

(numbers regenerated by `experiments/m1_baselines.py`, see `results/m1_baselines/metrics.json`).

## 3. French flag (gradient + boundaries)

Grid H × W = 32 × 64, periodic along y, zero padding along x. Channel 7 is a fixed
"organiser": 1 on the left column, 0 elsewhere, never updated (the NCA analogue of the
morphogen source in Wolpert's model). The cell type is `label = argmax(s[0], s[1], s[2])`.

Only column statistics are used. Inside the fitness the class map is soft,
`p_k = softmax(s[0..2] / 0.5)` (argmax labels make the score piecewise constant, see
DECISIONS.md M4); reported images and the persistence term use the hard argmax.

| Term | Definition |
|---|---|
| col(x) | class fractions of column x, averaged along y (a K-vector per column) |
| posinfo | mutual information between class and column, `[H(mean_x col) − mean_x H(col(x))] / ln 3`. 0 for a uniform tissue and for x-independent noise, 1 for three pure equal bands |
| profile | `1 − mean_x TV(col(x), ideal(x))`, ideal = three equal contiguous bands, maximised over the 6 orderings of the classes |

```
score = sqrt(posinfo · profile)                  (v2)
```

Reference values (hard labels, 32 × 64): perfect flag 1.00, flag shifted by 10 columns
0.80, two equal bands 0.65, many thin bands 0.61, salt-and-pepper noise of two classes
0.08, a single uniform class 0.00. Any assignment of the three labels to the three bands is
accepted (the target is "three bands", not a particular colour order). The Wolpert
baseline scores 1.00.

**Version 3: class-fraction gate.** Two bands score 0.65 under v2, a comfortable local optimum.
v3 multiplies the v2 score by `min(1, f_min / 0.25)`, where f_min is the smallest class fraction
of the whole tissue. Two bands then score ≈ 0, noise and uniform tissue still score ≈ 0, and a
perfect flag (f_min = 1/3) keeps 1.00. During training the gate fades in:
`score = v2 · (1 − λ + λ · gate)` with λ growing linearly from 0 to 1 over the first half of
the run, which starts from a two-band rule. Checkpoint selection and testing use λ = 1.

**History.** v1 was `0.3 · purity + 0.3 · coverage + 0.4 · band` (purity = mean majority
fraction per column, coverage = label entropy, band = run-length test on the column
majority). Evolution exploited it with static salt-and-pepper noise (0.47, no bands). A
purity-gated version then converged to a single uniform class. Both failures are kept in
`results/runs/flag_v1/` and DECISIONS.md.

## 4. Reported metrics beyond fitness

Evaluation (M5) also reports: dominant wavelength, number of periodic connected
components, largest-component fraction, test fitness on 16 held-out initial conditions,
recovery after damage, persistence over 1000+ steps, behaviour on larger grids, and
behaviour under per-step state noise.
