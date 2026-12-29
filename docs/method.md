# Method

## 1. Model: a neural cellular automaton (NCA)

A grid of H × W cells, each with a state vector s ∈ ℝ^C (C = 8 by default). At every step
each cell:

1. **perceives** its 3 × 3 neighbourhood through four fixed filters applied to every
   channel: identity, Sobel-x / 8, Sobel-y / 8 and the isotropic 9-point Laplacian
   (`morphogen/nca.py::make_filters`). Perception vector p ∈ ℝ^{4C}.
2. computes an **increment** with a small MLP shared by all cells:
   `ds = W2ᵀ tanh(W1ᵀ p + b1)` (4C → 16 → C, no output bias, 656 parameters for C = 8).
3. **updates stochastically**: `s ← clamp(s + m · ds, −5, 5)`, m ~ Bernoulli(0.5) drawn
   independently per cell and step (asynchronous updates, as in Mordvintsev et al. 2020).

The rule is local: information travels at most one cell per step (unit-tested). Initial
state: i.i.d. N(0, 0.1²) noise in every channel. The visible "pigment" is
`clip(s₀, 0, 1)`; for the French flag the cell type is `argmax(s₀, s₁, s₂)` and channel 7 is a
fixed organiser (1 on the left column, never updated). Boundaries: torus for pattern targets,
cylinder (periodic in y, zero padding in x) for the flag.

The fixed filters + MLP form was chosen because it contains reaction–diffusion as a
special case: if the MLP ignored the Sobel inputs and were additive in the Laplacian inputs,
the rule would be an explicit-Euler reaction–(cross-)diffusion system
`ds = R(s) + D ∇²s`. Whether evolution finds such a rule is the question of M6.

## 2. Search: neuroevolution, no gradients

Rule parameters θ ∈ ℝ^656 are optimised by black-box search on the fitness of
`docs/fitness.md`. No backpropagation through the dynamics is used for the evolved rules
(the gradient-trained baseline of §2b is reported separately).

| Algorithm | Details (`morphogen/evolution.py`) |
|---|---|
| CMA-ES (default) | `cma` package, full covariance, x₀ = 0, σ₀ = 0.2, population 32 |
| OpenAI-ES | antithetic Gaussian perturbations, centred ranks, Adam (lr 0.03), weight decay 0.005, σ = 0.05 |
| GA | truncation selection (top 25 %), 10 % elitism, Gaussian mutation σ = 0.05, no crossover |

Each generation draws fresh initial conditions, shared by all individuals (common random
numbers). Every 10 generations the generation's best individual and the search
distribution's mean are re-scored on 8 fixed held-out initial conditions, and the best of
these is the returned rule. Reported numbers use 16 other test initial conditions.

The whole population is simulated in one batched call: perception is linear, so each
individual's W1 is folded with the fixed filters into one 3 × 3 convolution kernel, and
the population runs as grouped convolutions on the GPU (0.7 s per generation for 32 rules ×
4 initial conditions × 256 steps on 64 × 64 grids, GTX 1660 Ti).

**Budgets.** The first rules (`runs/<target>`) used population 32 × 400 generations = 12,800 rule
evaluations and fitness v2. The new rules (`runs/<target>_b600`) use population 64 × 600 = 38,400
evaluations. Their optimiser and fitness version were chosen in a pilot on spots: three setups
(CMA-ES on v2, CMA-ES on v3, OpenAI-ES on v3), two development seeds (100, 101), ranked by the
mean of the v2 and v3 fitness on 32 initial conditions (seed 3,000,000) that are used neither for
training, nor for checkpoint selection, nor for testing (`experiments/m9_budget.py`). The rule
for the choice was written down before the pilot was run. It selected OpenAI-ES (σ = 0.05, Adam with
learning rate 0.03) on v3, by a margin of 0.009 that is much smaller than the difference between
its own two seeds. The pilot seeds are not used in any result table.

**Interrupted runs** continue from a checkpoint written every 25 generations and give the same
result as uninterrupted ones (`tests/test_evolution.py`).

## 2b. Backprop baseline

The same 656-parameter network is trained by gradient ascent on a differentiable version of the
fitness (`morphogen/softfit.py`, `experiments/m10_backprop.py`):

* *What had to change.* Two statistics are computed on the image thresholded at 0.5 (Euler number
  and filled fraction); the threshold becomes a sigmoid of width 0.1 and the Euler number its
  expectation for independent pixels, which is exact on binary images. The `alive` term becomes
  a ramp from |s| = 4.5 to 5. Everything else is the fitness of `docs/fitness.md`.
* *Dynamics.* The forward pass is the evolved rules' (unit-tested), including the random update
  mask. Backward, entries saturated at a clamp pass 10 % of their gradient, so a saturated rule can
  still recover.
* *Training.* Backpropagation through all 256 updates, 4 fresh initial conditions per step, Adam,
  gradients normalised to unit length per rule, learning rate 4e-3 with cosine decay to 10 %. The
  learning rate was chosen on development seed 100.
* *Uniform tissue.* The square root in the anisotropy has an undefined gradient at exactly 0, which one
  perfectly uniform sample was enough to trigger. The training loss adds 1e-12 under the root; the reported
  fitness is unchanged.
* *Two runs.* The plain run (`runs/backprop_spots`) lost seeds 0 and 2 to collapses. The second run
  (`--recover`, `runs/backprop_spots_recover`, same seeds) returns to the best rule when the selection fitness falls
  below half of its best value (once that is above 0.05), clears the momentum and halves that seed's learning
  rate. This rule was fixed before the run. Both runs are reported.
* *Reporting.* The soft fitness is only a training loss. Checkpoints are selected every 50 steps with
  the original, hard fitness on the same 8 selection inits as the evolved rules, and tested on the
  same 16 test inits.

## 3. Baselines

* **Gray-Scott** reaction–diffusion (`morphogen/baselines.py`): Du = 0.16, Dv = 0.08,
  dt = 1, presets spots (F = 0.030, k = 0.062), labyrinth (F = 0.037, k = 0.060), and oriented
  stripes (labyrinth reaction with u-diffusion along x × 1.5). Reported twice: smooth, and with
  the image thresholded at 0.5, because the evolved pigment is almost black and white and sharp
  edges cost points in the spectral term.
* **Wolpert positional information** for the French flag: morphogen clamped at the left
  edge, diffusion 0.2, decay 0.0008, two thresholds chosen for equal bands on the training
  width.

## 4. Evaluation (M5)

Every model (each evolved rule and the classical model) goes through the same tests via a
common wrapper (`morphogen/analysis.py`), each on its own time scale: T_form = 256 NCA
updates, 6000 Gray-Scott / Wolpert Euler steps.

* pattern statistics and radial-spectrum similarity (1 − Jensen–Shannon distance);
* robustness to the initial noise: score spread over 16 random initial conditions;
* noise perturbation: add Gaussian noise (σ × per-channel std of the formed state) once,
  relax for T_form, re-score;
* damage: the central 50 % × 50 % square (flag: the middle third) is either set to the
  model's rest state ('rest': NCA zeros, Gray-Scott u = 1, v = 0). The two are not equivalent: the
  Gray-Scott state is stable, so its pattern must invade from the surrounding tissue, while the evolved
  rules leave the zero state everywhere at once and form their pattern again (M12.2) or replaced by naive cells drawn from the model's own initial
  condition ('reseed'). Window activity = min(fill_in / fill_out, std_in / std_out) of the
  damaged square relative to the intact tissue (flag: fraction of window columns with the
  original majority label), sampled at 0.25, 0.5, 1, 2, 4 × T_form; t80 = first sampled time
  with ≥ 80 % of the pre-damage activity;
* persistence: score after 2, 4, 8 × T_form;
* bigger grids: 128² and 256² (flag: width 96 and 128) without retraining;
* number of parameters.

## 5. Interpretation (M6)

For each evolved rule, (perception, update) pairs are sampled along trajectories from noise
(t = 8 … 256) and analysed in four ways:

1. **Function-class test.** MLPs of equal capacity are fitted to the update with access
   restricted to: R = g(s); RD = g(s) + D·∇²s (reaction + linear cross-diffusion);
   RDnl = g(s, ∇²s); ISO = g(s, ∇²s, ∇sᵢ·∇sⱼ) (any rotation-invariant rule); FULL = g(s, ∇²s, ∇s).
   Held-out R² per class. Calibration: on Gray-Scott data (which *is* RD) the same
   procedure gives R² ≈ 0.97 for RD and ≈ 1.0 for the richer classes.
2. **Sparse regression** (SINDy-style). A cubic polynomial reaction library + linear
   Laplacian terms, pruned by backward elimination (STLSQ keeps large cancelling terms on
   this collinear library; forward selection fails when reaction and diffusion balance).
   Validated: recovers the Gray-Scott equations exactly (`tests/test_interpret.py`).
3. **Causal filter ablations.** Zero the MLP weights that read the gradient filters, the
   Laplacian, or both, and re-measure fitness.
4. **Linear stability.** Homogeneous fixed points of the rule (damped Newton from 48 starts),
   the mean-field uniform dynamics from s = 0, and the exact lattice dispersion relation
   `growth(k) = max |eig(I + r Σ_f J_f σ_f(k))|` (J_f = ∂f/∂(filter-f input), σ_f = the
   filter's Fourier symbol, r = fire rate). A rule is "Turing (diffusion-driven)" if the
   homogeneous state is stable at k = 0 but unstable at some k ≠ 0; the fastest-growing k
   gives a predicted wavelength.

## 6. Reproducibility

All randomness is seeded (initial conditions per generation from the run seed; optimiser
seeds; test seeds fixed). cuDNN runs in deterministic mode; repeated evaluations are
bit-identical on the same machine. Configs are YAML in `configs/`; every run directory
stores its resolved config, the full fitness history, the selected parameters and its log.
