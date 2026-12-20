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
