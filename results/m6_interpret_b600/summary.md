Held-out R² of the visible channel's update (flag: mean of the 3 identity channels) for MLP fits restricted to: R = g(s); RD = g(s) + D·lap(s); RDnl = g(s, lap s); ISO = g(s, lap s, ∇s_i·∇s_j); FULL = g(s, lap s, ∇s).

| target | seed | R | RD | RDnl | ISO | FULL | importance id/dx/dy/lap | fitness: intact / −∇ / −lap / −both | uniform (mean-field) dynamics | homogeneous fixed points | λ pred | λ obs | eff. channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spots | 0 | 0.34 | 0.80 | 0.93 | 0.92 | 1.00 | 0.26/0.07/0.09/0.57 | 0.57 / 0.57 / 0.02 / 0.01 | oscillates, 1/8 ch. at clamp | no fixed point | – | 11.0 | 3.8 |
| spots | 1 | 0.33 | 0.59 | 0.78 | 0.78 | 1.00 | 0.24/0.10/0.09/0.58 | 0.39 / 0.19 / 0.02 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 12.3 | 3.9 |
| spots | 2 | 0.54 | 0.62 | 0.85 | 0.85 | 1.00 | 0.27/0.09/0.10/0.55 | 0.57 / 0.56 / 0.03 / 0.02 | static, 2/8 ch. at clamp | 1 fixed pt(s): Turing (diffusion-driven) | – | 10.8 | 2.8 |
| spots | 3 | 0.27 | 0.77 | 0.90 | 0.88 | 1.00 | 0.23/0.10/0.10/0.57 | 0.56 / 0.53 / 0.03 / 0.03 | oscillates | no fixed point | – | 10.6 | 4.1 |
| spots | 4 | 0.35 | 0.60 | 0.83 | 0.80 | 1.00 | 0.26/0.09/0.10/0.55 | 0.56 / 0.54 / 0.03 / 0.04 | oscillates | no fixed point | – | 10.8 | 3.7 |

Initial-noise sweep: fitness (NCA) / snapshot score (Gray-Scott, noise only, no seed boxes) when the start is noise of amplitude a. Training used a = 0.1 (NCA) and seeded starts (GS).

| model | a=0 | a=0.001 | a=0.01 | a=0.1 | a=0.3 | a=1 | seeded |
|---|---|---|---|---|---|---|---|
| spots NCA seed 0 | 0.56 | 0.56 | 0.57 | 0.57 | 0.56 | 0.54 | – |
| spots NCA seed 1 | 0.37 | 0.39 | 0.38 | 0.39 | 0.38 | 0.37 | – |
| spots NCA seed 2 | 0.54 | 0.54 | 0.55 | 0.57 | 0.56 | 0.55 | – |
| spots NCA seed 3 | 0.56 | 0.55 | 0.55 | 0.56 | 0.56 | 0.54 | – |
| spots NCA seed 4 | 0.57 | 0.56 | 0.56 | 0.56 | 0.55 | 0.55 | – |
| Gray-Scott spots | 0.00 | 0.00 | 0.00 | 0.22 | 0.00 | 0.00 | 0.90 |
| Gray-Scott stripes | 0.00 | 0.00 | 0.00 | 0.23 | 0.00 | nan | 0.88 |
| Gray-Scott labyrinth | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 0.00 | 0.78 |

Gray-Scott reference (same pipelines; R² per species u, v):

| preset | R | RD | #terms sparse RD (u, v) | homogeneous states → linear stability |
|---|---|---|---|---|
| spots | 0.59, 0.71 | 0.969, 0.975 | [4, 4] | (1.00,0.00): linearly stable |
| stripes | 0.67, 0.76 | 0.979, 0.995 | [4, 4] | (1.00,0.00): linearly stable |
| labyrinth | 0.73, 0.80 | 0.972, 0.959 | [4, 4] | (1.00,0.00): linearly stable |

Sparse polynomial RD equations (backward elimination on a cubic reaction library + linear Laplacian terms). For the NCA rules the cubic basis limits R² (see results.json), so these are approximations, shown for readability.

- Gray-Scott spots: `ds0 = -1 s0*s1*s1 +0.16 lap(s0) -0.03 s0 +0.03` ; `ds1 = +1 s0*s1*s1 -0.092 s1 +0.08 lap(s1) +8.92e-11`
- Gray-Scott stripes: `ds0 = -1 s0*s1*s1 +0.16 lap(s0) -0.037 s0 +0.037` ; `ds1 = +1 s0*s1*s1 -0.097 s1 +0.08 lap(s1) +5.66e-11`
- Gray-Scott labyrinth: `ds0 = -1 s0*s1*s1 +0.16 lap(s0) -0.037 s0 +0.037` ; `ds1 = +1 s0*s1*s1 -0.097 s1 +0.08 lap(s1) +6.71e-11`
- spots seed 0 (sparse R² 0.80, 75 terms): `ds0 = +0.324 s0 -0.31 lap(s1) +0.185 lap(s6) -0.178 lap(s3) +0.174 s6 +0.135 lap(s0) -0.0836 lap(s2) -0.0587 s1 -0.0542 lap(s4) +0.0468 s4 -0.0461 s5 -0.0453 s2 (+63 more)`
- spots seed 1 (sparse R² 0.58, 96 terms): `ds0 = +0.263 s3 +0.263 lap(s0) -0.179 s6 +0.169 s1 +0.0841 lap(s2) +0.0471 s7 +0.0437 lap(s1) -0.0428 lap(s5) +0.0379 lap(s3) -0.0324 lap(s4) +0.0276 lap(s6) -0.0232 (+84 more)`
- spots seed 2 (sparse R² 0.61, 94 terms): `ds0 = -0.217 s0 +0.134 s7 +0.0868 lap(s0) -0.0765 lap(s6) +0.0688 lap(s2) -0.0637 lap(s7) -0.061 lap(s5) +0.0606 s1 -0.0441 s6 +0.0441 s3 -0.0423 lap(s4) -0.0401 s2 (+82 more)`
- spots seed 3 (sparse R² 0.77, 70 terms): `ds0 = +0.274 s0 -0.173 lap(s5) +0.142 s7 +0.133 s2 -0.123 lap(s6) +0.102 lap(s0) -0.0997 +0.0906 lap(s4) +0.0853 lap(s1) +0.0755 lap(s7) +0.0624 s3 -0.0616 s4 (+58 more)`
- spots seed 4 (sparse R² 0.60, 85 terms): `ds0 = +0.34 s5 +0.146 lap(s0) +0.121 lap(s2) -0.114 s2 -0.107 s1 -0.101 s3 +0.0805 s0 +0.0751 s6 -0.0616 lap(s1) +0.0599 lap(s5) -0.059 lap(s7) +0.0572 lap(s6) (+73 more)`
