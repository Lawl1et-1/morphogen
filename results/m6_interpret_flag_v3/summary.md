Held-out R² of the visible channel's update (flag: mean of the 3 identity channels) for MLP fits restricted to: R = g(s); RD = g(s) + D·lap(s); RDnl = g(s, lap s); ISO = g(s, lap s, ∇s_i·∇s_j); FULL = g(s, lap s, ∇s).

| target | seed | R | RD | RDnl | ISO | FULL | importance id/dx/dy/lap | fitness: intact / −∇ / −lap / −both | uniform (mean-field) dynamics | homogeneous fixed points | λ pred | λ obs | eff. channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flag | 0 | 0.33 | 0.57 | 0.77 | 0.73 | 1.00 | 0.26/0.14/0.10/0.51 | 0.37 / 0.04 / 0.03 / 0.03 | oscillates, 3/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | nan | 2.7 |
| flag | 1 | 0.48 | 0.60 | 0.76 | 0.72 | 0.99 | 0.23/0.13/0.10/0.55 | 0.55 / 0.02 / 0.10 / 0.00 | static, 3/8 ch. at clamp | no fixed point | – | nan | 3.7 |
| flag | 2 | 0.52 | 0.70 | 0.87 | 0.85 | 1.00 | 0.25/0.10/0.09/0.57 | 0.64 / 0.19 / 0.03 / 0.05 | static, 5/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | nan | 2.4 |
| flag | 3 | 0.37 | 0.61 | 0.83 | 0.83 | 1.00 | 0.25/0.10/0.10/0.55 | 0.35 / 0.03 / 0.03 / 0.06 | oscillates, 3/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | nan | 2.8 |
| flag | 4 | 0.55 | 0.68 | 0.88 | 0.87 | 1.00 | 0.23/0.12/0.10/0.56 | 0.70 / 0.04 / 0.02 / 0.10 | static, 5/8 ch. at clamp | 2 fixed pt(s): homogeneous-unstable | – | nan | 2.4 |

Initial-noise sweep: fitness (NCA) / snapshot score (Gray-Scott, noise only, no seed boxes) when the start is noise of amplitude a. Training used a = 0.1 (NCA) and seeded starts (GS).

| model | a=0 | a=0.001 | a=0.01 | a=0.1 | a=0.3 | a=1 | seeded |
|---|---|---|---|---|---|---|---|
| flag NCA seed 0 | 0.38 | 0.36 | 0.36 | 0.37 | 0.37 | 0.31 | – |
| flag NCA seed 1 | 0.22 | 0.29 | 0.32 | 0.55 | 0.53 | 0.54 | – |
| flag NCA seed 2 | 0.57 | 0.54 | 0.53 | 0.64 | 0.57 | 0.29 | – |
| flag NCA seed 3 | 0.36 | 0.37 | 0.35 | 0.35 | 0.36 | 0.32 | – |
| flag NCA seed 4 | 0.69 | 0.67 | 0.69 | 0.70 | 0.64 | 0.46 | – |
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
- flag seed 0 (sparse R² 0.50, 79 terms): `ds0 = -0.755 s7*s7*s7 -0.332 lap(s7) +0.21 lap(s0) -0.198 s1*s7 +0.147 s6 +0.133 s0*s7*s7 +0.121 lap(s6) +0.116 s4 -0.113 s4*s7 -0.107 s2 +0.102 -0.0985 s6*s7*s7 (+67 more)`
- flag seed 1 (sparse R² 0.53, 72 terms): `ds0 = -0.513 s7*s7*s7 +0.274 lap(s0) +0.226 lap(s7) +0.219 s4 +0.175 s5 +0.126 s6 +0.117 s0*s7 -0.0781 s2 +0.0689 lap(s1) +0.0647 lap(s4) +0.0495 s3 +0.0423 s1*s2*s7 (+60 more)`
- flag seed 2 (sparse R² 0.65, 78 terms): `ds0 = -1.49 s7*s7*s7 -0.758 +0.613 s6 +0.594 s1 +0.5 lap(s0) -0.457 s3*s7 -0.352 lap(s7) -0.352 s2 +0.325 s0 +0.284 s4 +0.204 s5 +0.195 lap(s6) (+66 more)`
- flag seed 3 (sparse R² 0.51, 85 terms): `ds0 = +0.34 s7*s7*s7 +0.242 lap(s0) -0.156 s1 -0.136 -0.133 s2 +0.125 s3*s7 +0.115 s4 -0.108 s0 -0.0979 s6 +0.0942 s5 -0.0826 lap(s5) +0.0542 s3 (+73 more)`
- flag seed 4 (sparse R² 0.63, 88 terms): `ds0 = -0.395 s0 +0.272 lap(s0) +0.224 -0.196 s1 +0.154 lap(s7) -0.127 s2 +0.112 s5 +0.0799 s2*s6*s7 -0.0643 lap(s2) -0.0487 s3 +0.0434 lap(s5) -0.0343 s6 (+76 more)`
