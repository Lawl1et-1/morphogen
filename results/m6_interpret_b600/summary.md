Held-out R² of the visible channel's update (flag: mean of the 3 identity channels) for MLP fits restricted to: R = g(s); RD = g(s) + D·lap(s); RDnl = g(s, lap s); ISO = g(s, lap s, ∇s_i·∇s_j); FULL = g(s, lap s, ∇s).

| target | seed | R | RD | RDnl | ISO | FULL | importance id/dx/dy/lap | fitness: intact / −∇ / −lap / −both | uniform (mean-field) dynamics | homogeneous fixed points | λ pred | λ obs | eff. channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spots | 0 | 0.34 | 0.80 | 0.93 | 0.92 | 1.00 | 0.26/0.07/0.09/0.57 | 0.57 / 0.57 / 0.02 / 0.01 | oscillates, 1/8 ch. at clamp | no fixed point | – | 11.0 | 3.8 |
| spots | 1 | 0.33 | 0.59 | 0.78 | 0.78 | 1.00 | 0.24/0.10/0.09/0.58 | 0.39 / 0.19 / 0.02 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 12.3 | 3.9 |
| spots | 2 | 0.54 | 0.62 | 0.85 | 0.85 | 1.00 | 0.27/0.09/0.10/0.55 | 0.57 / 0.56 / 0.03 / 0.02 | static, 2/8 ch. at clamp | 1 fixed pt(s): Turing (diffusion-driven) | – | 10.8 | 2.8 |
| spots | 3 | 0.27 | 0.77 | 0.90 | 0.88 | 1.00 | 0.23/0.10/0.10/0.57 | 0.56 / 0.53 / 0.03 / 0.03 | oscillates | no fixed point | – | 10.6 | 4.1 |
| spots | 4 | 0.35 | 0.60 | 0.83 | 0.80 | 1.00 | 0.26/0.09/0.10/0.55 | 0.56 / 0.54 / 0.03 / 0.04 | oscillates | no fixed point | – | 10.8 | 3.7 |
| stripes | 0 | 0.32 | 0.73 | 0.90 | 0.91 | 1.00 | 0.22/0.13/0.09/0.55 | 0.51 / 0.06 / 0.04 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 11.7 | 3.0 |
| stripes | 1 | 0.19 | 0.57 | 0.72 | 0.77 | 1.00 | 0.21/0.11/0.09/0.59 | 0.50 / 0.05 / 0.01 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 11.3 | 3.3 |
| stripes | 2 | 0.21 | 0.66 | 0.77 | 0.79 | 1.00 | 0.24/0.11/0.12/0.54 | 0.50 / 0.05 / 0.02 / 0.02 | oscillates, 1/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | 11.0 | 3.3 |
| stripes | 3 | 0.37 | 0.76 | 0.85 | 0.90 | 1.00 | 0.22/0.12/0.10/0.56 | 0.49 / 0.06 / 0.02 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 11.3 | 2.5 |
| stripes | 4 | 0.12 | 0.49 | 0.61 | 0.65 | 0.99 | 0.27/0.12/0.10/0.51 | 0.53 / 0.04 / 0.01 / 0.03 | static, 3/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | 11.8 | 3.3 |
| labyrinth | 0 | 0.21 | 0.60 | 0.75 | 0.78 | 0.99 | 0.29/0.08/0.06/0.57 | 0.53 / 0.54 / 0.02 / 0.01 | static, 5/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | 11.3 | 2.3 |
| labyrinth | 1 | 0.27 | 0.65 | 0.83 | 0.81 | 1.00 | 0.26/0.09/0.07/0.58 | 0.52 / 0.50 / 0.02 / 0.00 | oscillates, 2/8 ch. at clamp | no fixed point | – | 11.2 | 3.3 |
| labyrinth | 2 | 0.35 | 0.74 | 0.87 | 0.85 | 1.00 | 0.24/0.09/0.09/0.58 | 0.55 / 0.54 / 0.02 / 0.02 | oscillates, 1/8 ch. at clamp | 1 fixed pt(s): homogeneous-unstable | – | 10.9 | 4.0 |
| labyrinth | 3 | 0.22 | 0.53 | 0.84 | 0.82 | 1.00 | 0.25/0.08/0.08/0.59 | 0.55 / 0.54 / 0.02 / 0.03 | fixed point | Turing (diffusion-driven) | 2.1 | 12.2 | 2.8 |
| labyrinth | 4 | 0.32 | 0.70 | 0.86 | 0.85 | 0.99 | 0.19/0.09/0.10/0.62 | 0.41 / 0.24 / 0.02 / 0.02 | oscillates | 1 fixed pt(s): homogeneous-unstable | – | 12.8 | 4.3 |

Initial-noise sweep: fitness (NCA) / snapshot score (Gray-Scott, noise only, no seed boxes) when the start is noise of amplitude a. Training used a = 0.1 (NCA) and seeded starts (GS).

| model | a=0 | a=0.001 | a=0.01 | a=0.1 | a=0.3 | a=1 | seeded |
|---|---|---|---|---|---|---|---|
| spots NCA seed 0 | 0.56 | 0.56 | 0.57 | 0.57 | 0.56 | 0.54 | – |
| spots NCA seed 1 | 0.37 | 0.39 | 0.38 | 0.39 | 0.38 | 0.37 | – |
| spots NCA seed 2 | 0.54 | 0.54 | 0.55 | 0.57 | 0.56 | 0.55 | – |
| spots NCA seed 3 | 0.56 | 0.55 | 0.55 | 0.56 | 0.56 | 0.54 | – |
| spots NCA seed 4 | 0.57 | 0.56 | 0.56 | 0.56 | 0.55 | 0.55 | – |
| stripes NCA seed 0 | 0.50 | 0.52 | 0.50 | 0.51 | 0.51 | 0.51 | – |
| stripes NCA seed 1 | 0.50 | 0.52 | 0.48 | 0.50 | 0.51 | 0.51 | – |
| stripes NCA seed 2 | 0.51 | 0.51 | 0.52 | 0.50 | 0.50 | 0.52 | – |
| stripes NCA seed 3 | 0.49 | 0.49 | 0.46 | 0.49 | 0.48 | 0.48 | – |
| stripes NCA seed 4 | 0.56 | 0.55 | 0.52 | 0.53 | 0.53 | 0.54 | – |
| labyrinth NCA seed 0 | 0.53 | 0.53 | 0.52 | 0.53 | 0.54 | 0.53 | – |
| labyrinth NCA seed 1 | 0.48 | 0.50 | 0.50 | 0.52 | 0.50 | 0.50 | – |
| labyrinth NCA seed 2 | 0.54 | 0.53 | 0.55 | 0.55 | 0.55 | 0.53 | – |
| labyrinth NCA seed 3 | 0.54 | 0.54 | 0.54 | 0.55 | 0.55 | 0.55 | – |
| labyrinth NCA seed 4 | 0.41 | 0.42 | 0.41 | 0.41 | 0.41 | 0.39 | – |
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
- stripes seed 0 (sparse R² 0.72, 69 terms): `ds0 = +0.379 lap(s0) +0.211 s2 +0.176 s0 +0.167 s7 +0.0927 lap(s7) +0.0825 s6 -0.0821 s5 +0.0816 lap(s1) +0.0815 lap(s2) -0.069 lap(s5) -0.046 lap(s3) +0.0378 (+57 more)`
- stripes seed 1 (sparse R² 0.58, 78 terms): `ds0 = +0.336 lap(s0) +0.203 s0 +0.133 s1 -0.0934 s7 -0.0464 lap(s3) +0.046 lap(s6) +0.0428 s2 -0.0395 lap(s7) +0.038 s5 +0.031 s4 +0.0209 lap(s4) -0.0153 lap(s2) (+66 more)`
- stripes seed 2 (sparse R² 0.66, 83 terms): `ds0 = +0.433 lap(s0) -0.22 s4 +0.191 s0 -0.152 s5 +0.142 s3 -0.0855 lap(s4) -0.0838 s2 -0.0771 lap(s2) -0.0679 s1 -0.0671 s7 -0.0491 lap(s5) +0.0399 (+71 more)`
- stripes seed 3 (sparse R² 0.75, 73 terms): `ds0 = +0.403 lap(s0) +0.281 s1 +0.227 s0 -0.158 s5 -0.139 s6 -0.0636 -0.0593 lap(s5) +0.0583 lap(s4) +0.0522 lap(s7) -0.0513 lap(s1) -0.0502 s4 +0.0474 s7 (+61 more)`
- stripes seed 4 (sparse R² 0.47, 96 terms): `ds0 = +0.254 lap(s0) -0.173 -0.151 s6 -0.139 s3 -0.104 lap(s6) -0.102 s2 +0.0777 s5 +0.0624 s1 +0.0621 s0 +0.0536 lap(s5) -0.0445 lap(s3) -0.0366 s4 (+84 more)`
- labyrinth seed 0 (sparse R² 0.58, 83 terms): `ds0 = +0.329 lap(s0) +0.191 s0 -0.127 s4 +0.125 s6 -0.109 s3 -0.106 s1 +0.0905 s5 -0.0514 lap(s3) +0.0448 s2 +0.0401 lap(s6) -0.034 +0.0263 s7 (+71 more)`
- labyrinth seed 1 (sparse R² 0.64, 98 terms): `ds0 = +0.208 lap(s0) -0.154 s4 +0.145 s0 -0.0989 lap(s7) +0.0682 s5 +0.0616 s1 -0.06 s2 +0.0589 lap(s3) +0.0568 s3 -0.0538 lap(s6) -0.0467 s6 -0.0216 lap(s1) (+86 more)`
- labyrinth seed 2 (sparse R² 0.72, 79 terms): `ds0 = +0.244 lap(s0) -0.227 s5 +0.193 s7 -0.14 s1 -0.138 lap(s3) +0.136 s6 +0.112 s0 -0.1 lap(s1) +0.0737 lap(s5) +0.0637 s4 +0.058 lap(s7) +0.0556 lap(s6) (+67 more)`
- labyrinth seed 3 (sparse R² 0.50, 85 terms): `ds0 = +0.166 lap(s0) +0.141 s5 -0.0824 s0 -0.0807 s7 -0.068 lap(s7) -0.0672 lap(s1) +0.0408 -0.0397 s3 -0.0273 lap(s2) -0.0272 s1 +0.0253 lap(s5) +0.0116 lap(s3) (+73 more)`
- labyrinth seed 4 (sparse R² 0.70, 63 terms): `ds0 = +0.234 lap(s0) +0.2 s0 +0.154 s7 -0.127 lap(s1) -0.126 s2 -0.0983 lap(s6) -0.0935 lap(s2) -0.0698 s6 -0.0548 s1 +0.0545 lap(s7) +0.0497 lap(s4) -0.0397 s3 (+51 more)`
