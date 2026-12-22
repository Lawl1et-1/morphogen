| target | model | #params | score (L=64) | wavelength | spectrum sim. | score std over inits | persistence (8T) | erased window regrown at 1T | time to 80 % regrowth (median, T) | re-seeded window at 1T | noise σ=1 recovered | bigger grid score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spots | Gray-Scott | 4 | 0.90 ± 0.00 | 11.52 ± 0.00 | 1 (ref) | 0.01 ± 0.00 | 0.91 ± 0.00 | 1.01 ± 0.00 | 0.25 | 1.01 ± 0.00 | 0.90 ± 0.00 | 0.92 ± 0.00 (L=256) |
| spots | Gray-Scott, binarised | 4 | 0.75 ± 0.00 | 11.38 ± 0.00 | 0.70 ± 0.00 | 0.01 ± 0.00 | 0.76 ± 0.00 | 1.01 ± 0.00 | 0.25 | 1.01 ± 0.00 | 0.75 ± 0.00 | 0.76 ± 0.00 (L=256) |
| spots | NCA (5 seeds) | 656 | 0.63 ± 0.05 | 11.14 ± 0.45 | 0.51 ± 0.05 | 0.02 ± 0.00 | 0.63 ± 0.08 | 0.99 ± 0.06 | 0.25 | 0.96 ± 0.11 | 0.62 ± 0.07 | 0.62 ± 0.10 (L=256) |
