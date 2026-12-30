# Related work

Checked on 2026-12-30. "Read" says how much of each paper was opened for this page; claims below go no further than that.

## Closest to the question of this project

| Paper | Read | What it already shows |
|---|---|---|
| Mordvintsev, Randazzo, Niklasson, Levin 2020, *Growing Neural Cellular Automata*, [10.23915/distill.00023](https://doi.org/10.23915/distill.00023) | most of the article, end summarised | A neural CA trained only up to a fixed time often decays or overgrows when left running. Continuing training from a pool of earlier end states makes the target last; damaging pool states improves regeneration. Updates are asynchronous (probability 0.5). |
| Niklasson, Mordvintsev, Randazzo, Levin 2021, *Self-Organising Textures*, [10.23915/distill.00027.003](https://doi.org/10.23915/distill.00027.003) | most of the article, end summarised | The same pool idea for textures trained on image statistics rather than a target picture. The texture keeps moving but stays a texture, and re-forms after damage. |
| Mordvintsev, Randazzo, Niklasson 2021, *Differentiable Programming of Reaction-Diffusion Patterns*, [10.1162/isal_a_00429](https://doi.org/10.1162/isal_a_00429) ([arXiv](https://arxiv.org/abs/2107.06862)) | abstract, model and training sections | A reaction term learned by gradient descent plus plain diffusion (Laplacian only) makes textures. Also uses a pool, with fresh seeds injected so that the rule does not forget how to start. Our RD-restricted baseline has this structure. |
| Richardson, Antal, Blythe, Schumacher 2024, *Learning spatio-temporal patterns with Neural Cellular Automata*, [10.1371/journal.pcbi.1011589](https://doi.org/10.1371/journal.pcbi.1011589) | first half, rest summarised | Neural CAs trained on Gray-Scott *trajectories* reproduce the dynamics and generalise beyond the training data. Their target is the whole time course; ours is a few statistics of the end state. |
| Kvalsund, Stovold 2026, *Stability and Geometry of Attractors in Neural Cellular Automata*, [arXiv 2604.12720](https://arxiv.org/abs/2604.12720) | full text except references | Pool-trained rules (three seeds, synchronous updates) followed for up to 60,000 steps: non-chaotic, periodic or quasi-periodic, none a fixed point. Does not compare training methods and does not look at weight-space flatness. |
| Lehman, Chen, Clune, Stanley 2018, *ES Is More Than Just a Traditional Finite-Difference Approximator*, [10.1145/3205455.3205474](https://doi.org/10.1145/3205455.3205474) ([arXiv](https://arxiv.org/abs/1712.06568)) | full text except the end | On a walking task, solutions found by an evolution strategy lose less reward under random weight noise than those of a GA or of a policy-gradient method (TRPO). Our flatness measure (median perturbed score over unperturbed score) is theirs. They do not relate robustness to behaviour over longer times. |

## Evolved pattern formation

| Paper | Read | What it already shows |
|---|---|---|
| Miller 2004, *Evolving a Self-Repairing, Self-Regulating, French Flag Organism*, [10.1007/978-3-540-24854-5_12](https://doi.org/10.1007/978-3-540-24854-5_12) | abstract only (paywalled) | An evolved cell program that builds a French flag repairs itself after severe damage. |
| Kremser, Vercelli, Gerland 2024, *The French flag problem revisited*, [10.7554/eLife.94699](https://doi.org/10.7554/eLife.94699) | abstract and public reviews | One-dimensional CA rules found by evolutionary search make axial patterns from local interactions; a few recurring rule modules explain them and still work with noise and growth. |
| Grasso, Bongard 2023, *Selection for short-term empowerment accelerates the evolution of homeostatic neural cellular automata*, [arXiv 2305.15220](https://arxiv.org/abs/2305.15220) | methods and results | Neural CAs evolved to hold a shape, then tested for as many steps again as they were evolved for. No gradient-trained comparison. |

## Symmetry breaking and measuring patterns

| Paper | Read | What it already shows |
|---|---|---|
| Mordvintsev, Randazzo, Fouts 2022, *Growing Isotropic Neural Cellular Automata*, [arXiv 2205.01681](https://arxiv.org/abs/2205.01681) | full text | With Laplacian-only perception, random asynchronous updates let cells agree on a direction. That asynchronous updates break symmetry is therefore **known**; we only see it again here. |
| McGuirl, Volkening, Sandstede 2020, *Topological data analysis of zebrafish patterns*, [10.1073/pnas.1917763117](https://doi.org/10.1073/pnas.1917763117) | parts of the full text (via PubMed Central) | Automatic measures of stripe and spot number, stripe width and straightness, spot size and roundness, from cell positions. Our spot and stripe measures are simpler and work on images. |

## What is known, and what this project adds

Known before: rules trained to a fixed time may not last; a state pool fixes that; evolution strategies prefer weights that tolerate noise;
evolved cell programs can repair patterns; asynchronous updates break symmetry.

Added here, as far as this search found (it was not a systematic review):

- the same small neural CA, same objective and same start, trained by evolution strategies, a GA and backpropagation, compared on whether the pattern **lasts** far beyond
  the training time, with every seed reported;
- a direct test of whether flatness in weight space explains lasting patterns (weight noise during backpropagation against plain backpropagation);
- a static-image control: filtered noise with no dynamics reaches a high snapshot score, so such scores alone do not show pattern formation.
