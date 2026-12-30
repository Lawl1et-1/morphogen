<!-- DRAFT for the ALIFE 2027 "Research Summary" track: at most 2 pages without references, not anonymised, due 21 February 2027.
     The official template was not out on 2026-12-30. Fields in [brackets] are for the human authors. -->

# Which neural cellular automata keep their pattern? A test of the flatness explanation

**Authors:** [names] · **Affiliations:** [affiliations] · **Contact:** [corresponding author] · **Contributions:** [who did what]

## Question

Neural cellular automata (NCAs) can be trained to grow patterns from noise, but a rule that is scored up to a fixed time may lose its
pattern when it is left running (Mordvintsev et al., 2020). In a pilot of ours, rules found by evolution strategies kept their pattern
and rules trained by backpropagation did not. Evolution strategies are known to prefer weights that tolerate noise (Lehman et al.,
2018). This suggests a simple explanation (H1): evolution finds flatter regions of weight space, and flatness makes patterns last. We
tested it with a plan written before the runs.

## Method

One network was used throughout: 8 channels, 3 × 3 neighbourhood, 656 parameters, asynchronous updates. The objective uses statistics of a
spot pattern (wavelength, shape counts, anisotropy, fill), never a target image, and is evaluated up to a formation time T of 256 updates and
shortly after. We compared six ways to train it: backpropagation; backpropagation with a state pool; backpropagation with 8 % Gaussian
weight noise, which should make rules flatter without changing anything else; OpenAI-ES with σ 0.01 and σ 0.05; and CMA-ES. A rule
*forms* if at least 12 of 16 new starts from noise show spots at 1 T, and *lasts* if the same holds at 16 T. *Flatness* is the share of
the score that is left under 8 % weight noise. *Drift* is the change of the pattern statistics per T between 1 T and 16 T. The main test
was the number of lasting rules with and without weight noise (Fisher's exact test, all seeds counted).

## Results

| training | seeds | form | last | flatness | score at 1 T |
|---|---|---|---|---|---|
| backpropagation | 10 | 6 | 3 | 0.91 | 0.49 ± 0.15 |
| + state pool | 5 | 5 | 4 | 0.61 | 0.76 ± 0.14 |
| + 3 % weight noise † | 5 | 5 | 4 | 0.87 | 0.67 ± 0.12 |
| + 8 % weight noise | 5 | 5 | 4 | 0.99 | 0.61 ± 0.08 |
| + 15 % weight noise † | 5 | 4 | 2 | 0.98 | 0.54 ± 0.07 |
| OpenAI-ES, σ 0.01 | 5 | 5 | 4 | 0.94 | 0.58 ± 0.07 |
| OpenAI-ES, σ 0.05 | 5 | 5 | 4 | 0.97 | 0.63 ± 0.05 |
| CMA-ES | 5 | 5 | 5 | 0.95 | 0.61 ± 0.02 |

*Flatness: median over forming rules. Score: mean ± sample SD over all seeds. † Added after the main test, descriptive only.*

![Main figure](../results/m13_main/main_figure.png)

*Figure 1. **a** Best-scoring rule of each kind, left running. **b** Every seed. **c** Flatness against drift, forming rules.*

**Flatness is not supported as the explanation, and not ruled out.** Weight noise made rules flatter (one-sided permutation p = 0.002).
More of them lasted (4 of 5 against 3 of 10), but not significantly (p = 0.12). Within training methods, flatness did not track drift
(rho = −0.14, p = 0.48). By the rule fixed in advance, H1 is *undecided*. By this measure flatness is not necessary: the
state-pool rules were the least flat and lasted in 4 of 5 seeds. Lasting did not follow flatness across noise levels either: with 3 % noise rules were no flatter than without, and
4 of 5 lasted; with 15 % they were flatter, and 2 of 5 lasted.

**The starting observation was too strong.** Three pilot seeds of plain backpropagation all failed. Of ten seeds, three last to at least
64 T. Four others never form spots and three form them and lose them. With a state pool or 8 % weight noise, backpropagation gave lasting rules in 4 of 5 seeds, the same count as OpenAI-ES. Losing the pattern is therefore not a general
property of training by gradients.

**Snapshot scores are not enough.** Filtered and thresholded noise, with no dynamics at all, scores 0.62 on spots, as much as
the evolved rules (0.63). Forming, keeping and re-forming a pattern has to be tested directly; 13 of 15 evolved rules for spots, stripes
and labyrinths pass all of these tests. Classical models remain more regular: Gray-Scott scores 0.90 and Swift-Hohenberg 0.87–0.90. The
evolved rules do not need directional inputs: without the two gradient filters, 5 of 5 lasted at a similar fitness (difference +0.008, 95 %
interval −0.10 to +0.11).

## Limits

There are 5 to 10 seeds per condition, one pattern in the persistence study and one network size. Only CMA-ES against plain
backpropagation reaches p < 0.05, without correction for five comparisons. Spots are recognised by an automatic, coarse rule. High-scoring
rules have more score to lose, which affects a relative flatness measure.

## Use of AI

[To be checked and completed by the authors.] An AI coding assistant (Claude, Anthropic) wrote most of the experiment and analysis code,
ran the experiments, proposed the analysis plan, searched the literature and drafted this text. The human authors set the question and the ground rules, approved
the plan, [checked: ...] and take responsibility for the content.

## Availability

Code, all trained rules, every seed and the decision log: https://github.com/Lawl1et-1/morphogen

## References

- Lehman, J., Chen, J., Clune, J., Stanley, K. O. (2018). ES is more than just a traditional finite-difference approximator. *GECCO 2018*.
  https://doi.org/10.1145/3205455.3205474
- Mordvintsev, A., Randazzo, E., Niklasson, E., Levin, M. (2020). Growing neural cellular automata. *Distill*.
  https://doi.org/10.23915/distill.00023
- [References to the authors' related publications, as the call asks.]
