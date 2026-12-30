# MORPHOGEN: which training makes a self-organised pattern last?

<a href="https://lawl1et-1.github.io/morphogen/"><img src="results/figures/demo_preview.gif" width="560" alt="The interactive demo: evolved rules (left) and Gray-Scott (right) growing spots, stripes and labyrinths from noise"></a>

**[Live interactive demo](https://lawl1et-1.github.io/morphogen/)**: evolved rules next to Gray-Scott, in the browser (English / French).

## Question

A neural cellular automaton (NCA) is a small network that every cell of a grid applies to its 3 × 3 neighbourhood. The one used
here has 656 parameters and 8 channels, and it learns to grow spots, stripes or labyrinths from noise. The training score only
uses pattern statistics (wavelength, shape counts, anisotropy, fill), never a target image.

A rule is only scored up to one formation time T (256 updates) and shortly after. **Which rules still have their pattern when they
are left running much longer, and why?** The hypothesis, H1, was that evolution strategies find flatter regions of weight space
and that flatness makes patterns last.

![Main figure](results/m13_main/main_figure.png)

*Spot rules left running to 16 T. **a** The best-scoring rule of each kind, chosen by its score at 1 T. **b** Every trained seed.
**c** Flatness against drift, for rules that form spots. Backprop seed 5 passes the automatic spot label but
looks closer to a labyrinth. Made by `experiments/m13_figure.py`.*

## Findings

**1. Losing the pattern is not a general property of backpropagation.** With a state pool, or with 3 % or 8 % weight noise, rules
trained by backpropagation last as often as those from OpenAI-ES; with 15 % noise only 2 of 5 do. "Lasts" means that at least
12 of 16 starts from noise show spots at 1 T and still do at 16 T.

| training, spots, same network | seeds | form spots | form and last | score at 1 T | flatness |
|---|---|---|---|---|---|
| backpropagation | 10 | 6 | **3** | 0.49 ± 0.15 | 0.91 |
| backpropagation + state pool | 5 | 5 | **4** | 0.76 ± 0.14 | 0.61 |
| backpropagation + 3 % weight noise † | 5 | 5 | **4** | 0.67 ± 0.12 | 0.87 |
| backpropagation + 8 % weight noise | 5 | 5 | **4** | 0.61 ± 0.08 | 0.99 |
| backpropagation + 15 % weight noise † | 5 | 4 | **2** | 0.54 ± 0.07 | 0.98 |
| OpenAI-ES, σ 0.01 | 5 | 5 | **4** | 0.58 ± 0.07 | 0.94 |
| OpenAI-ES, σ 0.05 | 5 | 5 | **4** | 0.63 ± 0.05 | 0.97 |
| CMA-ES | 5 | 5 | **5** | 0.61 ± 0.02 | 0.95 |

Score: v2, mean ± sample SD over all seeds. Flatness: share of the score kept under 8 % weight noise, median over forming rules.
† Added after the main test, descriptive only; not in the figure or in any p-value.
The samples are small: only CMA-ES against plain backpropagation has p < 0.05 (Fisher, p = 0.026, one of five comparisons, not
corrected). An early pilot with 3 seeds suggested that backpropagation always loses the pattern. With 10 seeds that is wrong.

**2. Flatness is not shown to be the reason. H1 is undecided.** Weight noise did make rules flatter (p = 0.002), and more of them
last (4 of 5 against 3 of 10), but this is not significant (p = 0.12), and within training methods flatness does not track drift
(rho = −0.14, p = 0.48). The state-pool rules are the least flat of all and still last in 4 of 5 seeds, so by this
measure flatness is not necessary. Nor does lasting follow flatness across noise levels: 3 % noise gives rules no flatter than
plain backpropagation, and 4 of 5 last; 15 % gives flatter rules, and 2 of 5 last.

**3. Evolved rules form, keep and re-form patterns from local dynamics; the snapshot score alone does not show this.** Filtered,
thresholded noise that never went through any dynamics scores 0.62 / 0.78 / 0.71 on spots / stripes / labyrinths; the evolved
rules score 0.63 / 0.74 / 0.66. The evidence is in the dynamics: 13 of 15 evolved rules form the pattern from noise, keep it to
16 T, re-form it after damage and work on larger grids. A static image cannot form or re-form anything.

**4. Classical models still make more regular patterns.** Gray-Scott scores 0.90 on spots, and the Swift-Hohenberg equation,
with no training, 0.87–0.90. Among evolved rules, those without gradient inputs do as well as the full network (test fitness difference
+0.008, 95 % interval −0.10 to +0.11) and 5 of 5 last. Rules limited to reaction plus diffusion score far lower when evolved
(0.19–0.22 against 0.38–0.57), but a hand-built one reaches 0.45: the search fails there, not the rule type.

All tables, negative results and open questions of this study are in [docs/final_report.md](docs/final_report.md). Everything else, including the first round, the ablations, the French flag and what the evolved rules compute, is in
[docs/results.md](docs/results.md).

## Limitations

- **Small samples.** 5 to 10 seeds per condition. With these counts only very large differences can be significant.
- **One pattern, one network size, one machine.** The persistence study uses spots only.
- **"Shows spots" is a coarse, automatic label.** Some rules that pass still draw ragged or elongated blobs (backprop seed 7
  scores only 0.44), and backprop seed 5 passes although it looks closer to a labyrinth. The score is therefore reported next to it.
- **The flatness measure is relative to each rule's own score**, so high-scoring rules have more to lose. It is one of several
  possible definitions, close to that of Lehman et al. (2018).
- **How a pattern is lost was studied in one pair of rules only.** In that pair the visible pigment drifts before the hidden
  channels, and no checkerboard grows first ([DECISIONS.md](DECISIONS.md), M15).
- **The score was repaired** after evolution exploited earlier versions. The failed versions are kept in `results/runs/`.
- More in [docs/results.md](docs/results.md#5-limitations).

## Related work

That NCAs trained to a fixed time may not last, and that a state pool helps, is known from *Growing Neural Cellular Automata*
(Mordvintsev et al. 2020). That evolution strategies prefer weights that tolerate noise is known from Lehman et al. (2018).
Kvalsund and Stovold (2026) study the long-run stability of NCA patterns. What is added here is a comparison of evolution and
backpropagation on whether patterns last, a direct test of the flatness explanation, and a static-image control.
Details, and how much of each paper was read: [docs/related_work.md](docs/related_work.md).

## Quick start

```powershell
git clone https://github.com/Lawl1et-1/morphogen.git
cd morphogen
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
$env:PYTHONUTF8=1
.venv\Scripts\python -m pytest -q
.venv\Scripts\python experiments\rebuild_figures.py    # the figures from the saved results, no training
.venv\Scripts\python -u experiments\evolve.py --config configs\spots.yaml --seeds 0 --name quickstart --set evo.generations=20
```

The last command is a smoke test (about 5 minutes on a laptop CPU), not a reproduction. On Linux or macOS use `.venv/bin/` and
`export PYTHONUTF8=1`. Every command behind the results is in [docs/reproduce.md](docs/reproduce.md).

## Where things are

| | |
|---|---|
| [docs/results.md](docs/results.md) | full results of the earlier rounds |
| [docs/method.md](docs/method.md), [docs/fitness.md](docs/fitness.md) | network, search and score |
| [DECISIONS.md](DECISIONS.md) | pre-registered plans, changes and every failure |
| [results/m13_main/table.md](results/m13_main/table.md) | the persistence study, every seed |
| [docs/reproduce.md](docs/reproduce.md) | all commands and the repository layout |
| [docs/alife2027_summary.md](docs/alife2027_summary.md) | draft of a 2-page summary |

## License

MIT, see [LICENSE](LICENSE).
