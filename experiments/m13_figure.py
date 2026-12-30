"""Main figure: which spot rules keep their pattern, and does flatness go with it?

    python experiments/m13_figure.py     # from saved measurements and saved rules, about 1 min
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from m13_analyse import COND  # noqa: E402

from morphogen.analysis import EvalSpec, NCAModel, formed  # noqa: E402
from morphogen.runs import load_run  # noqa: E402
from morphogen.utils import RESULTS, get_device, load_json, seed_everything  # noqa: E402

SRC = OUT = RESULTS / "m13_main"
SHOW = (("backprop_spots", False), ("backprop_spots", True), ("backprop_pool", True), ("backprop_noise08", True), ("spots_b600", True))
NAMES = {"backprop_spots": "backprop", "backprop_pool": "backprop\n+ state pool",
         "backprop_noise08": "backprop\n+ weight noise", "spots_oes_s001": "OpenAI-ES\nσ 0.01",
         "spots_b600": "OpenAI-ES\nσ 0.05", "spots_cma_b600": "CMA-ES"}
COLOUR = {"backprop_spots": "#c0392b", "backprop_noise08": "#e08a1e", "backprop_pool": "#8e5ea2",
          "spots_oes_s001": "#5dade2", "spots_b600": "#1f618d", "spots_cma_b600": "#148f77"}
TIMES = (1, 4, 16)


def best(S, run, keeps):
    """Among the forming rules of a run that keep (or lose) their pattern: highest score at 1 T."""
    g = [k for k, s in S.items() if k.split("/")[0] == run and s["forms"] and bool(s["keeps16"]) == keeps]
    return max(g, key=lambda k: S[k]["score"]["1"]) if g else None


def main():
    seed_everything(0)
    dev, S, P = get_device(), load_json(SRC / "summary.json"), load_json(SRC / "persist.json")
    runs = [r for r in NAMES if r in COND and any(k.startswith(r + "/") for k in S)]
    fig = plt.figure(figsize=(12.5, 8), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.6])
    shown = [(r, best(S, r, keeps), "keeps" if keeps else "loses") for r, keeps in SHOW]
    shown = [x for x in shown if x[1]]
    ax = left.subplots(len(shown), len(TIMES), squeeze=False)
    for i, (run, key, what) in enumerate(shown):
        sd = key.split("/")[1]
        _, nca, task, theta = load_run(RESULTS / "runs" / run / f"seed{sd}", dev)
        T = task.cfg.steps + task.cfg.extra_steps
        m, done = NCAModel(nca, theta, "spots", T_form=T), 1
        with torch.no_grad():
            s = formed(m, EvalSpec(size=64, n=1))
            for j, k in enumerate(TIMES):
                if k > done:
                    s, done = m.run(s, (k - done) * T), k
                ax[i, j].imshow(m.image(s)[0].cpu().numpy(), cmap="magma", vmin=0, vmax=1)
                ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
                if i == 0:
                    ax[i, j].set_title(f"{k} T", fontsize=9)
        ax[i, 0].set_ylabel(f"{NAMES[run]}\nseed {sd}, {what}", fontsize=8)
    left.suptitle("a  Best-scoring rule of each kind, left running", fontsize=10)
    b, c = right.subplots(2, 1)
    for i, run in enumerate(runs):
        ks = [k for k in S if k.split("/")[0] == run]
        for j, k in enumerate(ks):
            y = [float(np.mean(P[k]["times"][t]["right"])) for t in ("1", "16")]
            x = i + (j - (len(ks) - 1) / 2) * 0.075
            b.plot([x, x], y, color=COLOUR[run], lw=1, alpha=0.5)
            b.plot(x, y[0], "o", mfc="white", mec=COLOUR[run], ms=5)
            b.plot(x, y[1], "o", color=COLOUR[run], ms=5)
    b.axhline(0.75, color="k", ls="--", lw=0.8)
    b.set_xticks(range(len(runs)), [NAMES[r] for r in runs], fontsize=8)
    b.set_ylabel("share of 16 starts\nwith a spot pattern", fontsize=8)
    b.set_title("b  Every seed: open = 1 T, filled = 16 T, dashed = threshold", fontsize=10, loc="left")
    for run in runs:
        g = [s for k, s in S.items() if k.split("/")[0] == run and s["forms"]]
        c.plot([s["flat0.08"] for s in g], [s["drift"] for s in g], "o", color=COLOUR[run],
               label=NAMES[run].replace("\n", " "))
    c.set_yscale("log")
    c.set_xlabel("flatness: score kept under 8 % weight noise (forming rules)", fontsize=8)
    c.set_ylabel("drift per T (log)", fontsize=8)
    c.set_title("c  Flatness against drift", fontsize=10, loc="left")
    c.legend(fontsize=7, ncol=2)
    for a in (b, c):
        a.tick_params(labelsize=8)
        a.grid(alpha=0.25)
    fig.savefig(OUT / "main_figure.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
