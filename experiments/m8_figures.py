"""M8: summary figures for the README.

    python experiments/m8_figures.py

- results/figures/hero.png        classical model vs evolved rules (all seeds), per target
- results/figures/fitness_curves.png  selection fitness vs generation, mean ± std over seeds
- results/figures/emergence_<target>.gif  NCA emergence (best seed), 4 test initial conditions
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch

from morphogen.analysis import GSModel, WolpertModel
from morphogen.runs import frame_of, load_run
from morphogen.utils import RESULTS, get_device, load_json
from morphogen.viz import hstack_frames, label_frame, labels_to_rgb, save_gif, to_rgb, upscale

TARGETS = ("spots", "stripes", "labyrinth", "flag")
OUT = RESULTS / "figures"


def seeds_of(t):
    base = RESULTS / "runs" / t
    return sorted(int(p.name[4:]) for p in base.glob("seed*") if (p / "summary.json").exists())


def hero(dev):
    targets = [t for t in TARGETS if seeds_of(t)]
    ncols = 1 + max(len(seeds_of(t)) for t in targets)
    fig, axes = plt.subplots(len(targets), ncols, figsize=(2.1 * ncols, 2.25 * len(targets) * 0.75 + 0.6),
                             gridspec_kw={"height_ratios": [0.5 if t == "flag" else 1 for t in targets]})
    axes = np.atleast_2d(axes)
    for i, t in enumerate(targets):
        flag = t == "flag"
        m = WolpertModel(dev) if flag else GSModel(t, dev)
        H, W = (32, 64) if flag else (64, 64)
        s = m.run(m.init(1, H, W, 3), m.T_form)
        img = m.image(s)[0]
        axes[i, 0].imshow(labels_to_rgb(img) if flag else to_rgb(img), interpolation="nearest")
        axes[i, 0].set_title(("Wolpert" if flag else "Gray-Scott") + f"\n({m.n_params} params)", fontsize=8)
        axes[i, 0].set_ylabel(t, fontsize=10)
        for j, sd in enumerate(seeds_of(t)):
            _, nca, task, theta = load_run(RESULTS / "runs" / t / f"seed{sd}", dev)
            r = task.evaluate(theta[None], seed=2_000_000, n_init=1, return_states=True)
            sm = load_json(RESULTS / "runs" / t / f"seed{sd}" / "summary.json")
            axes[i, j + 1].imshow(frame_of(nca, r["s_T2"][0, 0], t), interpolation="nearest")
            axes[i, j + 1].set_title(f"NCA seed {sd}\nfitness {sm['test_fitness_mean']:.2f}", fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.suptitle("Classical models (left) vs rules discovered by CMA-ES from pattern statistics "
                 "(one rule per seed, unseen initial noise)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "hero.png", dpi=140)
    plt.close(fig)


def fitness_curves():
    targets = [t for t in TARGETS if seeds_of(t)]
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3), squeeze=False)
    for ax, t in zip(axes[0], targets):
        curves = []
        for sd in seeds_of(t):
            h = load_json(RESULTS / "runs" / t / f"seed{sd}" / "history.json")
            g = np.array(h["gen"]) + 1
            ax.plot(g, h["mean"], color="tab:gray", alpha=0.25, lw=0.8)
            curves.append(np.maximum.accumulate(np.array(h["select_fit"])))
            sel_g = np.array(h["select_gen"]) + 1
        c = np.array(curves)
        ax.plot(sel_g, c.mean(0), color="tab:blue", lw=2, label="best-so-far (held-out inits), mean")
        ax.fill_between(sel_g, c.mean(0) - c.std(0), c.mean(0) + c.std(0), color="tab:blue", alpha=0.2)
        ax.plot([], [], color="tab:gray", alpha=0.5, label="population mean (each seed)")
        ax.set_title(t)
        ax.set_xlabel("generation")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("fitness")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fitness_curves.png", dpi=130)
    plt.close(fig)


def emergence(dev):
    m5 = RESULTS / "m5_compare" / "results.json"
    best = load_json(m5) if m5.exists() else {}
    for t in TARGETS:
        if not seeds_of(t):
            continue
        sd = best.get(t, {}).get("best_seed", seeds_of(t)[0])
        _, nca, task, theta = load_run(RESULTS / "runs" / t / f"seed{sd}", dev)
        g = torch.Generator(device=dev).manual_seed(123)
        s = nca.init_state(1, 4, task.cfg.height, task.cfg.width, generator=g)
        T = task.cfg.steps + task.cfg.extra_steps
        _, rec = nca.rollout(theta[None], s, T, record=list(range(0, T + 1, 4)), generator=g)
        frames = []
        for tt in sorted(rec):
            tiles = [upscale(frame_of(nca, rec[tt][0, b], t), 2) for b in range(4)]
            frames.append(label_frame(hstack_frames(tiles), f"{t}: evolved rule (seed {sd}), 4 random starts, step {tt}"))
        save_gif(frames, OUT / f"emergence_{t}.gif", fps=15)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    hero(dev)
    fitness_curves()
    emergence(dev)
    print("figures written to", OUT)
