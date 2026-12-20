"""M7: ablations on the spots target (5 seeds each, same evaluation budget = 12,800 rule
evaluations per run unless the ablation *is* the budget split).

    python experiments/m7_ablations.py            # run everything missing, then tabulate
    python experiments/m7_ablations.py --only channels_4 algo_ga
    python experiments/m7_ablations.py --table    # only rebuild table/plot

The baseline row reuses results/runs/spots (C=8, 3x3, fire rate 0.5, CMA-ES, pop 32 x 400).
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from morphogen.runs import aggregate, run_one
from morphogen.utils import RESULTS, load_config, load_json, save_json, set_by_path

ABLATIONS = {
    # name: (group, label, overrides)
    "channels_4": ("channels", "C = 4", {"nca.channels": 4}),
    "channels_16": ("channels", "C = 16", {"nca.channels": 16}),
    "neigh_5": ("neighbourhood", "5x5 perception", {"nca.neighbourhood": 5}),
    "deterministic": ("update", "fire rate 1.0 (synchronous)", {"nca.fire_rate": 1.0}),
    "algo_openai_es": ("algorithm", "OpenAI-ES", {"evo.algo": "openai_es", "evo.sigma": 0.05,
                                                  "evo.algo_kwargs": {"lr": 0.03}}),
    "algo_ga": ("algorithm", "GA", {"evo.algo": "ga"}),
    "pop_16": ("population", "pop 16 x 800 gen", {"evo.popsize": 16, "evo.generations": 800}),
    "pop_64": ("population", "pop 64 x 200 gen", {"evo.popsize": 64, "evo.generations": 200}),
}
BASELINE = ("baseline", "C=8, 3x3, fire 0.5, CMA-ES, pop 32 x 400")
OUT = RESULTS / "m7_ablations"


def cfg_for(name):
    cfg = load_config("configs/spots.yaml")
    for k, v in ABLATIONS[name][2].items():
        cfg = set_by_path(cfg, k, v)
    cfg["name"] = f"abl_{name}"
    return cfg


def table():
    base_cfg = load_config("configs/spots.yaml")
    rows = []
    agg = aggregate(base_cfg, base_cfg["seeds"])
    if agg:
        rows.append(("baseline", BASELINE[1], agg))
    for name, (group, label, _) in ABLATIONS.items():
        cfg = cfg_for(name)
        a = aggregate(cfg, cfg["seeds"])
        if a:
            rows.append((group, label, a))
    if not rows:
        return
    out = []
    md = ["| group | variant | seeds | test fitness (mean ± std) | per seed | min/run |",
          "|---|---|---|---|---|---|"]
    for group, label, a in rows:
        per = ", ".join(f"{v:.2f}" for v in a["per_seed"].values())
        md.append(f"| {group} | {label} | {a['n_seeds']} | {a['test_fitness_mean']:.3f} ± "
                  f"{a['test_fitness_std']:.3f} | {per} | {a['wall_time_min_mean']:.1f} |")
        out.append({"group": group, "label": label, **a})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablations.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(out, OUT / "ablations.json")
    # plot: dots per seed + mean ± std
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    for i, (group, label, a) in enumerate(rows):
        vals = np.array(list(a["per_seed"].values()))
        ax.scatter(vals, np.full(len(vals), i), color="tab:blue", alpha=0.6, s=18)
        ax.errorbar(vals.mean(), i, xerr=vals.std(), color="k", capsize=3, marker="|", ms=12)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{g}: {l}" for g, l, _ in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("test fitness (16 held-out initial conditions), dots = seeds")
    ax.set_title("Ablations on the spots target")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ablations.png", dpi=130)
    plt.close(fig)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    if not args.table:
        for name in (args.only or ABLATIONS):
            cfg = cfg_for(name)
            for s in cfg["seeds"]:
                run_one(cfg, s)
    table()


if __name__ == "__main__":
    main()
