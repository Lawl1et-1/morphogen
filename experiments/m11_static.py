"""M11.1 + M11.2: does a static filtered-noise image score like the evolved rules, and which
regularity metrics (never used for training) tell them apart? Protocol: DECISIONS.md, M11.

    python experiments/m11_static.py        # about 1 min on a GPU -> results/m11_static/
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from morphogen.analysis import classify_morphology, permutation_p, score_images
from morphogen.baselines import GS_PRESETS, GrayScottParams, gray_scott_init, gray_scott_step, gray_scott_visible
from morphogen.fitness import pattern_stats
from morphogen.regularity import null_patterns, regularity
from morphogen.runs import load_run
from morphogen.stats import bootstrap_ci, holm, mean_sd
from morphogen.utils import RESULTS, get_device, save_json, seed_everything

OUT = RESULTS / "m11_static"
TARGETS = ("spots", "stripes", "labyrinth")
BANDS = (0.05, 0.1, 0.2, 0.3)
FILLS = {"spots": (0.2, 0.25, 0.3, 0.35, 0.4), "stripes": (0.4, 0.45, 0.5), "labyrinth": (0.4, 0.45, 0.5)}
PILOT = {"spots": 0.63, "stripes": 0.78, "labyrinth": 0.71}
# better = the side on which Gray-Scott lies is read from the data, not assumed
METRICS = {"spots": ("area_cv", "aspect", "nn_cv", "peak_power"),
           "stripes": ("width_cv", "peak_power"), "labyrinth": ("width_cv", "peak_power")}


def rule_groups(target):
    g = {"first": target, "new": f"{target}_b600"}
    if target == "spots":
        g |= {"backprop": "backprop_spots", "backprop+recovery": "backprop_spots_recover"}
    return {k: sorted((RESULTS / "runs" / v).glob("seed[0-9]")) for k, v in g.items()}


def load_all(dev):
    """[(target, group, seed)], thetas (P, n), nca. All pattern rules share one architecture."""
    keys, th, nca = [], [], None
    for t in TARGETS:
        for g, paths in rule_groups(t).items():
            for p in paths:
                _, nca, _, theta = load_run(p, dev)
                keys.append((t, g, p.name[4:]))
                th.append(theta)
    return keys, torch.as_tensor(np.stack(th), dtype=torch.float32), nca


def gs_batch(n, L, dev, seed=7):
    """The three Gray-Scott presets as one batch: params with (3n, 1, 1) tensors, initial state."""
    col = lambda k: torch.tensor([getattr(GS_PRESETS[t], k) for t in TARGETS], device=dev).repeat_interleave(n)[:, None, None]  # noqa: E731
    p = GrayScottParams(**{k: col(k) for k in ("F", "k", "Du", "Dv", "ax_u", "ax_v")})
    s = gray_scott_init(n, L, torch.Generator(device=dev).manual_seed(seed), dev)
    return p, s.repeat(3, 1, 1, 1)


def summary(x, t):
    st = pattern_stats(x, 11.5)
    b = (x > 0.5).float()
    return {"v2": float(score_images(x, t).mean()), "v3": float(score_images(x, t, version=3).mean()),
            "v2_bin": float(score_images(b, t).mean()),
            "kind": classify_morphology(float(st["aniso"].mean()), float(st["euler_density"].mean())),
            **regularity(x, t)}


def null_scan(t, L):
    sd = 0.25 if t == "stripes" else None
    grid = {}
    for bw, f in itertools.product(BANDS, FILLS[t]):
        x = null_patterns(64, L, bw, f, angle_sd=sd, seed=1)
        grid[f"{bw}/{f}"] = {"v2": float(score_images(x, t).mean()), "v3": float(score_images(x, t, version=3).mean())}
    best = max(grid, key=lambda k: grid[k]["v2"])
    bw, f = map(float, best.split("/"))
    fresh = null_patterns(64, L, bw, f, angle_sd=sd, seed=2)
    batches = [summary(null_patterns(16, L, bw, f, angle_sd=sd, seed=10 + i), t) for i in range(5)]
    return {"scan": grid, "best": best, "best_fresh": summary(fresh, t), "batches": batches}


def main():
    seed_everything(0)
    dev = get_device()
    keys, th, nca = load_all(dev)
    res = {"null": {}, "rules": {}, "gs": {}, "gs_binarised": {}}
    for L in (96, 64):
        res["null"][L] = {t: null_scan(t, L) for t in TARGETS}
        g = torch.Generator(device=dev).manual_seed(7)
        s, _ = nca.rollout(th, nca.init_state(len(keys), 16, L, generator=g), 256, generator=g)
        x = nca.visible(s)
        res["rules"][L] = {}
        for i, (t, grp, sd) in enumerate(keys):
            res["rules"][L].setdefault(t, {}).setdefault(grp, {})[sd] = summary(x[i], t)
        p, u = gs_batch(16, L, dev)
        v = gray_scott_visible(gray_scott_step(u, p, 6000))
        res["gs"][L] = {t: summary(v[16 * i:16 * i + 16], t) for i, t in enumerate(TARGETS)}
        res["gs_binarised"][L] = {t: summary((v[16 * i:16 * i + 16] > 0.5).float(), t) for i, t in enumerate(TARGETS)}
        print(f"L={L} done", flush=True)
    res["reproduction"] = {t: {"pilot": PILOT[t], "here": res["null"][96][t]["best_fresh"]["v2"],
                               "ok": abs(res["null"][96][t]["best_fresh"]["v2"] - PILOT[t]) <= 0.03} for t in TARGETS}

    # M11.2 decision rule
    R, tests, raw = res["rules"][96], {}, {}
    for t in TARGETS:
        for m in METRICS[t]:
            raw.setdefault(m, {})[t] = permutation_p([r[m] for r in R[t]["new"].values()],
                                                     [b[m] for b in res["null"][96][t]["batches"]])
    for m, ps in raw.items():
        adj = holm(ps)
        for t in ps:
            new = np.mean([r[m] for r in R[t]["new"].values()])
            nul = np.mean([b[m] for b in res["null"][96][t]["batches"]])
            gs = res["gs_binarised"][96][t][m]
            side = (new - nul) * (gs - nul) > 0
            tests[f"{t}/{m}"] = {"new": new, "null": nul, "gs_binarised": gs, "p": ps[t], "p_holm": adj[t],
                                 "towards_gs": bool(side), "separates": bool(adj[t] < 0.05 and side)}
    res["tests"] = tests
    save_json(res, OUT / "results.json", digits=4)

    lines = ["## Snapshot score, one row per group", "",
             "| target | group | v2, 96 | per seed | 95 % CI | v3, 96 | v2 binarised, 96 | v2, 64 |", "|---|---|---|---|---|---|---|---|"]
    for t in TARGETS:
        for name, key in (("Gray-Scott", "gs"), ("Gray-Scott, binarised", "gs_binarised")):
            a, b = res[key][96][t], res[key][64][t]
            lines.append(f"| {t} | {name} | {a['v2']:.2f} | | | {a['v3']:.2f} | {a['v2_bin']:.2f} | {b['v2']:.2f} |")
        n9, n6 = res["null"][96][t], res["null"][64][t]
        lines.append(f"| {t} | **static null** ({n9['best']}) | {n9['best_fresh']['v2']:.2f} | | | {n9['best_fresh']['v3']:.2f} | "
                     f"{n9['best_fresh']['v2_bin']:.2f} | {n6['best_fresh']['v2']:.2f} |")
        for grp, rs in R[t].items():
            c = lambda k, L=96: [r[k] for r in res["rules"][L][t][grp].values()]  # noqa: E731
            lo, hi = bootstrap_ci(c("v2"))
            lines.append(f"| {t} | {grp} | {mean_sd(c('v2'))} | {', '.join(f'{v:.2f}' for v in c('v2'))} | {lo:.2f}-{hi:.2f} | "
                         f"{mean_sd(c('v3'))} | {mean_sd(c('v2_bin'))} | {mean_sd(c('v2', 64))} |")
    lines += ["", "## Regularity at 96 x 96, binarised (per seed)", "", "| target | metric | Gray-Scott | first | new | backprop | backprop+recovery | null | "
              "p (new vs null) | Holm p | separates |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, d in tests.items():
        t, m = k.split("/")
        cell = lambda g: ", ".join(f"{r[m]:.2f}" for r in R[t][g].values()) if g in R[t] else ""  # noqa: E731
        verdict = "yes" if d["separates"] else ("wrong direction" if d["p_holm"] < 0.05 else "no")
        lines.append(f"| {t} | {m} | {d['gs_binarised']:.2f} | {cell('first')} | {cell('new')} | {cell('backprop')} | {cell('backprop+recovery')} | "
                     f"{d['null']:.2f} | {d['p']:.3f} | {d['p_holm']:.3f} | {verdict} |")
    lines += ["", "Area CV without the 4 px limit: new " + ", ".join(f"{r['area_cv_all']:.2f}" for r in R["spots"]["new"].values())
              + f"; null {np.mean([b['area_cv_all'] for b in res['null'][96]['spots']['batches']]):.2f}; "
              f"Gray-Scott {res['gs_binarised'][96]['spots']['area_cv_all']:.2f}", "", f"Reproduction of the pilot: {res['reproduction']}"]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
