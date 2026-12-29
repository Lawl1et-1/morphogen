"""Before / after: every rule scored with BOTH fitness versions on the same samples.

A rule trained on fitness v3 could look better only because the metric changed, so old and new
rules are compared under v2 and under v3. Three things are measured per rule:

* fitness: the training objective (two snapshots, persistence) on the 16 test inits;
* score:   the snapshot score at T_form, the protocol of M5 (16 other inits), for the pigment
           as it is and binarised at 0.5, like the Gray-Scott columns of m9_fair_baseline;
* morphology and spectrum similarity to smooth and to binarised Gray-Scott.

    python experiments/m9_before_after.py     -> results/m9_before_after/
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from morphogen.analysis import (EvalSpec, GSModel, NCAModel, classify_morphology, describe, formed,
                                normalised_radial_spectrum, permutation_p, score_images,
                                spectrum_similarity)
from morphogen.runs import load_run
from morphogen.stats import mean_sd
from morphogen.utils import RESULTS, get_device, load_json, save_json, seed_everything, update_json

OUT = RESULTS / "m9_before_after"
FIRST = "first rules: CMA-ES, 32 × 400, v2"
NEW = "new rules: OpenAI-ES, 64 × 600, v3"  # setup chosen by the pilot (m9_budget.py)
# target -> {run name: label}; the first entry is the reference ("before")
GROUPS = {
    "spots": {"spots": FIRST, "abl_pop_64": "CMA-ES, 64 × 200, v2",
              "abl_algo_openai_es": "OpenAI-ES, 32 × 400, v2", "spots_b600": NEW,
              "backprop_spots": "backprop, v3",
              "backprop_spots_recover": "backprop, v3, collapse recovery"},
    "stripes": {"stripes": FIRST, "stripes_b600": NEW},
    "labyrinth": {"labyrinth": FIRST, "labyrinth_b600": NEW},
    "flag": {"flag": FIRST, "flag_v3": "gated: CMA-ES, 64 × 600, v3, warm start"},
}


def measure(path, target, dev, gs_spec):
    cfg, nca, task, theta = load_run(path, dev)
    out = {}
    for v in (2, 3):
        task.cfg.fitness_version = v
        r = task.evaluate(theta[None], seed=cfg["eval"]["test_seed"], n_init=cfg["eval"]["n_test_inits"])
        out[f"fitness_v{v}"] = float(r["fitness"][0])
    m = NCAModel(nca, theta, target, T_form=task.cfg.steps + task.cfg.extra_steps)
    x = m.image(formed(m, EvalSpec(size=64, height=32 if target == "flag" else None, n=16)))
    d = describe(x, target)
    out["score_v2"], out["score_v3"] = d["score"], d["score_v3"]
    if target == "flag":
        out.update({k: d[k] for k in ("n_segments", "frac_flag", "min_frac")})
        return out
    b = (x > 0.5).float()
    out["score_bin_v2"] = float(score_images(b, target, version=2).mean())
    out["score_bin_v3"] = float(score_images(b, target, version=3).mean())
    out.update({k: d[k] for k in ("aniso", "euler_density", "wavelength", "bimodality", "fill")})
    out["kind"] = classify_morphology(d["aniso"], d["euler_density"])
    spec, spec_b = normalised_radial_spectrum(x), normalised_radial_spectrum(b)
    out["sim_gs_smooth"] = spectrum_similarity(spec, gs_spec["smooth"])
    out["sim_gs_binarised"] = spectrum_similarity(spec, gs_spec["binarised"])
    out["sim_bin_gs_binarised"] = spectrum_similarity(spec_b, gs_spec["binarised"])
    return out


def ms(v):
    return mean_sd(v)


def tables(res):
    lines = ["| target | rules | seeds | right pattern | fitness v2 | fitness v3 | score v2 | score v3 | "
             "score v2, binarised | spectrum sim. to GS smooth / binarised |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tests = {}
    for t, groups in res.items():
        first = None
        for name, g in groups.items():
            rs = list(g["seeds"].values())
            col = lambda k: [r[k] for r in rs]  # noqa: E731
            if t == "flag":
                ok = f"{sum(r['frac_flag'] >= 0.5 for r in rs)}/{len(rs)} with 3 bands"
                extra = "– | –"
            else:
                ok = f"{sum(r['kind'] == t for r in rs)}/{len(rs)}"
                extra = f"{ms(col('score_bin_v2'))} | {np.mean(col('sim_gs_smooth')):.2f} / {np.mean(col('sim_gs_binarised')):.2f}"
            lines.append(f"| {t} | {g['label']} | {len(rs)} | {ok} | {ms(col('fitness_v2'))} | "
                         f"{ms(col('fitness_v3'))} | {ms(col('score_v2'))} | {ms(col('score_v3'))} | {extra} |")
            if first is None:
                first = rs
            elif len(rs) > 1:
                tests[f"{t}: {name} vs {next(iter(groups))}"] = {
                    k: {"diff": float(np.mean(col(k)) - np.mean([r[k] for r in first])),
                        "p": permutation_p(col(k), [r[k] for r in first])}
                    for k in ("fitness_v2", "fitness_v3", "score_v2", "score_v3")}
    return "\n".join(lines), tests


def figure(res, base):
    pats = [t for t in ("spots", "stripes", "labyrinth") if t in res]
    fig, axes = plt.subplots(1, len(pats), figsize=(4.4 * len(pats), 3.8), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), pats):
        for i, (name, g) in enumerate(res[t].items()):
            y = [r["score_v2"] for r in g["seeds"].values()]
            ax.scatter(np.full(len(y), i) + np.linspace(-0.12, 0.12, len(y)), y, s=26, color="tab:blue", zorder=3)
            ax.hlines(np.mean(y), i - 0.25, i + 0.25, color="tab:blue", lw=2)
        own = base["own_target"][t]
        ax.axhline(own["smooth_v2"]["mean"], color="k", lw=1.2, label="Gray-Scott, smooth")
        ax.axhline(own["binarised_v2"]["mean"], color="k", lw=1.2, ls="--", label="Gray-Scott, binarised")
        ax.set_xticks(range(len(res[t])), [g["label"].replace(": ", ":\n").replace(", ", "\n") for g in res[t].values()], fontsize=7)
        ax.set_title(t)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("pattern score (fitness v2 statistics)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("One dot per seed, bar = mean", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "before_after.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(GROUPS))
    ap.add_argument("--force", action="store_true", help="measure again rules already in results.json")
    a = ap.parse_args()
    seed_everything(0)
    dev = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "results.json"
    res = load_json(f) if f.exists() else {}
    for t in a.targets:
        gs_spec = {}
        if t != "flag":
            m = GSModel(t, dev)
            x = m.image(formed(m, EvalSpec(size=64, n=16)))
            gs_spec = {"smooth": normalised_radial_spectrum(x),
                       "binarised": normalised_radial_spectrum((x > 0.5).float())}
        old, new = res.get(t, {}), {}
        for name, label in GROUPS[t].items():
            seeds = dict(old.get(name, {}).get("seeds", {}))
            for p in sorted((RESULTS / "runs" / name).glob("seed*")):
                if (p / "summary.json").exists() and (a.force or p.name[4:] not in seeds):
                    seeds[p.name[4:]] = measure(p, t, dev, gs_spec)
                    r = seeds[p.name[4:]]
                    print(t, name, p.name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            if seeds:  # labels always come from GROUPS, also for rules measured earlier
                new[name] = {"label": label, "seeds": seeds}
        res = update_json(f, {t: new}, order=GROUPS, digits=5)
    md, tests = tables(res)
    save_json(tests, OUT / "tests.json", digits=4)
    (OUT / "table.md").write_text(md + "\n", encoding="utf-8")
    base = RESULTS / "m9_fair_baseline" / "results.json"
    if base.exists():
        figure(res, load_json(base))
    print(md)
    for k, v in tests.items():
        print(k, {m: (round(d["diff"], 3), round(d["p"], 3)) for m, d in v.items()})


if __name__ == "__main__":
    main()
