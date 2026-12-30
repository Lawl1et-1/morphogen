"""M5: evolved NCA rules vs classical models.

For every target and every evolved seed (and for the matching classical model):
pattern statistics, spectrum similarity, robustness to the initial noise (spread over 16
inits), one-shot noise perturbation, damage/regrowth, persistence (8 x T_form), bigger grids
(128, 256 for patterns; width 96/128 for the flag), number of parameters.

    python experiments/m5_compare.py [--targets spots stripes labyrinth flag] [--quick]
    python experiments/m5_compare.py --suffix _b600 --out m5_compare_b600   # new rules

Gray-Scott is evaluated twice: smooth, and thresholded at 0.5 (the evolved pigment is almost
black and white). Several targets can run in parallel, one process per target.
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from morphogen.analysis import (EvalSpec, GSModel, NCAModel, WolpertModel, damage_test, describe,
                                formed, long_run_test, normalised_radial_spectrum,
                                perturb_test, score_images, spectrum_similarity)
from morphogen.runs import load_run
from morphogen.stats import sd
from morphogen.utils import RESULTS, get_device, load_json, seed_everything, update_json
from morphogen.viz import (hstack_frames, label_frame, labels_to_rgb, montage, save_gif, to_rgb,
                           upscale)

OUT = RESULTS / "m5_compare"
TARGETS = ("spots", "stripes", "labyrinth", "flag")


def rgb(model, img):
    return labels_to_rgb(img) if model.target == "flag" else to_rgb(img)


def evaluate_model(model, target, quick=False):
    flag = target == "flag"
    spec = EvalSpec(size=64, height=32 if flag else None, n=8 if quick else 16)
    s = formed(model, spec)
    img = model.image(s)
    res = {"name": model.name, "n_params": model.n_params, "T_form": model.T_form}
    res["stats_L64"] = describe(img, target)
    sc = score_images(img, target)
    res["init_robustness"] = {"score_mean": float(sc.mean()), "score_std": float(sc.std()),
                              "score_min": float(sc.min()),
                              "frac_above_half_mean": float((sc > 0.5 * sc.mean()).float().mean())}
    if not flag:
        res["spectrum"] = normalised_radial_spectrum(img).tolist()
    res["long_run"] = long_run_test(model, s, mults=(2, 4) if quick else (2, 4, 8))
    res["perturb"] = perturb_test(model, s)
    dmg, states = damage_test(model, s, mults=(0.25, 0.5, 1, 2, 4) if not quick else (0.5, 1))
    res["damage"] = dmg
    # bigger grids
    res["big"] = {}
    sizes = (128,) if quick else (128, 256)
    for L in sizes:
        sp = EvalSpec(size=L, height=32 if flag else None, n=4)
        if flag:
            sp = EvalSpec(size=L * 3 // 4 if L == 128 else L // 2, height=32, n=4)  # width 96, 128
        sL = formed(model, sp, T=model.T_form * (2 if not flag and L > 128 else 1))
        res["big"][str(sp.size)] = describe(model.image(sL), target)
    return res, s, states


def damage_gif(models, target, path, mode="rest", mult=2):
    """Side-by-side regeneration GIF: formed -> damage -> relax for mult*T_form,
    one column per model. mode 'rest' erases to the rest state, 'reseed' re-seeds."""
    cols = []
    for m in models:
        flag = target == "flag"
        H, W = (32, 64) if flag else (96, 96)
        s = m.init(1, H, W, 5)
        s = m.run(s, m.T_form)
        img = m.image(s)
        if flag:
            box = (0, H, W // 3, 2 * W // 3)
        else:
            a = W // 2
            box = ((H - a) // 2, (H + a) // 2, (W - a) // 2, (W + a) // 2)
        sd = m.erase(s, *box) if mode == "rest" else m.reseed(s, *box)
        every = max(1, mult * m.T_form // 48)
        _, fr = m.frames(sd, mult * m.T_form, every)
        seq = [(m.image(s), "formed")] * 6 + [(m.image(sd), "damaged")] * 6 + \
              [(m.image(f), f"{(i + 1) * every / m.T_form:.2f} T") for i, f in enumerate(fr)]
        cols.append([label_frame(upscale(rgb(m, im[0]), 3), f"{m.name}: {cap}") for im, cap in seq])
    n = min(len(c) for c in cols)
    frames = [hstack_frames([c[i] for c in cols]) for i in range(n)]
    save_gif(frames, path, fps=12)


def emergence_side_by_side(models, target, path):
    cols = []
    for m in models:
        flag = target == "flag"
        H, W = (32, 64) if flag else (96, 96)
        s = m.init(1, H, W, 3)
        every = max(1, m.T_form // 50)
        _, fr = m.frames(s, m.T_form, every)
        seq = [m.image(s)] + [m.image(f) for f in fr]
        cols.append([label_frame(upscale(rgb(m, im[0]), 3), f"{m.name}") for im in seq])
    n = min(len(c) for c in cols)
    save_gif([hstack_frames([c[i] for c in cols]) for i in range(n)], path, fps=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--suffix", default="", help="analyse runs/<target><suffix>, e.g. _b600")
    ap.add_argument("--out", default=None, help="output folder under results/")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = RESULTS / args.out
    seed_everything(0)
    dev = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    allres = load_json(OUT / "results.json") if (OUT / "results.json").exists() else {}
    for target in args.targets:
        base = RESULTS / "runs" / (target + args.suffix)
        seeds = sorted(int(p.name[4:]) for p in base.glob("seed*") if (p / "summary.json").exists())
        if not seeds:
            print(f"no runs for {target}")
            continue
        classical = WolpertModel(dev) if target == "flag" else GSModel(target, dev)
        res_t = {"classical": None, "nca": {}}
        r, s_c, st_c = evaluate_model(classical, target, args.quick)
        res_t["classical"] = r
        d = r["damage"]
        print(f"[{target}] classical score {r['stats_L64']['score']:.3f} window before "
              f"{d['window_before']:.2f} rest x1 {d['rest_window_x1']:.2f} t80 {d['rest_t80']}"
              f" reseed x1 {d['reseed_window_x1']:.2f}")
        if target != "flag":
            r, _, _ = evaluate_model(GSModel(target, dev, binarised=True), target, args.quick)
            r["spectrum_similarity_to_classical"] = spectrum_similarity(
                np.array(r["spectrum"]), np.array(res_t["classical"]["spectrum"]))
            res_t["classical_binarised"] = r
            print(f"[{target}] classical, binarised: score {r['stats_L64']['score']:.3f}")
        best_seed, best_score, nca_models = None, -1, {}
        for sd in seeds:
            cfg, nca, task, theta = load_run(base / f"seed{sd}", dev)
            T = task.cfg.steps + task.cfg.extra_steps
            m = NCAModel(nca, theta, target, T_form=T)
            m.name = f"NCA seed {sd}"
            r, _, _ = evaluate_model(m, target, args.quick)
            if target != "flag":
                r["spectrum_similarity_to_classical"] = spectrum_similarity(
                    np.array(r["spectrum"]), np.array(res_t["classical"]["spectrum"]))
                r["spectrum_similarity_to_binarised"] = spectrum_similarity(
                    np.array(r["spectrum"]), np.array(res_t["classical_binarised"]["spectrum"]))
            res_t["nca"][str(sd)] = r
            nca_models[sd] = m
            d = r["damage"]
            print(f"[{target}] seed {sd}: score {r['stats_L64']['score']:.3f} window before "
                  f"{d['window_before']:.2f} rest x1 {d['rest_window_x1']:.2f} t80 {d['rest_t80']}"
                  f" reseed x1 {d['reseed_window_x1']:.2f}")
            if r["stats_L64"]["score"] > best_score:
                best_seed, best_score = sd, r["stats_L64"]["score"]
        res_t["best_seed"] = best_seed
        allres = update_json(OUT / "results.json", {target: res_t}, order=TARGETS)
        # visuals: best NCA seed vs classical
        bm = nca_models[best_seed]
        bm.name = "evolved NCA"
        emergence_side_by_side([bm, classical], target, OUT / f"emergence_{target}.gif")
        damage_gif([bm, classical], target, OUT / f"regeneration_{target}.gif", "rest")
        damage_gif([bm, classical], target, OUT / f"regeneration_reseed_{target}.gif", "reseed")
    make_tables(allres)


def _ms(vals):
    v = np.array(vals, float)
    return f"{v.mean():.2f} ± {sd(v):.2f}"


def _t80(v):
    v = np.array(v, float)
    if np.isinf(v).all():
        return "> 4"
    med = np.median(v)
    return ("> 4" if np.isinf(med) else f"{med:g}") + (f" ({np.isinf(v).sum()} never)" if np.isinf(v).any() else "")


def make_tables(allres):
    """Markdown + PNG comparison tables."""
    lines = ["| target | model | #params | score (L=64) | wavelength | spectrum sim. | "
             "score std over inits | persistence (8T) | erased window regrown at 1T | "
             "time to 80 % regrowth (median, T) | re-seeded window at 1T | noise σ=1 recovered | "
             "bigger grid score |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows_png = []
    for target, rt in allres.items():
        c = rt["classical"]
        ncas = list(rt["nca"].values())
        big_key = lambda r: max(r["big"], key=int)  # noqa: E731

        def row(name, rs, nparams):
            st = [r["stats_L64"]["score"] for r in rs]
            wl = [r["stats_L64"].get("wavelength", np.nan) for r in rs]
            sim = [r.get("spectrum_similarity_to_classical", np.nan) for r in rs]
            sd = [r["init_robustness"]["score_std"] for r in rs]
            lr = [list(r["long_run"].values())[-1] for r in rs]
            dm = [r["damage"]["rest_window_x1"] / max(r["damage"]["window_before"], 1e-9) for r in rs]
            dr = [r["damage"]["reseed_window_x1"] / max(r["damage"]["window_before"], 1e-9) for r in rs]
            t80 = [r["damage"]["rest_t80"] for r in rs]
            pt = [r["perturb"]["sigma_1.0"]["recovered"] for r in rs]
            bg = [r["big"][big_key(r)]["score"] for r in rs]
            cells = [target, name, str(nparams), _ms(st),
                     _ms(wl) if not np.isnan(wl).all() else "–",
                     _ms(sim) if not np.isnan(sim).all() else "–",
                     _ms(sd), _ms(lr), _ms(dm), _t80(t80), _ms(dr), _ms(pt),
                     f"{_ms(bg)} (L={big_key(rs[0])})"]
            return cells

        r1 = row(c["name"], [c], c["n_params"])
        r1[5] = "1 (ref)" if target != "flag" else "–"
        r2 = row(f"NCA ({len(ncas)} seeds)", ncas, ncas[0]["n_params"])
        rows = [r1, r2]
        if "classical_binarised" in rt:
            b = rt["classical_binarised"]
            rows.insert(1, row(b["name"], [b], b["n_params"]))
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
            rows_png.append(r)
    md = "\n".join(lines)
    (OUT / "comparison.md").write_text(md + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(19, 0.45 * len(rows_png) + 1))
    ax.axis("off")
    hdr = ["target", "model", "#params", "score L=64", "wavelength", "spec. sim.", "std/inits",
           "persist 8T", "erased@1T", "t80 (T)", "reseeded@1T", "noise rec.", "bigger grid"]
    tb = ax.table(cellText=rows_png, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.4)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)
    # spectra plot
    pats = [t for t in allres if t != "flag"]
    if pats:
        fig, axes = plt.subplots(1, len(pats), figsize=(4.5 * len(pats), 3.4))
        axes = np.atleast_1d(axes)
        for ax, t in zip(axes, pats):
            k = np.arange(len(allres[t]["classical"]["spectrum"]))
            wl = 64 / np.maximum(k, 1e-9)
            for sd, r in allres[t]["nca"].items():
                ax.plot(k[1:], r["spectrum"][1:], color="tab:blue", alpha=0.5,
                        label="evolved NCA (seeds)" if sd == list(allres[t]["nca"])[0] else None)
            ax.plot(k[1:], allres[t]["classical"]["spectrum"][1:], color="k", lw=2, label="Gray-Scott")
            ax.axvline(64 / 11.5, color="tab:red", ls="--", lw=1, label="target λ = 11.5 px")
            ax.set_xlabel("wavenumber k (cycles per 64 px)")
            ax.set_ylabel("normalised radial power")
            ax.set_title(t)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "spectra.png", dpi=130)
        plt.close(fig)
    print(md)


if __name__ == "__main__":
    main()
