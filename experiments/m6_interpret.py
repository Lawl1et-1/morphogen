"""M6: what did evolution find? Interpretation of every evolved rule.

    python experiments/m6_interpret.py [--targets spots stripes labyrinth flag]

Per rule: (1) held-out R^2 of capacity-matched MLP fits restricted to function classes
(reaction only / reaction + linear diffusion / Laplacian-only / rotation-invariant / full),
(2) sparse polynomial RD equation of the visible channel (backward elimination), (3) filter
importance, (4) causal filter ablations, (5) homogeneous fixed points, mean-field attractor and
lattice dispersion relation, predicted vs observed wavelength, (6) effective number of
channels. The same regression + stability analysis is run on Gray-Scott as a reference.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from morphogen.baselines import (GS_PRESETS, gray_scott_init, gray_scott_step, gray_scott_visible,
                                 laplacian5, run_gray_scott)
from morphogen.fitness import pattern_score
from morphogen.fitness import dominant_wavelength
from morphogen.interpret import (ablate_filters, collect_samples, dispersion, filter_importance,
                                 find_fixed_points, fit_family, function_class_r2, gs_dispersion,
                                 gs_fixed_points, homogeneous_attractor, participation_ratio)
from morphogen.runs import load_run
from morphogen.utils import RESULTS, get_device, load_json, seed_everything, update_json

OUT = RESULTS / "m6_interpret"
ORDER = ("gray_scott", "spots", "stripes", "labyrinth", "flag")
CLASSES = ("R", "RD", "RDnl", "ISO", "FULL")
NOISE_AMPS = (0.0, 1e-3, 1e-2, 0.1, 0.3, 1.0)


def nca_noise_sweep(nca, task, theta, amps=NOISE_AMPS):
    """Fitness when the initial state is N(0, a^2) noise for several amplitudes a
    (training used a = 0.1). Stochastic updates are kept as trained."""
    old = nca.cfg.init_noise
    out = {}
    for a in amps:
        nca.cfg.init_noise = a
        out[str(a)] = float(task.evaluate(theta[None], seed=2_000_000, n_init=8)["fitness"][0])
    nca.cfg.init_noise = old
    return out


def gs_noise_sweep(p, name, amps=NOISE_AMPS, steps=6000):
    """Gray-Scott pattern score when started from u=1, v=0 plus noise of amplitude a only
    (no seed boxes), vs the standard seeded start."""
    out = {}
    for a in amps:
        g = torch.Generator().manual_seed(0)
        s0 = gray_scott_init(8, 64, g, noise=a, seed_frac=0.0)
        x = gray_scott_visible(gray_scott_step(s0, p, steps))
        out[str(a)] = float(pattern_score(x, name, 11.5)[0].mean())
    g = torch.Generator().manual_seed(0)
    x = gray_scott_visible(gray_scott_step(gray_scott_init(8, 64, g), p, steps))
    out["seeded"] = float(pattern_score(x, name, 11.5)[0].mean())
    return out


def gs_samples(p, name, times=(100, 300, 600, 1000, 2000, 3000), n=12000, seed=0):
    """(perception, update) samples along a Gray-Scott run, transient included (like the
    NCA samples), 5-point Laplacian and central differences as perception."""
    from morphogen.baselines import gray_scott_init, gray_scott_step
    g = torch.Generator().manual_seed(seed)
    s = gray_scott_init(2, 64, g)
    dxk = lambda z: (torch.roll(z, -1, -1) - torch.roll(z, 1, -1)) / 2  # noqa: E731
    dyk = lambda z: (torch.roll(z, -1, -2) - torch.roll(z, 1, -2)) / 2  # noqa: E731
    Ps, Fs, done = [], [], 0
    rng = np.random.default_rng(seed)
    for t in times:
        s = gray_scott_step(s, p, t - done)
        done = t
        u, v = s[:, 0], s[:, 1]
        lu, lv = laplacian5(u, p.ax_u), laplacian5(v, p.ax_v)
        du = p.Du * lu - u * v * v + p.F * (1 - u)
        dv = p.Dv * lv + u * v * v - (p.F + p.k) * v
        P = torch.stack([u, dxk(u), dyk(u), lu, v, dxk(v), dyk(v), lv], -1).reshape(-1, 8).numpy()
        Fy = torch.stack([du, dv], -1).reshape(-1, 2).numpy()
        idx = rng.choice(len(P), n // len(times), replace=False)
        Ps.append(P[idx])
        Fs.append(Fy[idx])
    return np.concatenate(Ps), np.concatenate(Fs)


def gs_reference(dev):
    out = {}
    for name, p in GS_PRESETS.items():
        P, Fy = gs_samples(p, name)
        fam, eqs = fit_family(P, Fy, C=2, degree=3, threshold=1e-4)
        fps = gs_fixed_points(p.F, p.k)
        out[name] = {"function_classes": function_class_r2(P, Fy, 2, device=dev),
                     "regression": {k: {"r2_dense": v["r2_dense"], "r2_sparse": v["r2_sparse"],
                                        "n_terms": v["n_terms"]} for k, v in fam.items()},
                     "equations": eqs,
                     "fixed_points": fps,
                     "stability": [gs_dispersion(p, u0, v0) for (u0, v0) in fps],
                     "noise_sweep": gs_noise_sweep(p, name)}
    return out


def analyse_rule(path, dev):
    cfg, nca, task, theta = load_run(path, dev)
    task.cfg.fitness_version = 2  # same metric for old and new rules, whatever trained them
    C = nca.cfg.channels
    flag = task.cfg.target == "flag"
    res = {"seed": cfg["seed"], "target": cfg["task"]["target"]}
    P, F = collect_samples(nca, theta, n_grids=8, size=64,
                           steps=task.cfg.steps + task.cfg.extra_steps, n_samples=24000)
    res["function_classes"] = function_class_r2(P, F, C, device=dev)
    fam, eqs = fit_family(P, F, C=C, degree=3, threshold=2e-3)
    res["regression"] = {k: {"r2_dense": v["r2_dense"], "r2_sparse": v["r2_sparse"],
                             "n_terms": v["n_terms"], "n_library": v["n_library"]}
                         for k, v in fam.items()}
    res["equation_visible"] = eqs[nca.cfg.visible[0]]
    res["equations"] = eqs
    res["filter_importance"] = filter_importance(nca, theta, P)
    # causal ablations of perception types
    base = task.evaluate(theta[None], seed=2_000_000, n_init=8)["fitness"][0]
    res["ablation_fitness"] = {"none": float(base)}
    for drop in (("dx", "dy"), ("lap",), ("dx", "dy", "lap")):
        th2 = ablate_filters(nca, theta, drop)
        res["ablation_fitness"]["-" + "+".join(drop)] = float(
            task.evaluate(th2[None], seed=2_000_000, n_init=8)["fitness"][0])
    res["noise_sweep"] = nca_noise_sweep(nca, task, theta)
    # formed pattern: observed wavelength, participation ratio
    r = task.evaluate(theta[None], seed=2_000_000, n_init=4, return_states=True)
    sT = r["s_T2"][0]  # (B, C, H, W)
    if not flag:
        res["wavelength_obs"] = float(dominant_wavelength(nca.visible(sT)).mean())
    res["participation_ratio"] = participation_ratio(sT.permute(0, 2, 3, 1).numpy())
    res["channel_std"] = sT.std(dim=(0, 2, 3)).tolist()
    # stability analysis of the spatially uniform dynamics
    att = homogeneous_attractor(nca, theta)
    res["homogeneous_attractor"] = {"final": att["final"].tolist(),
                                    "osc_amplitude": att["osc_amplitude"], "speed": att["speed"]}
    fps = find_fixed_points(nca, theta, n_starts=48)
    res["fixed_points"] = [fp.tolist() for fp in fps]
    stab = []
    for fp in fps:
        d = dispersion(nca, theta, fp, L=64)
        d_nograd = dispersion(nca, theta, fp, L=64, drop=("dx", "dy"))
        entry = {k: v for k, v in d.items() if k not in ("growth", "radial")}
        entry.update({"radial": d["radial"].tolist(), "nograd_kind": d_nograd["kind"],
                      "nograd_wavelength_pred": d_nograd["wavelength_pred"],
                      "distance_to_attractor": float(np.linalg.norm(fp - att["final"]))})
        stab.append(entry)
    res["stability"] = stab
    res["main_fixed_point"] = None
    if stab:
        j = int(np.argmin([s["distance_to_attractor"] for s in stab]))
        if stab[j]["distance_to_attractor"] < 1e-2:
            res["main_fixed_point"] = j
    return res


def _fc(r, k):
    v = r["function_classes"][k]["r2"]
    return float(v[0]) if r["target"] != "flag" else float(np.mean(v[:3]))


def summarise(allres):
    lines = ["Held-out R² of the visible channel's update (flag: mean of the 3 identity channels) "
             "for MLP fits restricted to: R = g(s); RD = g(s) + D·lap(s); RDnl = g(s, lap s); "
             "ISO = g(s, lap s, ∇s_i·∇s_j); FULL = g(s, lap s, ∇s).", "",
             "| target | seed | R | RD | RDnl | ISO | FULL | importance id/dx/dy/lap "
             "| fitness: intact / −∇ / −lap / −both | uniform (mean-field) dynamics | homogeneous fixed points "
             "| λ pred | λ obs | eff. channels |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for target, runs in allres.items():
        if target == "gray_scott":
            continue
        for sd, r in sorted(runs.items(), key=lambda t: int(t[0])):
            fi = r["filter_importance"]
            ab = r["ablation_fitness"]
            j = r["main_fixed_point"]
            ha = r["homogeneous_attractor"]
            if j is None:
                pinned = sum(abs(x) >= 4.99 for x in ha["final"])
                att = ("oscillates" if ha["osc_amplitude"] > 1e-3 else "static") + \
                      (f", {pinned}/{len(ha['final'])} ch. at clamp" if pinned else "")
                kinds = sorted({st["kind"] for st in r["stability"]})
                kind = (f"{len(r['stability'])} fixed pt(s): " + ", ".join(kinds)) if kinds else "no fixed point"
                lp = "–"
            else:
                att = "fixed point"
                st = r["stability"][j]
                kind = st["kind"]
                lp = f"{st['wavelength_pred']:.1f}" if st["kind"].startswith("Turing") else "–"
            fcs = " | ".join(f"{_fc(r, k):.2f}" for k in CLASSES)
            lines.append(
                f"| {target} | {sd} | {fcs} | "
                f"{fi['id']:.2f}/{fi['dx']:.2f}/{fi['dy']:.2f}/{fi['lap']:.2f} | "
                f"{ab['none']:.2f} / {ab['-dx+dy']:.2f} / {ab['-lap']:.2f} / {ab['-dx+dy+lap']:.2f} | "
                f"{att} | {kind} | {lp} | {r.get('wavelength_obs', float('nan')):.1f} | "
                f"{r['participation_ratio']:.1f} |")
    lines += ["", "Initial-noise sweep: fitness (NCA) / snapshot score (Gray-Scott, noise only, "
              "no seed boxes) when the start is noise of amplitude a. Training used a = 0.1 (NCA) "
              "and seeded starts (GS).", "",
              "| model | " + " | ".join(f"a={a:g}" for a in NOISE_AMPS) + " | seeded |",
              "|---|" + "---|" * (len(NOISE_AMPS) + 1)]
    for target, runs in allres.items():
        if target == "gray_scott":
            continue
        for sd, r in sorted(runs.items(), key=lambda t: int(t[0])):
            if "noise_sweep" in r:
                lines.append(f"| {target} NCA seed {sd} | " + " | ".join(
                    f"{r['noise_sweep'][str(a)]:.2f}" for a in NOISE_AMPS) + " | – |")
    for name, g in allres.get("gray_scott", {}).items():
        if "noise_sweep" in g:
            lines.append(f"| Gray-Scott {name} | " + " | ".join(
                f"{g['noise_sweep'][str(a)]:.2f}" for a in NOISE_AMPS) + f" | {g['noise_sweep']['seeded']:.2f} |")
    gs = allres.get("gray_scott", {})
    if gs:
        lines += ["", "Gray-Scott reference (same pipelines; R² per species u, v):", "",
                  "| preset | R | RD | #terms sparse RD (u, v) | homogeneous states → linear stability |",
                  "|---|---|---|---|---|"]
        for name, g in gs.items():
            st = "; ".join(f"({u:.2f},{v:.2f}): {s['kind']}"
                           for (u, v), s in zip(g["fixed_points"], g["stability"]))
            fc = g["function_classes"]
            lines.append(f"| {name} | {fc['R']['r2'][0]:.2f}, {fc['R']['r2'][1]:.2f} | "
                         f"{fc['RD']['r2'][0]:.3f}, {fc['RD']['r2'][1]:.3f} | "
                         f"{g['regression']['RD']['n_terms']} | {st} |")
        lines += ["", "Sparse polynomial RD equations (backward elimination on a cubic reaction "
                  "library + linear Laplacian terms). For the NCA rules the cubic basis limits R² "
                  "(see results.json), so these are approximations, shown for readability.", ""]
        for name, g in gs.items():
            eq = {str(k): v for k, v in g["equations"].items()}
            lines.append(f"- Gray-Scott {name}: `{eq['0']}` ; `{eq['1']}`")
    for target, runs in allres.items():
        if target == "gray_scott":
            continue
        for sd, r in sorted(runs.items(), key=lambda t: int(t[0])):
            rr = r["regression"]["RD"]
            lines.append(f"- {target} seed {sd} (sparse R² {rr['r2_sparse'][0]:.2f}, "
                         f"{rr['n_terms'][0]} terms): `{r['equation_visible']}`")
    return "\n".join(lines)


def plots(allres):
    targets = [t for t in allres if t != "gray_scott"]
    if not targets:
        return
    # 1. R^2 by function class
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.2), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for sd, r in allres[t].items():
            ax.plot(CLASSES, [_fc(r, k) for k in CLASSES], marker="o", alpha=0.7, label=f"seed {sd}")
        g = allres.get("gray_scott", {}).get(t)
        if g:
            ax.plot(CLASSES, [np.mean(g["function_classes"][k]["r2"]) for k in CLASSES],
                    color="k", lw=2, ls="--", label="Gray-Scott")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{t}: held-out R² of the update")
        ax.set_xlabel("function class")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("R²")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "function_classes.png", dpi=130)
    plt.close(fig)
    # 2. dispersion curves at the fixed point reached by the uniform dynamics
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.2), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for sd, r in allres[t].items():
            if not r.get("stability"):
                continue
            # the uniform dynamics usually oscillate (no attracting fixed point): use the
            # homogeneous fixed point nearest to where they end up, and say so in the label
            j = r["main_fixed_point"]
            near = j is None
            if near:
                j = int(np.argmin([st["distance_to_attractor"] for st in r["stability"]]))
            rad = np.array(r["stability"][j]["radial"])
            k = np.arange(len(rad))
            line, = ax.plot(k[1:], rad[1:], alpha=0.8,
                            label=f"seed {sd}" + (" (nearest f.p.)" if near else ""))
            if "wavelength_obs" in r:
                ax.axvline(64 / r["wavelength_obs"], color=line.get_color(), ls=":", lw=1)
        ax.axhline(1.0, color="k", lw=1)
        ax.set_xlabel("wavenumber (cycles / 64 px)")
        ax.set_title(t)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("max |eigenvalue| (>1 = unstable)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Linear growth factor per step of perturbations of the homogeneous state "
                 "(dotted: observed pattern wavenumber)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "dispersion.png", dpi=130)
    plt.close(fig)
    # 3. filter importance
    n = sum(len(allres[t]) for t in targets)
    fig, ax = plt.subplots(figsize=(0.45 * n + 2.5, 3.2))
    cols = {"id": "tab:gray", "dx": "tab:orange", "dy": "tab:red", "lap": "tab:blue"}
    labels, i = [], 0
    for t in targets:
        for sd, r in sorted(allres[t].items(), key=lambda x: int(x[0])):
            b = 0
            for nme, c in cols.items():
                ax.bar(i, r["filter_importance"][nme], bottom=b, color=c, label=nme if i == 0 else None)
                b += r["filter_importance"][nme]
            labels.append(f"{t[:4]} {sd}")
            i += 1
    ax.set_xticks(range(i))
    ax.set_xticklabels(labels, rotation=60, fontsize=7)
    ax.set_ylabel("share of update")
    ax.set_title("Which perception filters the evolved rules use (first-order attribution)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(OUT / "filter_importance.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(ORDER[1:]))
    ap.add_argument("--skip-gs", action="store_true", help="reuse the stored Gray-Scott reference")
    ap.add_argument("--suffix", default="", help="analyse runs/<target><suffix>, e.g. _b600")
    ap.add_argument("--out", default=None, help="output folder under results/")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = RESULTS / args.out
    if args.summary_only:
        allres = load_json(OUT / "results.json")
        (OUT / "summary.md").write_text(summarise(allres) + "\n", encoding="utf-8")
        plots(allres)
        print(summarise(allres))
        return
    seed_everything(0)
    dev = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    allres = load_json(OUT / "results.json") if (OUT / "results.json").exists() else {}
    first = RESULTS / "m6_interpret" / "results.json"  # the reference does not depend on the rules
    if args.skip_gs and "gray_scott" not in allres and first.exists():
        allres = update_json(OUT / "results.json", {"gray_scott": load_json(first)["gray_scott"]}, order=ORDER)
    if not args.skip_gs or "gray_scott" not in allres:
        allres = update_json(OUT / "results.json", {"gray_scott": gs_reference(dev)}, order=ORDER)
    for t in args.targets:
        base = RESULTS / "runs" / (t + args.suffix)
        runs = {}
        for p in sorted(base.glob("seed*")):
            if (p / "summary.json").exists():
                r = analyse_rule(p, dev)
                runs[str(r["seed"])] = r
                print(f"[{t} seed {r['seed']}] R2 " + "/".join(CLASSES) + " = "
                      + "/".join(f"{_fc(r, k):.2f}" for k in CLASSES)
                      + f"  ablations {r['ablation_fitness']}")
        if runs:
            allres = update_json(OUT / "results.json", {t: runs}, order=ORDER)
    md = summarise(allres)
    (OUT / "summary.md").write_text(md + "\n", encoding="utf-8")
    plots(allres)
    print(md)


if __name__ == "__main__":
    main()
