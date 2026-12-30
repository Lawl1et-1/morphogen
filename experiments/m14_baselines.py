"""M14: fair baselines on spots. Protocol: DECISIONS.md, M14. Resumable.

    python -u experiments/m14_baselines.py sh        # Swift-Hohenberg, under 1 min
    python -u experiments/m14_baselines.py rules     # RD-constrained and Laplacian-only rules, about 2.3 h
    python -u experiments/m14_baselines.py gs        # optimised Gray-Scott, about 40 min
"""
from __future__ import annotations

import argparse
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch

from morphogen.analysis import classify_morphology, score_images
from morphogen.baselines import GrayScottParams, gray_scott_init, gray_scott_step, gray_scott_visible
from morphogen.fitness import pattern_score, pattern_stats, stability_factor
from morphogen.utils import RESULTS, get_device, load_json, save_json, seed_everything

OUT = RESULTS / "m14_baselines"
BOX = torch.tensor([[0.01, 0.08], [0.045, 0.07], [0.1, 0.2], [0.04, 0.1]])  # F, k, Du, Dv


@torch.no_grad()
def swift_hohenberg(r, g, n, L, seed, device="cpu", dt=0.5, time=400.0, wavelength=11.5):
    """(n, L, L) images in [0, 1]. Linear part implicit, nonlinear part explicit, periodic."""
    gen = torch.Generator(device=device).manual_seed(seed)
    u = 0.1 * torch.randn(n, L, L, generator=gen, device=device)
    k = 2 * math.pi * torch.fft.fftfreq(L, device=device)
    k2 = (k[:, None] ** 2 + k[None] ** 2) / (2 * math.pi / wavelength) ** 2
    lin = 1 - dt * (r - (1 - k2) ** 2)
    for _ in range(int(time / dt)):
        u = torch.fft.ifft2(torch.fft.fft2(u + dt * (g * u ** 2 - u ** 3)) / lin).real
    q = torch.quantile(u.abs().flatten(1), 0.99, dim=1)[:, None, None]
    return (u / q.clamp(min=1e-6)).clamp(0, 1)


def summary(x, t):
    s, b = pattern_stats(x, 11.5), (x > 0.5).float()
    return {"v2": float(score_images(x, t).mean()), "v3": float(score_images(x, t, version=3).mean()),
            "v2_bin": float(score_images(b, t).mean()),
            "kind": classify_morphology(float(s["aniso"].mean()), float(s["euler_density"].mean()))}


def run_sh():
    dev, res = get_device(), {}
    for t, rs, gs in (("spots", (0.05, 0.1, 0.2), (0.7, 1.0)), ("labyrinth", (0.1, 0.2, 0.3), (0.0,))):
        for r in rs:
            for g in gs:
                res[f"{t}/r={r}/g={g}"] = summary(swift_hohenberg(r, g, 16, 96, 7, dev), t)
    save_json(res, OUT / "swift_hohenberg.json", digits=3)
    for k, v in res.items():
        print(k, v)


def gs_params(z, n):
    """(P, 4) unbounded coordinates -> parameters repeated for n inits each, shape (P n, 1, 1)."""
    v = BOX[:, 0].to(z) + (BOX[:, 1] - BOX[:, 0]).to(z) * torch.sigmoid(z)
    F, k, Du, Dv = v.repeat_interleave(n, 0)[..., None, None].unbind(1)
    return GrayScottParams(F=F, k=k, Du=Du, Dv=Dv)


@torch.no_grad()
def gs_fitness(z, seed, n):
    dev = z.device
    s = gray_scott_init(n, 64, torch.Generator(device=dev).manual_seed(int(seed)), dev).repeat(len(z), 1, 1, 1)
    p, xs = gs_params(z, n), []
    for _ in range(2):
        s = gray_scott_step(s, p, 3000)
        xs.append(gray_scott_visible(s).nan_to_num(0))
    sc = [pattern_score(x, "spots", 11.5, 3)[0] for x in xs]
    f = 0.5 * (sc[0] + sc[1]) * (0.4 + 0.6 * stability_factor(*xs))
    return f.nan_to_num(0).view(len(z), n).mean(1), xs[1]


def run_gs(seeds=range(5), gens=40, pop=64, sigma=0.05, lr=0.03):
    dev, f = get_device(), OUT / "gray_scott_optimised.json"
    res = load_json(f) if f.exists() else {}
    for seed in seeds:
        if str(seed) in res:
            continue
        g = torch.Generator(device=dev).manual_seed(seed)
        z0 = 2 * torch.randn(pop, 4, generator=g, device=dev)
        fit, _ = gs_fitness(z0, 1000 * seed, 4)
        z = z0[fit.argmax()].clone()
        m, v, best, hist = torch.zeros(4, device=dev), torch.zeros(4, device=dev), (-1.0, None), []
        for i in range(1, gens + 1):
            e = torch.randn(pop // 2, 4, generator=g, device=dev)
            e = torch.cat([e, -e])
            fit, _ = gs_fitness(z + sigma * e, 1000 * seed + i, 4)
            rank = fit.argsort().argsort().float() / (pop - 1) - 0.5
            grad = (rank[:, None] * e).mean(0) / sigma - 0.005 * z
            m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad ** 2
            z = z + lr * (m / (1 - 0.9 ** i)) / ((v / (1 - 0.999 ** i)).sqrt() + 1e-8)
            if i % 10 == 0:
                sel = float(gs_fitness(z[None], 10 ** 6 + seed, 8)[0])
                hist.append(sel)
                if sel > best[0]:
                    best = (sel, z.clone())
        test, x = gs_fitness(best[1][None], 2_000_000, 16)
        p = gs_params(best[1][None], 1)
        res[str(seed)] = {"fitness_v3": float(test), "selection": hist, **summary(x, "spots"),
                          **{k: float(getattr(p, k)) for k in ("F", "k", "Du", "Dv")}}
        save_json(res, f, digits=5)
        print(seed, res[str(seed)], flush=True)


def run_rules():
    from m9_budget import cfg_for
    from morphogen.runs import run_one
    from morphogen.utils import set_by_path
    for name, kind, hidden in (("spots_rd_b600", "rd", 38), ("spots_nosobel_b600", "nosobel", 26)):
        cfg = set_by_path(set_by_path(cfg_for("spots", "oes_v3", name), "nca.kind", kind), "nca.hidden", hidden)
        for s in range(5):
            r = run_one(cfg, s, log=lambda m: None)
            print(name, s, f"{r['test_fitness_mean']:.3f}", flush=True)



@torch.no_grad()
def run_compare(ref="spots_b600", n=16, seed=77):
    """Registered comparison: exact two-sided permutation test on test fitness v3, with the Welch 95 % interval
    of the difference. Also v2, v3 and binarised scores at 1 T on fresh starts, for every seed."""
    from itertools import combinations

    from scipy import stats

    from morphogen.runs import load_run
    res = {}
    for name in (ref, "spots_nosobel_b600", "spots_rd_b600"):
        rows = []
        for s in range(5):
            p = RESULTS / "runs" / name / f"seed{s}"
            _, nca, _, th = load_run(p, get_device())
            g = torch.Generator(device=nca.device).manual_seed(seed)
            x, _ = nca.rollout(torch.as_tensor(th, device=nca.device)[None], nca.init_state(1, n, 64, generator=g), 256, generator=g)
            rows.append({"test_fitness_v3": load_json(p / "summary.json")["test_fitness_mean"], **summary(nca.visible(x)[0], "spots")})
        res[name] = {"seeds": rows}
    a = np.array([r["test_fitness_v3"] for r in res[ref]["seeds"]])
    for name in list(res)[1:]:
        b = np.array([r["test_fitness_v3"] for r in res[name]["seeds"]])
        z, d = np.concatenate([a, b]), b.mean() - a.mean()
        perm = [z[list(i)].mean() - np.delete(z, list(i)).mean() for i in combinations(range(len(z)), len(b))]
        ci = stats.ttest_ind(b, a, equal_var=False).confidence_interval()
        res[name] |= {"difference": float(d), "ci95": [float(ci.low), float(ci.high)],
                      "p_permutation": float(np.mean(np.abs(perm) >= abs(d) - 1e-12))}
    save_json(res, OUT / "rules_comparison.json")
    for k, v in res.items():
        print(k, {q: v[q] for q in v if q != "seeds"})
        for s, r in enumerate(v["seeds"]):
            print("  ", s, {q: round(u, 3) if isinstance(u, float) else u for q, u in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=("sh", "rules", "gs", "compare"))
    seed_everything(0)
    for w in ap.parse_args().what:
        {"sh": run_sh, "rules": run_rules, "gs": run_gs, "compare": run_compare}[w]()
