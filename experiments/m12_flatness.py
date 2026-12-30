"""Flatness (score kept under weight noise) and persistence (1 to 64 T) of spot rules, with controls.
Protocol: DECISIONS.md, M12.4 (existing rules, exploratory) and M13 (new rules).

    python experiments/m12_flatness.py persist  [--runs ...] [--out m12_existing]     # about 4 min for 42 rules
    python experiments/m12_flatness.py flat     [--runs ...] [--out m12_existing]     # about 4 min for 42 rules
    python experiments/m12_flatness.py table    [--out m12_existing]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from m11_dynamics import right  # noqa: E402

from morphogen.analysis import score_images  # noqa: E402
from morphogen.fitness import pattern_stats  # noqa: E402
from morphogen.runs import load_run  # noqa: E402
from morphogen.tasks import saturation  # noqa: E402
from morphogen.utils import RESULTS, get_device, load_json, save_json, seed_everything  # noqa: E402

EXISTING = {"spots": "CMA-ES", "abl_pop_16": "CMA-ES", "abl_pop_64": "CMA-ES", "pilot_cma_v2": "CMA-ES", "pilot_cma_v3": "CMA-ES",
            "abl_algo_ga": "GA", "abl_algo_openai_es": "OpenAI-ES", "pilot_oes_v3": "OpenAI-ES", "spots_b600": "OpenAI-ES",
            "backprop_spots": "backprop", "backprop_spots_recover": "backprop"}
TIMES = (1, 2, 4, 8, 16, 32, 64)
LEVELS = (0.01, 0.03, 0.08, 0.15)
T = 256


def load(runs, dev):
    keys, th, nca, kinds = [], [], None, set()
    for run in runs:
        for p in sorted((RESULTS / "runs" / run).glob("seed[0-9]*"), key=lambda q: int(q.name[4:])):
            if (p / "summary.json").exists():
                cfg, nca, _, theta = load_run(p, dev)
                kinds.add((nca.cfg.kind, nca.cfg.hidden))
                assert len(kinds) == 1 and nca.cfg.fire_rate == 0.5 and cfg["task"]["target"] == "spots", p
                keys.append(f"{run}/{p.name[4:]}")
                th.append(theta)
    return keys, torch.as_tensor(np.stack(th), dtype=torch.float32, device=dev), nca


@torch.no_grad()
def persist(keys, th, nca, n=16, seed=7):
    g = torch.Generator(device=nca.device).manual_seed(seed)
    prep = nca.prepare(th)
    s, done, prev = nca.init_state(len(keys), n, 64, generator=g), 0, None
    res = {k: {"weight_rms": float(t.pow(2).mean().sqrt()), "times": {}} for k, t in zip(keys, th)}
    for k in TIMES:
        s, _ = nca.rollout(None, s, (k - done) * T, generator=g, prep=prep)
        done = k
        x, sat = nca.visible(s), saturation(s, nca.cfg.bound)
        for i, key in enumerate(keys):
            st = pattern_stats(x[i], 11.5)
            res[key]["times"][str(k)] = {
                "score": score_images(x[i], "spots").tolist(), "right": right(x[i], "spots").float().tolist(),
                **{q: st[q].tolist() for q in ("aniso", "euler_density", "fill", "wavelength", "bimodality")},
                "clamped": float(sat[i].mean())}
    return res


@torch.no_grad()
def flat(keys, th, nca, n_pert=32, n=8, seed=8):
    d = torch.randn(n_pert, th.shape[1], generator=torch.Generator().manual_seed(0)).to(th)
    out = {}

    def score(batch):
        g = torch.Generator(device=nca.device).manual_seed(seed)
        s, _ = nca.rollout(batch, nca.init_state(len(batch), n, 64, generator=g), T, generator=g)
        return score_images(nca.visible(s).flatten(0, 1), "spots").view(len(batch), n).mean(1)

    for key, t in zip(keys, th):
        rms = t.pow(2).mean().sqrt()
        v = score(torch.cat([t[None]] + [t + lv * rms * d for lv in LEVELS]))
        base = float(v[0])
        r = (v[1:] / max(base, 1e-9)).view(len(LEVELS), n_pert)
        out[key] = {"base": base, **{str(lv): {"median": float(r[i].median()), "q10": float(r[i].quantile(0.1)), "abs_sd": float(lv * rms)}
                                     for i, lv in enumerate(LEVELS)}}
    return out


def summarise(p, f):
    t = p["times"]
    vec = lambda k: np.stack([t[k]["aniso"], t[k]["euler_density"], t[k]["fill"], np.array(t[k]["wavelength"]) / 11.5], 1)  # noqa: E731
    sc = {k: float(np.mean(v["score"])) for k, v in t.items()}
    rt = {k: float(np.mean(v["right"])) for k, v in t.items()}
    return {"forms": rt["1"] >= 0.75, "keeps16": rt["1"] >= 0.75 and rt["16"] >= 0.75, "keeps64": rt["1"] >= 0.75 and rt["64"] >= 0.75,
            "score": sc, "right": rt, "retention16": sc["16"] / max(sc["1"], 1e-9), "retention64": sc["64"] / max(sc["1"], 1e-9),
            "drift": float(np.linalg.norm(vec("16") - vec("1"), axis=1).mean() / 15), "weight_rms": p["weight_rms"],
            "bimodality": float(np.mean(t["1"]["bimodality"])), "clamped": t["1"]["clamped"], "clamped16": t["16"]["clamped"],
            **{f"flat{lv}": f[str(lv)]["median"] for lv in LEVELS}}


def table(out):
    P, F = load_json(out / "persist.json"), load_json(out / "flat.json")
    S = {k: summarise(P[k], F[k]) for k in P if k in F}
    save_json(S, out / "summary.json", digits=4)
    lines = ["| rule | forms | keeps 16 T | keeps 64 T | score 1 / 4 / 16 / 64 T | retention 16 T | drift per T | flat 1 % | 3 % | 8 % | 15 % | "
             "weight RMS | bimodality | clamped 1 T / 16 T |", "|" + "---|" * 14]
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    for k, s in S.items():
        lines.append(f"| {k} | {yn(s['forms'])} | {yn(s['keeps16'])} | {yn(s['keeps64'])} | " + " / ".join(f"{s['score'][q]:.2f}" for q in ("1", "4", "16", "64"))
                     + f" | {s['retention16']:.2f} | {s['drift']:.4f} | " + " | ".join(f"{s[f'flat{lv}']:.2f}" for lv in LEVELS)
                     + f" | {s['weight_rms']:.3f} | {s['bimodality']:.2f} | {s['clamped']:.3f} / {s['clamped16']:.3f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("persist", "flat", "table"))
    ap.add_argument("--runs", nargs="+", default=list(EXISTING))
    ap.add_argument("--out", default="m12_existing")
    a = ap.parse_args()
    out = RESULTS / a.out
    if a.what == "table":
        table(out)
    else:
        seed_everything(0)
        f = out / f"{a.what}.json"
        old = load_json(f) if f.exists() else {}  # rules already measured are kept
        dev = get_device()
        keys, th, nca = load(a.runs, dev)
        todo = [i for i, k in enumerate(keys) if k not in old]
        if todo:
            new = {"persist": persist, "flat": flat}[a.what]([keys[i] for i in todo], th[todo], nca)
            save_json(old | new, f, compact=True, digits=4)
        print(a.what, len(todo), "rules measured")
