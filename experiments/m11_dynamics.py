"""M11.3 + M11.4: success as a conjunction (forms, keeps for 16 T, regrows, works on 256 x 256) and
finely sampled regrowth, for every saved pattern rule and for Gray-Scott. Protocol: DECISIONS.md, M11.

    python experiments/m11_dynamics.py --model nca      # each about 2 min on a GPU
    python experiments/m11_dynamics.py --model gs
    python experiments/m11_dynamics.py --table          -> results/m11_dynamics/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from m11_static import TARGETS, gs_batch, load_all  # noqa: E402

from morphogen.analysis import _window_activity, score_images  # noqa: E402
from morphogen.baselines import gray_scott_step, gray_scott_visible  # noqa: E402
from morphogen.fitness import pattern_stats  # noqa: E402
from morphogen.utils import RESULTS, get_device, load_json, save_json, seed_everything  # noqa: E402

OUT = RESULTS / "m11_dynamics"
REGROW = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0)
FORM = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LONG = (1, 2, 4, 8, 16)


def right(x, t):
    """(n,) bool: right morphology, visible contrast, wavelength 8-16 px (see DECISIONS.md)."""
    s = pattern_stats(x, 11.5)
    st, ed, wl = s["aniso"] > 0.5, s["euler_density"] > 0.5, s["wavelength"]
    kind = {"stripes": st, "spots": ~st & ed, "labyrinth": ~st & ~ed}[t]
    return kind & (s["std"] > 0.15) & (wl >= 8) & (wl <= 16)


class NCABatch:
    T = 256

    def __init__(self, dev):
        self.dev = dev
        self.keys, th, self.nca = load_all(dev)
        self.prep = self.nca.prepare(th)

    def init(self, n, L, mode):
        self.g = torch.Generator(device=self.dev).manual_seed(7)
        s = self.nca.init_state(len(self.keys), n, L, generator=self.g)
        return s * 0 if mode == "uniform" else s

    def run(self, s, steps):
        return self.nca.rollout(None, s, steps, generator=self.g, prep=self.prep)[0]

    def images(self, s):
        return self.nca.visible(s)

    def erase(self, s, a, b):
        s = s.clone()
        s[..., a:b, a:b] = 0
        return s


class GSBatch:
    T = 6000

    def __init__(self, dev):
        self.dev, self.keys = dev, [(t, "Gray-Scott", "0") for t in TARGETS]

    def init(self, n, L, mode):
        self.p, s = gs_batch(n, L, self.dev)
        if mode != "seeded":  # u = 1, v = 0 plus noise, without the seed squares
            g = torch.Generator(device=self.dev).manual_seed(7)
            s = torch.zeros_like(s)
            s[:, 0] = 1
            if mode == "noise":
                s = (s + 0.1 * torch.randn(s.shape, generator=g, device=self.dev)).clamp(0, 1)
        return s

    def run(self, s, steps):
        return gray_scott_step(s, self.p, steps)

    def images(self, s):
        v = gray_scott_visible(s)
        return v.view(3, -1, *v.shape[-2:])

    def erase(self, s, a, b):
        s = s.clone()
        s[:, 0, a:b, a:b], s[:, 1, a:b, a:b] = 1, 0
        return s


def measure(name, dev):
    m = NCABatch(dev) if name == "nca" else GSBatch(dev)
    main_init, others = ("noise", ("uniform",)) if name == "nca" else ("seeded", ("noise", "uniform"))
    res = {"/".join(k): {} for k in m.keys}

    def record(field, k, x):
        for i, key in enumerate(m.keys):
            r = res["/".join(key)].setdefault(field, {})
            r[str(k)] = {"score": float(score_images(x[i], key[0]).mean()), "right": float(right(x[i], key[0]).float().mean())}

    def step_to(s, done, k):
        return m.run(s, round(k * m.T) - round(done * m.T))

    # formation, then persistence, 64 x 64
    s, done = m.init(16, 64, main_init), 0
    for k in FORM:
        s, done = step_to(s, done, k), k
        record("form", k, m.images(s))
    formed = {64: s}
    for k in LONG[1:]:
        s, done = step_to(s, done, k), k
        record("long", k, m.images(s))
    print(name, "long runs done", flush=True)
    for mode in others:
        record(f"from_{mode}", 1, m.images(m.run(m.init(16, 64, mode), m.T)))
    record("big256", 2, m.images(m.run(m.init(4, 256, main_init), 2 * m.T)))
    print(name, "256 x 256 done", flush=True)
    formed[96] = m.run(m.init(16, 96, main_init), m.T)
    for L, s in formed.items():
        a, b = L // 4, L // 4 + L // 2
        act = lambda s: [_window_activity(x, (a, b, a, b), None).mean().item() for x in m.images(s)]  # noqa: E731,B023
        before = act(s)
        d, done, curve = m.erase(s, a, b), 0, []
        for k in REGROW:
            d, done = step_to(d, done, k), k
            curve.append(act(d))
        for i, key in enumerate(m.keys):
            rel = [c[i] / max(before[i], 1e-9) for c in curve]
            t80 = next((k for k, v in zip(REGROW, rel) if v >= 0.8), float("inf"))
            res["/".join(key)][f"regrow{L}"] = {"before": before[i], "relative": rel, "t80": t80}
    save_json(res, OUT / f"{name}.json", digits=4)


def table():
    res = load_json(OUT / "gs.json") | load_json(OUT / "nca.json")
    lines = ["| rule | forms (noise) | forms (uniform) | right at 16 T | t80, 64 px | right, 256 px | **passes** | score 1 T | score 16 T | "
             "t80, 96 px | formation time (T) | t80 / formation time, 64 px |", "|" + "---|" * 12]
    summ = {}
    for key, r in res.items():
        t, grp, seed = key.split("/")
        gs = grp == "Gray-Scott"
        f1 = r["form"]["1.0"]
        fu = r["from_uniform"]["1"]["right"]
        ok = {"forms": max(f1["right"], fu) >= 0.75, "keeps": r["long"]["16"]["right"] >= 0.75,
              "regrows": r["regrow64"]["t80"] <= 1, "big": r["big256"]["2"]["right"] >= 0.75}
        tf = next(float(k) for k, v in r["form"].items() if v["score"] >= 0.9 * f1["score"])
        summ[key] = {**ok, "passes": all(ok.values()), "t_form": tf, "t80_64": r["regrow64"]["t80"], "t80_96": r["regrow96"]["t80"],
                     "score_1T": f1["score"], "score_16T": r["long"]["16"]["score"]}
        if gs:
            summ[key]["forms_from_noise"] = r["from_noise"]["1"]["right"] >= 0.75
        noise = f"{f1['right']:.0%} seeded, {r['from_noise']['1']['right']:.0%} noise" if gs else f"{f1['right']:.0%}"
        lines.append(f"| {t} {grp} {'' if gs else seed} | {noise} | {fu:.0%} | {r['long']['16']['right']:.0%} | {r['regrow64']['t80']:g} | "
                     f"{r['big256']['2']['right']:.0%} | {'yes' if all(ok.values()) else 'no: ' + ', '.join(k for k, v in ok.items() if not v)} | "
                     f"{f1['score']:.2f} | {r['long']['16']['score']:.2f} | {r['regrow96']['t80']:g} | {tf:g} | {r['regrow64']['t80'] / tf:.2f} |")
    save_json(summ, OUT / "summary.json", digits=4)
    lines += ["", "Window activity relative to before the damage, 64 px:", "", "| rule | " + " | ".join(f"{k:g} T" for k in REGROW) + " |",
              "|" + "---|" * (len(REGROW) + 1)]
    lines += [f"| {k} | " + " | ".join(f"{v:.2f}" for v in r["regrow64"]["relative"]) + " |" for k, r in res.items()]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("nca", "gs"))
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.model:
        seed_everything(0)
        with torch.no_grad():
            measure(a.model, get_device())
    if a.table:
        table()
