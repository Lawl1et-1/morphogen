"""Fair baseline and fitness v3 checks.

Gray-Scott pigment is smooth, evolved pigment is close to binary. The score has a spectral
term, so sharp edges (harmonics) cost points whatever the arrangement of the pattern. This
script scores the same Gray-Scott patterns smooth and binarised at 0.5, under fitness v2 and
v3, and checks that v3 still ranks every preset first on its own target and gives pixel noise
a score near 0.

    python experiments/m9_fair_baseline.py      -> results/m9_fair_baseline/
"""
from __future__ import annotations

import torch

from morphogen.analysis import EvalSpec, GSModel, formed
from morphogen.fitness import pattern_score
from morphogen.utils import RESULTS, get_device, save_json, seed_everything

OUT = RESULTS / "m9_fair_baseline"
TARGETS = ("spots", "stripes", "labyrinth")
WL = 11.5


def main():
    seed_everything(0)
    dev = get_device()
    imgs = {}
    for t in TARGETS:  # same protocol and samples as M5: 16 inits, L = 64, T_form
        m = GSModel(t, dev)
        x = m.image(formed(m, EvalSpec(size=64, n=16)))
        imgs[t] = {"smooth": x, "binarised": (x > 0.5).float()}
    g = torch.Generator(device=dev).manual_seed(0)
    u = torch.rand(16, 64, 64, generator=g, device=dev)
    noise = {"uniform": u, "binary 50 %": (u > 0.5).float(), "binary 20 %": (u > 0.8).float()}

    res = {"own_target": {}, "matrix": {}, "noise": {}}
    for t in TARGETS:
        res["own_target"][t] = {}
        for kind, x in imgs[t].items():
            for v in (2, 3):
                s, terms = pattern_score(x, t, WL, v)
                res["own_target"][t][f"{kind}_v{v}"] = {
                    "mean": float(s.mean()), "std": float(s.std(unbiased=False)),
                    "spec": float(terms["spec"].mean()), "shape": float(terms["shape"].mean())}
    ok = True
    for v in (2, 3):
        for kind in ("smooth", "binarised"):
            mat = {p: {t: float(pattern_score(imgs[p][kind], t, WL, v)[0].mean()) for t in TARGETS}
                   for p in TARGETS}
            res["matrix"][f"{kind}_v{v}"] = mat
            first = all(max(mat[p], key=mat[p].get) == p for p in TARGETS)
            ok &= first
            print(f"v{v} {kind:9s} own target first: {first} ", mat)
        res["noise"][f"v{v}"] = {n: {t: float(pattern_score(x, t, WL, v)[0].mean()) for t in TARGETS}
                                 for n, x in noise.items()}
        print(f"v{v} noise", res["noise"][f"v{v}"])
    res["every_preset_first_on_own_target"] = ok
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(res, OUT / "results.json", digits=5)
    lines = ["| target | GS smooth, v2 | GS binarised, v2 | GS smooth, v3 | GS binarised, v3 |",
             "|---|---|---|---|---|"]
    for t in TARGETS:
        r = res["own_target"][t]
        lines.append(f"| {t} | " + " | ".join(
            f"{r[k]['mean']:.2f} ± {r[k]['std']:.2f}"
            for k in ("smooth_v2", "binarised_v2", "smooth_v3", "binarised_v3")) + " |")
        print(t, {k: (round(d["spec"], 3), round(d["shape"], 3)) for k, d in r.items()})
    md = "\n".join(lines)
    (OUT / "table.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
