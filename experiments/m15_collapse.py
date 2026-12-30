"""M15: how a collapsing rule loses its pattern, next to a rule that keeps it (see DECISIONS.md).

    python experiments/m15_collapse.py            # picks the two rules by the registered rule
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from m11_dynamics import right  # noqa: E402

from morphogen.analysis import score_images  # noqa: E402
from morphogen.runs import load_run  # noqa: E402
from morphogen.utils import RESULTS, get_device, load_json, save_json, seed_everything  # noqa: E402

OUT = RESULTS / "m15_collapse"
T, EVERY, N = 256, 32, 16


def high_share(s, ring=0.8):
    """Share of the non-DC power of (..., H, W) above `ring` x the Nyquist frequency."""
    p = torch.fft.fft2(s - s.mean((-2, -1), keepdim=True)).abs() ** 2
    f = torch.fft.fftfreq(s.shape[-1], device=s.device)
    r = torch.sqrt(f[:, None] ** 2 + f[None] ** 2) / 0.5
    return (p * (r > ring)).sum((-2, -1)) / p.sum((-2, -1)).clamp(min=1e-12)


def stays(flag, start):
    """First index >= start from which `flag` is true until the end, or None."""
    ok = None
    for i in range(len(flag) - 1, start - 1, -1):
        if not flag[i]:
            break
        ok = i
    return ok


def looks(nca, prep, g):
    """Statistics every EVERY updates to 16 T, and the states themselves (on the CPU)."""
    s = nca.init_state(1, N, 64, generator=g)
    rows, states = [], []
    for _ in range(16 * T // EVERY):
        s, _ = nca.rollout(None, s, EVERY, generator=g, prep=prep)
        x = nca.visible(s)[0]
        rows.append({"score": score_images(x, "spots"), "right": right(x, "spots").float(), "mean": s[0].mean((-2, -1)),
                     "sd": s[0].std((-2, -1)), "high": high_share(s[0]),
                     "clamped": (s[0].abs() > 0.99 * nca.cfg.bound).float().mean((-2, -1))})
        states.append(s.cpu())
    return {k: torch.stack([r[k].cpu() for r in rows]).numpy() for k in rows[0]}, states


def describe(d):
    t = (np.arange(len(d["score"])) + 1) * EVERY / T
    i1 = int(np.argmin(np.abs(t - 1)))
    med = np.median(d["score"], 1)
    on = stays(med < 0.8 * med[i1], i1)
    near = (t >= 0.75) & (t <= 1.25)
    z = np.maximum(*[np.abs(d[k] - d[k][near].mean(0)) / np.maximum(d[k][near].std((0, 1), ddof=1), 0.02) for k in ("mean", "sd")])
    first = [stays(np.median(z[:, :, c], 1) > 3, i1 + 1) for c in range(z.shape[2])]
    hi = np.median(d["high"], 1)
    grows = [next((float(t[i]) for i in range(i1, len(t)) if hi[i, c] >= 2 * hi[i1, c] and hi[i, c] > 0.10), None)
             for c in range(hi.shape[1])]
    return {"t": t.tolist(), "score": med.tolist(), "onset": None if on is None else float(t[on]),
            "drift_start": [None if f is None else float(t[f]) for f in first], "checkerboard_from": grows,
            "high_share": hi.tolist(), "right": d["right"].mean(1).tolist(), "clamped": np.median(d["clamped"], 1).tolist()}


def swap(nca, prep, states, onset, seed=32):
    e, i = T // EVERY - 1, int(min(onset + 2, 16) * T / EVERY) - 1
    E, L = states[e].to(nca.device), states[i].to(nca.device)
    v = list(nca.cfg.visible)
    m1, m2 = L.clone(), E.clone()
    m1[:, :, v], m2[:, :, v] = E[:, :, v], L[:, :, v]
    out = {}
    for k, s in {"E": E, "L": L, "pigment E, hidden L": m1, "pigment L, hidden E": m2}.items():
        g = torch.Generator(device=nca.device).manual_seed(seed)
        q = [float(score_images(nca.visible(s)[0], "spots").median())]
        for _ in range(8):
            s, _ = nca.rollout(None, s, T // 4, generator=g, prep=prep)
            q.append(float(score_images(nca.visible(s)[0], "spots").median()))
        out[k] = q
    a, b = out["E"], out["L"]
    ok = a[-1] >= 0.8 * a[0] and b[0] < 0.8 * a[0]
    near = lambda x, p, q: abs(x - p) < abs(x - q)  # noqa: E731
    carries = near(out["pigment E, hidden L"][-1], b[-1], a[-1]) and near(out["pigment L, hidden E"][-1], a[-1], b[-1])
    return {"late_T": (i + 1) * EVERY / T, "scores": out, "interpretable": bool(ok), "hidden_carries": bool(carries) if ok else None}


def pick():
    """(collapsing, lasting) run directories, from the M13 persistence measurements."""
    d = load_json(RESULTS / "m13_main" / "persist.json")
    r = []
    for k, v in d.items():
        t = v["times"]
        r.append((k, float(np.mean(t["1"]["right"])), float(np.mean(t["16"]["right"])), float(np.mean(t["1"]["score"]))))
    bad = max((x for x in r if x[0].startswith("backprop_spots/") and x[1] >= 0.75 and x[2] < 0.75), key=lambda x: (x[1], x[3]))
    good = [x for x in r if x[0].startswith(("backprop_pool/", "backprop_noise08/")) and x[1] >= 0.75 and x[2] >= 0.75]
    if good:
        return bad[0], max(good, key=lambda x: x[3])[0]
    f = {s: load_json(RESULTS / "runs" / "spots_b600" / f"seed{s}" / "summary.json")["test_fitness_mean"] for s in range(5)}
    return bad[0], f"spots_b600/{sorted(f, key=f.get)[2]}"


def main():
    dev = get_device()
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, key in zip(("collapsing", "lasting"), pick()):
        run, seed = key.split("/")
        _, nca, _, th = load_run(RESULTS / "runs" / run / f"seed{seed}", dev)
        prep = nca.prepare(th[None])
        d, states = looks(nca, prep, torch.Generator(device=dev).manual_seed(31))
        res[name] = {"rule": key, **describe(d)}
        if name == "collapsing" and res[name]["onset"] is not None:
            res["swap"] = swap(nca, prep, states, res[name]["onset"])
    c, k = res["collapsing"], res["lasting"]
    g = [x for x in c["checkerboard_from"] if x is not None]
    res["checkerboard_grows"] = bool(c["onset"] is not None and g and min(g) <= c["onset"] and not any(k["checkerboard_from"]))
    save_json(res, OUT / "results.json")
    for n in ("collapsing", "lasting"):
        print(n, {q: res[n][q] for q in ("rule", "onset", "drift_start", "checkerboard_from")})
    print(res.get("swap"), res["checkerboard_grows"])


if __name__ == "__main__":
    main()
