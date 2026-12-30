"""M12.1-3: confirmation of the regrowth metric on fresh inits, regrowth against formation from an
empty grid, aspect ratio against a null with the same fill. Protocol: DECISIONS.md, M12.

    python experiments/m12_checks.py        # about 1 min on a GPU -> results/m12_checks/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from m11_dynamics import GSBatch, NCABatch  # noqa: E402

from morphogen.analysis import _window_activity  # noqa: E402
from morphogen.fitness import spectral_band_score  # noqa: E402
from morphogen.regularity import null_patterns, regularity  # noqa: E402
from morphogen.utils import RESULTS, get_device, save_json, seed_everything  # noqa: E402

OUT = RESULTS / "m12_checks"
GRID = (0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.5, 1.0)
A, B, N = 16, 48, 32


def lasting(rel, thr=0.8):
    ok = np.logical_and.accumulate((np.asarray(rel) >= thr)[::-1])[::-1]
    return GRID[int(ok.argmax())] if ok.any() else float("inf")


def t80(curves, ref, idx=slice(None)):
    """curves: list of (K, N) arrays, ref: list of (N,) arrays; all must be back to 80 % for good."""
    return lasting(np.min([c[:, idx].mean(1) / r[idx].mean() for c, r in zip(curves, ref)], axis=0))


def interval(curves, ref, rng):
    b = [t80(curves, ref, rng.integers(0, N, N)) for _ in range(1000)]
    return [float(np.quantile(b, q, method="nearest")) for q in (0.025, 0.975)]


@torch.no_grad()
def main():
    seed_everything(0)
    dev, rng, res = get_device(), np.random.default_rng(0), {}
    taper = torch.hann_window(B - A, periodic=False, device=dev)
    taper = taper[:, None] * taper[None]

    def measure(x):  # activity, structure, contrast: (3, rules, N)
        w = x[..., A:B, A:B]
        act = torch.stack([_window_activity(i, (A, B, A, B), None) for i in x])
        tap = (w - w.mean((-2, -1), keepdim=True)) * taper
        st = spectral_band_score(tap.flatten(0, 1), 11.5, 0.35).view(act.shape)
        return torch.stack([act, st, w.std((-2, -1))]).cpu().numpy()

    import m11_dynamics
    seeded = m11_dynamics.gs_batch
    m11_dynamics.gs_batch = lambda n, L, d: seeded(n, L, d, seed=1007)
    for m, mode in ((NCABatch(dev), "noise"), (GSBatch(dev), "seeded")):
        s = m.init(N, 64, mode)
        if mode == "noise":
            m.g.manual_seed(1007)
            s = m.nca.init_state(len(m.keys), N, 64, generator=m.g)
        s = m.run(s, m.T)
        ref = measure(m.images(s))

        def follow(z):
            out, done = [], 0
            for k in GRID:
                z = m.run(z, round(k * m.T) - round(done * m.T))
                done = k
                out.append(measure(m.images(z)))
            return np.stack(out)  # (K, 3, rules, N)

        hole = follow(m.erase(s, A, B))
        empty = follow(m.erase(s, 0, 64))  # the rest state everywhere
        for i, key in enumerate(m.keys):
            h, e, r = hole[:, :, i], empty[:, :, i], ref[:, i]
            conf = ([h[:, 0], h[:, 1]], [r[0], r[1]])
            th = t80([h[:, 1], h[:, 2]], [r[1], r[2]])
            te = t80([e[:, 1], e[:, 2]], [r[1], r[2]])
            res["/".join(key)] = {"t80": t80(*conf), "ci": interval(*conf, rng), "hole": th, "from_empty": te,
                                  "ratio": th / te if np.isfinite(th) and np.isfinite(te) else None}
    lines = ["| rule | t80, fresh inits (T) | 95 % interval | hole, absolute (T) | empty grid (T) | ratio |", "|---|---|---|---|---|---|"]
    for k, r in sorted(res.items(), key=lambda kv: (kv[0].split("/")[0], "Gray" not in kv[0], kv[0])):
        lines.append(f"| {k} | {r['t80']:g} | {r['ci'][0]:g}-{r['ci'][1]:g} | {r['hole']:g} | {r['from_empty']:g} | "
                     f"{'–' if r['ratio'] is None else format(r['ratio'], '.2f')} |")

    m = NCABatch(dev)
    x = m.images(m.run(m.init(16, 96, "noise"), m.T))
    asp = {}
    lines += ["", "| spot rule | fill | aspect | null at the same fill, bandwidth 0.05 / 0.1 / 0.2 / 0.3 | below all |", "|---|---|---|---|---|"]
    for i, (t, g, sd) in enumerate(m.keys):
        if t != "spots" or g not in ("first", "new"):
            continue
        fill = float((x[i] > 0.5).float().mean())
        a = regularity(x[i], t)["aspect"]
        nul = [float(np.mean([regularity(null_patterns(16, 96, bw, fill, seed=100 + j), t)["aspect"] for j in range(5)]))
               for bw in (0.05, 0.1, 0.2, 0.3)]
        asp[f"{g}/{sd}"] = {"fill": fill, "aspect": a, "null": nul, "below": a < min(nul)}
        lines.append(f"| {g} {sd} | {fill:.2f} | {a:.2f} | {' / '.join(f'{v:.2f}' for v in nul)} | {'yes' if a < min(nul) else 'no'} |")
    save_json({"regrowth": res, "aspect": asp}, OUT / "results.json", digits=3)
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(l for l in lines if "first" not in l or "yes" in l or "no |" in l))


if __name__ == "__main__":
    main()
