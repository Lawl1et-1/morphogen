"""M11.4, POST HOC (added after seeing the pre-registered result): window activity is fooled by a
flash of unstructured pigment a few updates after the damage. Here a sample counts as regrown only if
the window is active AND has its share of power around 11.5 px back (Hann-tapered crop), and stays so
at every later sample.

    python experiments/m11_regrowth.py        # under 1 min on a GPU -> results/m11_regrowth/
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from m11_dynamics import REGROW, GSBatch, NCABatch  # noqa: E402

from morphogen.analysis import _window_activity  # noqa: E402
from morphogen.fitness import spectral_band_score  # noqa: E402
from morphogen.utils import RESULTS, get_device, save_json, seed_everything  # noqa: E402

OUT = RESULTS / "m11_regrowth"


def lasting(rel, thr=0.8):
    """First sample from which every later sample is at least thr."""
    ok = [all(v >= thr for v in rel[i:]) for i in range(len(rel))]
    return next((k for k, o in zip(REGROW, ok) if o), float("inf"))


@torch.no_grad()
def main():
    seed_everything(0)
    dev = get_device()
    res, shots = {}, {}
    a, b = 16, 48
    taper = torch.hann_window(b - a, periodic=False, device=dev)
    taper = taper[:, None] * taper[None]

    def structure(x):
        w = x[..., a:b, a:b]
        return spectral_band_score((w - w.mean((-2, -1), keepdim=True)) * taper, 11.5, 0.35)

    for m, mode in ((NCABatch(dev), "noise"), (GSBatch(dev), "seeded")):
        s = m.run(m.init(16, 64, mode), m.T)
        x0 = m.images(s)
        act0 = [_window_activity(x, (a, b, a, b), None).mean() for x in x0]
        st0 = [structure(x).mean() for x in x0]
        d, done, act, st = m.erase(s, a, b), 0, [], []
        frames = [x0[:, 0].cpu(), m.images(d)[:, 0].cpu()]
        for k in REGROW:
            d = m.run(d, round(k * m.T) - round(done * m.T))
            done = k
            x = m.images(d)
            act.append([float(_window_activity(x[i], (a, b, a, b), None).mean() / act0[i]) for i in range(len(x))])
            st.append([float(structure(x[i]).mean() / st0[i]) for i in range(len(x))])
            frames.append(x[:, 0].cpu())
        for i, key in enumerate(m.keys):
            A, S = [r[i] for r in act], [r[i] for r in st]
            res["/".join(key)] = {"activity": A, "structure": S, "t80_activity_lasting": lasting(A),
                                  "t80_structured": lasting([min(p, q) for p, q in zip(A, S)])}
            shots["/".join(key)] = [f[i].numpy() for f in frames]
    save_json(res, OUT / "results.json", digits=3)
    lines = ["| rule | lasting activity t80 (T) | structured t80 (T) | structure relative to before, at " + ", ".join(f"{k:g}" for k in REGROW) + " T |",
             "|---|---|---|---|"]
    lines += [f"| {k} | {r['t80_activity_lasting']:g} | {r['t80_structured']:g} | {', '.join(f'{v:.2f}' for v in r['structure'])} |"
              for k, r in sorted(res.items(), key=lambda kv: (kv[0].split('/')[0], 'Gray' not in kv[0], kv[0]))]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    rows = ["spots/Gray-Scott/0", "spots/new/0", "spots/new/2", "stripes/new/0", "labyrinth/new/2"]
    fig, ax = plt.subplots(len(rows), len(REGROW) + 2, figsize=(14, 7.6))
    for i, r in enumerate(rows):
        for j, im in enumerate(shots[r]):
            ax[i, j].imshow(im, cmap="magma", vmin=0, vmax=1)
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title((["formed", "erased"] + [f"{k:g} T" for k in REGROW])[j], fontsize=9)
        ax[i, 0].set_ylabel(r.replace("/", " "), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "regrowth.png", dpi=90)


if __name__ == "__main__":
    main()
