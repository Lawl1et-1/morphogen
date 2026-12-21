"""Animated preview of the demo for the README: evolved rule (left) and Gray-Scott (right)
growing spots, stripes and labyrinths from noise, then regrowing an erased square.

    python experiments/m8_demo_preview.py [--suffix _b600]   -> results/figures/demo_preview.gif

Same rules as the demo (best M5 seed per target) on the same 96 x 96 torus; one frame covers
the same fraction of each model's own formation time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from morphogen.analysis import GSModel, NCAModel
from morphogen.runs import load_run
from morphogen.utils import RESULTS, get_device, load_json
from morphogen.viz import save_gif, to_rgb

L, K, GAP, BAR = 96, 2, 8, 20  # grid, pixels per cell, gap between panels, caption height
PAPER, INK = (244, 243, 238), (28, 27, 24)


def fonts(size=10):
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return ImageFont.truetype(str(d / "DejaVuSerif-Bold.ttf"), size), ImageFont.truetype(str(d / "DejaVuSerif.ttf"), size)


def panel(images, captions, bold, plain):
    w = L * K
    im = Image.new("RGB", (2 * w + 3 * GAP, w + BAR + GAP), PAPER)
    dr = ImageDraw.Draw(im)
    for i, (x, (head, tail)) in enumerate(zip(images, captions)):
        x0 = GAP + i * (w + GAP)
        im.paste(Image.fromarray(np.kron(to_rgb(x), np.ones((K, K, 1), np.uint8))), (x0, BAR))
        dr.text((x0, 4), head, fill=INK, font=bold)
        dr.text((x0 + dr.textlength(head + " ", font=bold), 4), tail, fill=INK, font=plain)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_b600")
    ap.add_argument("--out", default=str(RESULTS / "figures" / "demo_preview.gif"))
    ap.add_argument("--grow", type=int, default=26, help="frames for one formation time")
    ap.add_argument("--heal", type=int, default=12, help="frames after the damage")
    a = ap.parse_args()
    dev = get_device()
    bold, plain = fonts()
    m5 = load_json(RESULTS / f"m5_compare{a.suffix}" / "results.json")
    frames = []
    for t in ("spots", "stripes", "labyrinth"):
        sd = m5[t]["best_seed"]
        _, nca, task, theta = load_run(RESULTS / "runs" / (t + a.suffix) / f"seed{sd}", dev)
        models = [NCAModel(nca, theta, t, T_form=task.cfg.steps + task.cfg.extra_steps), GSModel(t, dev)]
        seqs = []
        for m in models:
            every = m.T_form // a.grow
            s = m.init(1, L, L, 7)
            s1, grow = m.frames(s, a.grow * every, every)
            hurt = m.erase(s1, L // 3, 2 * L // 3, L // 3, 2 * L // 3)
            _, heal = m.frames(hurt, a.heal * every, every)
            seqs.append([m.image(z)[0] for z in [s, *grow, hurt, *heal]])
        cap = [("Evolved rule", f"({t}, 656 parameters)"), ("Gray-Scott", f"({models[1].n_params} parameters)")]
        frames += [panel(pair, cap, bold, plain) for pair in zip(*seqs)]
    save_gif(frames, a.out, fps=9, hold_last=6)
    p = Path(a.out)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]})")


if __name__ == "__main__":
    main()
