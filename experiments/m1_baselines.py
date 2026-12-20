"""M1: run the classical baselines, measure them with the same statistics used as
fitness, and save a gallery, GIFs and a metrics json.

    python experiments/m1_baselines.py [--config configs/baselines.yaml]
"""
from __future__ import annotations

import argparse

import torch

from morphogen.baselines import (GS_PRESETS, WolpertParams, _wolpert_relax, gray_scott_init,
                                 gray_scott_step, gray_scott_visible, run_gray_scott,
                                 wolpert_labels, wolpert_thresholds)
from morphogen.fitness import component_stats, flag_score, pattern_score, pattern_stats
from morphogen.utils import RESULTS, get_device, load_config, save_json, seed_everything
from morphogen.viz import labels_to_rgb, label_frame, montage, save_gif, to_rgb, upscale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baselines.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    dev = get_device(None if cfg["device"] == "auto" else cfg["device"])
    out = RESULTS / "m1_baselines"
    out.mkdir(parents=True, exist_ok=True)
    wl = cfg["wavelength"]
    gcfg = cfg["gray_scott"]

    metrics = {"gray_scott": {}, "wolpert": {}}
    gallery, titles = [], []
    for L in gcfg["sizes"]:
        for name, p in GS_PRESETS.items():
            s, _ = run_gray_scott(name, gcfg["n"], L, gcfg["steps"][L], seed=cfg["seed"], device=dev)
            x = gray_scott_visible(s)
            x2 = gray_scott_visible(gray_scott_step(s, p, 500))
            st = pattern_stats(x, wl)
            cs = component_stats(x)
            scores = {t: pattern_score(x, t, wl)[0] for t in GS_PRESETS}
            m = {k: [float(v.mean()), float(v.std())] for k, v in st.items()}
            m.update({f"ncomp": [float(cs["n_components"].mean()), float(cs["n_components"].std())]})
            m["score_as"] = {t: [float(v.mean()), float(v.std())] for t, v in scores.items()}
            m["pixel_change_500"] = float((x2 - x).abs().mean())
            m["params"] = {"F": p.F, "k": p.k, "Du": p.Du, "Dv": p.Dv, "ax_u": p.ax_u, "ax_v": p.ax_v}
            metrics["gray_scott"][f"{name}_L{L}"] = m
            gallery += [x[0], x[1]]
            titles += [f"GS {name} L={L} #0", f"GS {name} L={L} #1"]
            print(f"L={L} {name}: wl={m['wavelength'][0]:.2f} aniso={m['aniso'][0]:.2f} "
                  f"euler={m['euler_density'][0]:.2f} scores="
                  + " ".join(f"{t}:{v[0]:.2f}" for t, v in m["score_as"].items()))

    # emergence GIFs
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    for name, p in GS_PRESETS.items():
        s = gray_scott_init(1, gcfg["gif_size"], gen, dev)
        frames = []
        for t in range(0, gcfg["gif_steps"] + 1, gcfg["gif_every"]):
            if t:
                s = gray_scott_step(s, p, gcfg["gif_every"])
            frames.append(label_frame(upscale(to_rgb(gray_scott_visible(s)[0]), 2),
                                      f"Gray-Scott {name}  t={t}"))
        save_gif(frames, out / f"gs_{name}.gif", fps=15)

    # Wolpert French flag
    wc = cfg["wolpert"]
    p = WolpertParams()
    hi, lo = wolpert_thresholds(wc["width"], p)
    m = _wolpert_relax(torch.zeros(4, wc["height"], wc["width"], device=dev), p, wc["steps"])
    lab = wolpert_labels(m, hi, lo)
    sc, t = flag_score(lab)
    metrics["wolpert"] = {"thresholds": [hi, lo], "score": float(sc.mean()),
                          "n_segments": float(t["n_segments"].mean()),
                          "params": vars(p)}
    gallery += [labels_to_rgb(lab[0]), (m[0] / p.source).clamp(0, 1)]
    titles += ["Wolpert flag (labels)", "Wolpert morphogen"]
    print(f"Wolpert flag score {float(sc.mean()):.3f}")

    montage(gallery, titles, ncols=4, path=out / "gallery.png",
            suptitle="Classical baselines (Gray-Scott presets, Wolpert gradient)")
    save_json(metrics, out / "metrics.json")


if __name__ == "__main__":
    main()
