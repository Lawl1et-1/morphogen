"""Scan of the Gray-Scott (F, k) plane used to pick the presets (batched: one grid per
parameter pair).  python experiments/m1_gs_scan.py"""
import torch

from morphogen.baselines import GrayScottParams, gray_scott_init, gray_scott_step, gray_scott_visible
from morphogen.utils import RESULTS, get_device
from morphogen.viz import montage

Fs = [0.022, 0.026, 0.030, 0.034, 0.037, 0.040, 0.042, 0.046, 0.050, 0.055]
ks = [0.051, 0.055, 0.057, 0.059, 0.060, 0.061, 0.062, 0.063, 0.065]

if __name__ == "__main__":
    dev = get_device()
    FF, KK = torch.meshgrid(torch.tensor(Fs), torch.tensor(ks), indexing="ij")
    p = GrayScottParams(F=FF.reshape(-1, 1, 1).to(dev), k=KK.reshape(-1, 1, 1).to(dev))
    g = torch.Generator(device=dev).manual_seed(0)
    s = gray_scott_init(1, 96, g, dev).repeat(len(FF.reshape(-1)), 1, 1, 1)
    s = gray_scott_step(s, p, 8000)
    x = gray_scott_visible(s).cpu()
    titles = [f"F={f:.3f} k={k:.3f}" for f, k in zip(FF.reshape(-1).tolist(), KK.reshape(-1).tolist())]
    montage(list(x), titles, ncols=len(ks), figsize_per=1.5, path=RESULTS / "m1_baselines" / "gs_scan.png",
            suptitle="Gray-Scott scan (Du=0.16, Dv=0.08), t=8000, same initial condition")
