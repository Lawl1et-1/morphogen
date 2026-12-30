"""Regularity of a pattern (never used for training) and a static null pattern (M11).

All measurements are made on binary images on a torus."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

from .fitness import _freq_grids, periodic_components, power_spectrum, radial_spectrum


def null_patterns(n: int, L: int, bandwidth: float, fill: float, wavelength: float = 11.5,
                  angle_sd: float | None = None, seed: int = 0) -> torch.Tensor:
    """(n, L, L) binary images: white noise, band-passed around the wavelength (Gaussian in log k,
    applied to the amplitude), thresholded so that a share `fill` is pigment. `angle_sd`: also
    restrict the orientation around one random direction per image (radians)."""
    g = torch.Generator().manual_seed(seed)
    K, th = _freq_grids(L, L, "cpu")
    w = torch.exp(-torch.log(K.clamp(min=1e-6) * wavelength / L) ** 2 / (2 * bandwidth ** 2))
    w[K < 0.5] = 0
    w = w.expand(n, L, L)
    noise = torch.randn(n, L, L, generator=g)
    if angle_sd is not None:
        th0 = math.pi * torch.rand(n, 1, 1, generator=g)
        d = torch.remainder(th - th0 + math.pi / 2, math.pi) - math.pi / 2  # axial distance
        w = w * torch.exp(-d ** 2 / (2 * angle_sd ** 2))
    x = torch.fft.ifft2(torch.fft.fft2(noise) * w).real
    q = torch.quantile(x.flatten(1), 1 - fill, dim=1)
    return (x > q[:, None, None]).float()


def _cv(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1) / v.mean()) if len(v) >= 3 and v.mean() > 0 else float("nan")


def spot_metrics(b: np.ndarray, min_area: int = 4) -> dict:
    """Area CV, mean aspect ratio and nearest-neighbour distance CV of the spots of one image."""
    H, W = b.shape
    size = np.array([H, W])
    lab, n = periodic_components(b)
    areas_all = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    areas, aspect, centres = [], [], []
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs]
    order = np.argsort(ids, kind="stable")
    pts = np.stack([ys, xs], 1)[order]
    for p in np.split(pts, np.cumsum(areas_all)[:-1]) if n else []:
        if len(p) < min_area:
            continue
        # circular mean as origin, then displacements wrapped to half a period
        c = np.angle(np.exp(2j * np.pi * p / size).mean(0)) / (2 * np.pi) * size
        d = (p - c + size / 2) % size - size / 2
        c, d = c + d.mean(0), d - d.mean(0)
        ev = np.linalg.eigvalsh(d.T @ d / len(d) + np.eye(2) / 12)  # 1/12: a pixel is a unit square
        areas.append(len(p))
        aspect.append(math.sqrt(ev[1] / ev[0]))
        centres.append(c)
    nn = []
    if len(centres) >= 3:
        c = np.array(centres)
        d = (c[:, None] - c[None] + size / 2) % size - size / 2
        dist = np.sqrt((d ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        nn = dist.min(1)
    return {"area_cv": _cv(areas), "area_cv_all": _cv(areas_all),
            "aspect": float(np.mean(aspect)) if aspect else float("nan"), "nn_cv": _cv(nn)}


def stripe_width_cv(b: np.ndarray) -> float:
    """CV of the half-width of the pigment, read at the local maxima of the distance transform."""
    H, W = b.shape
    if b.all() or not b.any():
        return float("nan")
    d = ndimage.distance_transform_edt(np.pad(b, ((H, H), (W, W)), mode="wrap"))[H:2 * H, W:2 * W]
    return _cv(d[b & (d >= ndimage.maximum_filter(d, 3, mode="wrap"))])


def peak_power(x: torch.Tensor, tol: float = 0.15) -> torch.Tensor:
    """Share of the non-DC power within `tol` (relative) of the peak wavenumber. (N,)"""
    pr = radial_spectrum(x)
    pr[:, 0] = 0
    kp = pr.argmax(1).float()[:, None, None]
    P = power_spectrum(x)
    K, _ = _freq_grids(*x.shape[-2:], x.device)
    return (P * ((K - kp).abs() <= tol * kp)).sum((-2, -1)) / P.sum((-2, -1)).clamp(min=1e-12)


def regularity(x: torch.Tensor, target: str) -> dict[str, float]:
    """Mean over the images of every metric that applies to the target (NaN images skipped)."""
    b = (x > 0.5)
    out = {"peak_power": float(peak_power(b.float()).mean())}
    bs = b.cpu().numpy()
    if target == "spots":
        rows = [spot_metrics(i) for i in bs]
        for k in rows[0]:
            v = np.array([r[k] for r in rows])
            out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    else:
        v = np.array([stripe_width_cv(i) for i in bs])
        out["width_cv"] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out
