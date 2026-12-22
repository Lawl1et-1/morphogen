"""Differentiable version of the pattern fitness, for the backprop baseline.

Only two statistics of fitness.pattern_score are not differentiable: the Euler number and the
filled fraction, both computed on the image thresholded at 0.5. Here the threshold is a
sigmoid and the Euler number is its expectation when pixels are independent Bernoulli
variables, which equals the exact count on binary images. Everything else is unchanged.
Reported numbers always use the original (hard) fitness; this one is only a training loss.
"""
from __future__ import annotations

import torch

from . import fitness as F


class _LeakyClamp(torch.autograd.Function):
    """clamp(x, lo, hi) forward; saturated entries keep a small gradient (`leak`) backward,
    otherwise a rule whose state saturates gets no learning signal and stays dead."""

    @staticmethod
    def forward(ctx, x, lo, hi, leak):
        ctx.save_for_backward((x > lo) & (x < hi))
        ctx.leak = leak
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        (inside,) = ctx.saved_tensors
        return torch.where(inside, g, g * ctx.leak), None, None, None


def leaky_clamp(x: torch.Tensor, lo: float, hi: float, leak: float = 0.1) -> torch.Tensor:
    return _LeakyClamp.apply(x, lo, hi, leak)


def leaky_clamp01(x: torch.Tensor, leak: float = 0.1) -> torch.Tensor:
    return leaky_clamp(x, 0.0, 1.0, leak)


def soft_alive(raw: torch.Tensor, bound: float, width: float = 0.5) -> torch.Tensor:
    """1 - fraction of state entries pinned at the clamp, as a ramp: an entry counts from 0 at
    |raw| = bound - width to 1 at |raw| >= bound. `raw` (..., C, H, W) is the state before the
    clamp, so pinned entries still tell the rule which way to move."""
    return 1 - leaky_clamp01((raw.abs() - (bound - width)) / width).mean((-3, -2, -1))


def soft_euler_number(b: torch.Tensor) -> torch.Tensor:
    """Expected Euler number (8-connected, torus) of independent pixels with P(on) = b."""
    a, r = b, torch.roll(b, -1, -1)
    d = torch.roll(b, -1, -2)
    dr = torch.roll(r, -1, -2)
    na, nr, nd, ndr = 1 - a, 1 - r, 1 - d, 1 - dr
    q1 = a * nr * nd * ndr + na * r * nd * ndr + na * nr * d * ndr + na * nr * nd * dr
    q3 = na * r * d * dr + a * nr * d * dr + a * r * nd * dr + a * r * d * ndr
    qd = a * dr * nr * nd + na * ndr * r * d
    return (q1 - q3 - 2 * qd).sum((-2, -1)) / 4


def soft_pattern_score(x: torch.Tensor, target: str, wavelength: float, version: int = 2,
                       tau: float = 0.1) -> torch.Tensor:
    """Same formula as fitness.pattern_score with a soft threshold of width `tau`."""
    b = torch.sigmoid((x - 0.5) / tau)
    n_expected = x.shape[-1] ** 2 / (F.HEX_AREA * wavelength ** 2)
    euler = soft_euler_number(b) / n_expected
    fill = b.mean((-2, -1))
    aniso = F.orientation_anisotropy(x, wavelength, eps=1e-12)
    spec = sum(0.5 * F.spectral_band_score(x, wavelength, w) for w in F.SPEC_WIDTHS)
    t = {"iso": 1 - aniso, "aniso": aniso, "bimodality": (2 * x - 1).abs().mean((-2, -1))}
    if target == "spots":
        t["topo"], t["fill"] = F._gauss(euler, 1.0, 0.35), F._window(fill, 0.08, 0.45)
    else:
        t["topo"], t["fill"] = F._gauss(euler, 0.0, 0.25), F._window(fill, 0.3, 0.7)
    w = {2: F.TARGET_WEIGHTS, 3: F.TARGET_WEIGHTS_V3}[version][target]
    shape = sum(w[k] * t[k] for k in w)
    std = torch.sqrt(x.var((-2, -1)) + 1e-8)
    score = (std / 0.3).clamp(max=1) * spec * (F.SHAPE_FLOOR + (1 - F.SHAPE_FLOOR) * shape)
    if target == "labyrinth":
        score = score * F._window(aniso, 0.0, F.LABYRINTH_ISO_MAX, F.LABYRINTH_ISO_SOFT)
    return score
