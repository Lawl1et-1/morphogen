"""Classical pattern-forming models used as baselines.

* Gray-Scott reaction-diffusion (two species, Turing-type / self-replicating patterns)
* Wolpert positional-information model: a morphogen made at one edge, diffusing and
  decaying, read out with two thresholds -> French flag.

All models are batched over N independent grids and run on torch (CPU or GPU).
Boundaries are periodic for Gray-Scott, no-flux for the Wolpert model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def laplacian5(x: torch.Tensor, ax: float = 1.0) -> torch.Tensor:
    """5-point periodic Laplacian over the last two dims; x-direction weighted by `ax`."""
    lx = torch.roll(x, 1, -1) + torch.roll(x, -1, -1) - 2.0 * x
    ly = torch.roll(x, 1, -2) + torch.roll(x, -1, -2) - 2.0 * x
    return ax * lx + ly


# --------------------------------------------------------------------------- Gray-Scott
@dataclass
class GrayScottParams:
    F: float
    k: float
    Du: float = 0.16
    Dv: float = 0.08
    dt: float = 1.0
    # anisotropy: diffusion along x is multiplied by (ax_u, ax_v) for (u, v);
    # 1.0 = isotropic. Anisotropic diffusion orients Turing stripes (Shoji et al. 2002).
    ax_u: float = 1.0
    ax_v: float = 1.0


# Parameter sets (Du=0.16, Dv=0.08, dt=1, 5-point Laplacian, grid spacing 1).
# Chosen from Pearson's (1993) classification and checked with our own metrics
# (see results/m1_baselines and tests/test_baselines.py).
GS_PRESETS: dict[str, GrayScottParams] = {
    "spots": GrayScottParams(F=0.030, k=0.062),
    "stripes": GrayScottParams(F=0.037, k=0.060, ax_u=1.5),  # anisotropic u-diffusion
    "labyrinth": GrayScottParams(F=0.037, k=0.060),
}


def gray_scott_init(n: int, size: int, generator: torch.Generator | None = None,
                    device="cpu", noise: float = 0.02, seed_frac: float = 0.08,
                    seed_box: int = 3) -> torch.Tensor:
    """Random initial condition: u=1, v=0 plus noise, with v-seeds in random boxes.

    Returns (n, 2, size, size). `seed_frac` is the expected fraction of area covered
    by seed boxes, so the pattern can fill the domain within a few thousand steps.
    """
    g = generator
    u = torch.ones(n, size, size, device=device)
    v = torch.zeros(n, size, size, device=device)
    # seed boxes at random positions (vectorised: random mask dilated by a box)
    p = seed_frac / (seed_box * seed_box)
    centres = (torch.rand(n, 1, size, size, generator=g, device=device) < p).float()
    k = torch.ones(1, 1, seed_box, seed_box, device=device)
    pad = seed_box // 2
    cp = torch.nn.functional.pad(centres, (pad, pad, pad, pad), mode="circular")
    box = (torch.nn.functional.conv2d(cp, k) > 0).float()[:, 0]
    u = u - 0.5 * box
    v = v + 0.25 * box
    u = u + noise * torch.randn(n, size, size, generator=g, device=device)
    v = v + noise * torch.randn(n, size, size, generator=g, device=device)
    return torch.stack([u, v], 1).clamp(0, 1)


def gray_scott_step(state: torch.Tensor, p: GrayScottParams, n_steps: int = 1,
                    noise_std: float = 0.0, generator=None) -> torch.Tensor:
    """Advance (N,2,H,W) by n_steps explicit Euler steps. Optional additive noise on
    each step (used for the noise-robustness test)."""
    u, v = state[:, 0], state[:, 1]
    for _ in range(n_steps):
        uvv = u * v * v
        du = p.Du * laplacian5(u, p.ax_u) - uvv + p.F * (1.0 - u)
        dv = p.Dv * laplacian5(v, p.ax_v) + uvv - (p.F + p.k) * v
        u = u + p.dt * du
        v = v + p.dt * dv
        if noise_std > 0:
            u = u + noise_std * torch.randn(u.shape, generator=generator, device=u.device)
            v = v + noise_std * torch.randn(v.shape, generator=generator, device=v.device)
    return torch.stack([u, v], 1)


def gray_scott_visible(state: torch.Tensor, scale: float = 0.35) -> torch.Tensor:
    """Map the v field to a [0, 1] 'pigment' image (fixed scale, documented)."""
    return (state[:, 1] / scale).clamp(0, 1)


def run_gray_scott(name_or_params, n: int, size: int, steps: int, seed: int = 0,
                   device="cpu", record_every: int = 0, init: torch.Tensor | None = None):
    """Convenience runner. Returns final state and (optionally) a list of visible frames."""
    p = GS_PRESETS[name_or_params] if isinstance(name_or_params, str) else name_or_params
    g = torch.Generator(device=device).manual_seed(seed)
    s = gray_scott_init(n, size, g, device) if init is None else init.to(device)
    frames = []
    done = 0
    while done < steps:
        chunk = min(record_every or steps, steps - done)
        s = gray_scott_step(s, p, chunk)
        done += chunk
        if record_every:
            frames.append(gray_scott_visible(s).cpu())
    return s, frames


# ------------------------------------------------------------- Wolpert French flag
@dataclass
class WolpertParams:
    D: float = 0.2          # diffusion of the morphogen
    decay: float = 0.0008   # first-order decay (decay length sqrt(D/decay) ~ 16 px)
    source: float = 1.0     # concentration clamped in the source column (x = 0)
    th_hi: float | None = None  # thresholds; None -> set for 1/3 bands on the training width
    th_lo: float | None = None
    dt: float = 1.0


def wolpert_steady_profile(width: int, p: WolpertParams) -> torch.Tensor:
    """Run the 1-D model to (near) steady state; used to place the thresholds."""
    m = torch.zeros(1, 1, width)
    m = _wolpert_relax(m, p, 6000)
    return m[0, 0]


def _wolpert_relax(m: torch.Tensor, p: WolpertParams, steps: int, noise_std=0.0,
                   generator=None) -> torch.Tensor:
    """m: (N, H, W). No-flux boundaries, source clamped at x=0."""
    for _ in range(steps):
        mp = torch.nn.functional.pad(m.unsqueeze(1), (1, 1, 1, 1), mode="replicate")[:, 0]
        lap = (mp[:, 1:-1, 2:] + mp[:, 1:-1, :-2] + mp[:, 2:, 1:-1] + mp[:, :-2, 1:-1]
               - 4 * m)
        m = m + p.dt * (p.D * lap - p.decay * m)
        if noise_std > 0:
            m = m + noise_std * torch.randn(m.shape, generator=generator, device=m.device)
        m[:, :, 0] = p.source
    return m


def wolpert_thresholds(width: int, p: WolpertParams) -> tuple[float, float]:
    prof = wolpert_steady_profile(width, p)
    return float(prof[width // 3]), float(prof[2 * width // 3])


def wolpert_labels(m: torch.Tensor, th_hi: float, th_lo: float) -> torch.Tensor:
    """0 = high (near source), 1 = middle, 2 = low."""
    lab = torch.full_like(m, 1, dtype=torch.long)
    lab[m >= th_hi] = 0
    lab[m < th_lo] = 2
    return lab
