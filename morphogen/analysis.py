"""Comparison of evolved NCA rules with the classical models (M5).

Every model is wrapped in the same small interface so the same tests run on all of them:

    m.init(n, H, W, seed) -> state      m.run(state, steps) -> state
    m.image(state) -> (n, H, W) in [0,1] (pattern models) or labels (flag)
    m.erase(state, y0, y1, x0, x1)      m.perturb(state, sigma, generator)
    m.T_form   (steps to form a pattern)  m.n_params

Each model runs on its own time scale (Gray-Scott needs ~6000 explicit Euler steps, the
NCA 256 updates); tests are expressed in multiples of the model's formation time T_form.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .baselines import (GS_PRESETS, WolpertParams, _wolpert_relax, gray_scott_init,
                        gray_scott_step, gray_scott_visible, wolpert_labels, wolpert_thresholds)
from .fitness import (component_stats, flag_score, pattern_score, pattern_stats, radial_spectrum)
from .nca import NCA


# ======================================================================== models
class NCAModel:
    def __init__(self, nca: NCA, theta: np.ndarray, target: str, T_form: int = 256):
        self.nca, self.target, self.T_form = nca, target, T_form
        self.theta = torch.as_tensor(theta, dtype=torch.float32)[None]
        self.prep = nca.prepare(self.theta)
        self.n_params = nca.n_params
        self.name = "NCA"

    def init(self, n, H, W, seed):
        g = torch.Generator(device=self.nca.device).manual_seed(seed)
        self._g = g
        return self.nca.init_state(1, n, H, W, generator=g)

    def run(self, s, steps, noise_std=0.0):
        s, _ = self.nca.rollout(None, s, steps, generator=self._g, prep=self.prep,
                                noise_std=noise_std)
        return s

    def frames(self, s, steps, every):
        s, rec = self.nca.rollout(None, s, steps, record=list(range(every, steps + 1, every)),
                                  generator=self._g, prep=self.prep)
        return s, [rec[t] for t in sorted(rec)]

    def image(self, s):
        if self.target == "flag":
            return self.nca.labels(s)[0]
        return self.nca.visible(s)[0]

    def erase(self, s, y0, y1, x0, x1):
        s = s.clone()
        s[..., y0:y1, x0:x1] = 0.0
        return _src(self.nca, s)

    def perturb(self, s, sigma, g):
        sd = s.std(dim=(-2, -1), keepdim=True)
        s = s + sigma * sd * torch.randn(s.shape, generator=g, device=s.device)
        return _src(self.nca, s.clamp(-self.nca.cfg.bound, self.nca.cfg.bound))


def _src(nca, s):
    c = nca.cfg.source_channel
    if c is not None:
        s[..., c, :, :] = 0.0
        s[..., c, :, 0] = 1.0
    return s


class GSModel:
    def __init__(self, preset: str, device, T_form: int = 6000):
        self.p = GS_PRESETS[preset]
        self.device, self.T_form = device, T_form
        self.target = preset
        self.n_params = 5 if (self.p.ax_u != 1 or self.p.ax_v != 1) else 4  # F, k, Du, Dv (+aniso)
        self.name = "Gray-Scott"

    def init(self, n, H, W, seed):
        assert H == W
        self._g = torch.Generator(device=self.device).manual_seed(seed)
        return gray_scott_init(n, H, self._g, self.device)

    def run(self, s, steps, noise_std=0.0):
        return gray_scott_step(s, self.p, steps, noise_std=noise_std, generator=self._g)

    def frames(self, s, steps, every):
        out = []
        for _ in range(steps // every):
            s = self.run(s, every)
            out.append(s)
        return s, out

    def image(self, s):
        return gray_scott_visible(s)

    def erase(self, s, y0, y1, x0, x1):
        s = s.clone()
        s[:, 0, y0:y1, x0:x1] = 1.0  # homogeneous rest state u = 1, v = 0
        s[:, 1, y0:y1, x0:x1] = 0.0
        return s

    def perturb(self, s, sigma, g):
        sd = s.std(dim=(-2, -1), keepdim=True)
        return (s + sigma * sd * torch.randn(s.shape, generator=g, device=s.device)).clamp(0, 1)


class WolpertModel:
    def __init__(self, device, train_width=64, T_form: int = 6000):
        self.p = WolpertParams()
        self.hi, self.lo = wolpert_thresholds(train_width, self.p)
        self.device, self.T_form = device, T_form
        self.target = "flag"
        self.n_params = 4  # D, decay, two thresholds (source level fixed to 1)
        self.name = "Wolpert"

    def init(self, n, H, W, seed):
        self._g = torch.Generator(device=self.device).manual_seed(seed)
        m = torch.zeros(n, H, W, device=self.device)
        m[:, :, 0] = self.p.source
        return m

    def run(self, s, steps, noise_std=0.0):
        return _wolpert_relax(s, self.p, steps, noise_std=noise_std, generator=self._g)

    def frames(self, s, steps, every):
        out = []
        for _ in range(steps // every):
            s = self.run(s, every)
            out.append(s)
        return s, out

    def image(self, s):
        return wolpert_labels(s, self.hi, self.lo)

    def erase(self, s, y0, y1, x0, x1):
        s = s.clone()
        s[:, y0:y1, x0:x1] = 0.0
        s[:, :, 0] = self.p.source
        return s

    def perturb(self, s, sigma, g):
        sd = s.std(dim=(-2, -1), keepdim=True)
        s = s + sigma * sd * torch.randn(s.shape, generator=g, device=s.device)
        s[:, :, 0] = self.p.source
        return s


# ======================================================================== scoring
def score_images(img, target, wavelength=11.5):
    """Snapshot score of each image (n,) using the training statistics."""
    if target == "flag":
        return flag_score(img)[0]
    return pattern_score(img, target, wavelength)[0]


def describe(img, target, wavelength=11.5) -> dict:
    """Morphology summary (means over the batch)."""
    if target == "flag":
        sc, t = flag_score(img)
        return {"score": float(sc.mean()), "purity": float(t["purity"].mean()),
                "n_segments": float(t["n_segments"].mean()),
                "frac_3_bands": float((t["n_segments"] == 3).float().mean())}
    st = pattern_stats(img, wavelength)
    cs = component_stats(img)
    return {
        "score": float(score_images(img, target, wavelength).mean()),
        "wavelength": float(st["wavelength"].mean()), "aniso": float(st["aniso"].mean()),
        "euler_density": float(st["euler_density"].mean()), "fill": float(st["fill"].mean()),
        "bimodality": float(st["bimodality"].mean()),
        "n_components": float(cs["n_components"].mean()),
        "largest_frac": float(cs["largest_frac"].mean()),
    }


def normalised_radial_spectrum(img) -> np.ndarray:
    """Mean radial spectrum with k expressed in cycles/pixel bins (0..0.5), normalised."""
    pr = radial_spectrum(img).mean(0)
    pr[0] = 0
    pr = pr / pr.sum()
    return pr.cpu().numpy()


def spectrum_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 - Jensen-Shannon distance (base 2) between two normalised spectra."""
    m = 0.5 * (a + b)

    def kl(p, q):
        mask = p > 0
        return float((p[mask] * np.log2(p[mask] / q[mask])).sum())

    return 1.0 - np.sqrt(0.5 * kl(a, m) + 0.5 * kl(b, m))


# ======================================================================== tests
@dataclass
class EvalSpec:
    size: int = 64
    height: int | None = None  # flag: 32
    n: int = 16
    seed: int = 7


def formed(model, spec: EvalSpec, T=None):
    H = spec.height or spec.size
    s = model.init(spec.n, H, spec.size, spec.seed)
    return model.run(s, T or model.T_form)


def damage_test(model, s, frac=0.5, recover_mult=1.0, wavelength=11.5):
    """Erase a centred square of side frac*L (flag: a full-height band in the middle third),
    let the model run recover_mult*T_form steps; report score before / right after / after."""
    img0 = model.image(s)
    H, W = img0.shape[-2:]
    if model.target == "flag":
        y0, y1, x0, x1 = 0, H, W // 3, 2 * W // 3
    else:
        a = int(frac * W)
        y0, x0 = (H - a) // 2, (W - a) // 2
        y1, x1 = y0 + a, x0 + a
    s_d = model.erase(s, y0, y1, x0, x1)
    s_r = model.run(s_d, int(recover_mult * model.T_form))
    out = {}
    for k, st in (("before", s), ("damaged", s_d), ("recovered", s_r)):
        img = model.image(st)
        out[f"score_{k}"] = float(score_images(img, model.target, wavelength).mean())
        if model.target != "flag":
            win = img[..., y0:y1, x0:x1].float()
            out[f"window_std_{k}"] = float(win.std(dim=(-2, -1)).mean())
    out["recovery_ratio"] = out["score_recovered"] / max(out["score_before"], 1e-9)
    out["box"] = [y0, y1, x0, x1]
    return out, (s, s_d, s_r)


def perturb_test(model, s, sigmas=(0.5, 1.0, 2.0), recover_mult=1.0, wavelength=11.5, seed=11):
    """Add Gaussian noise (sigma x per-channel std of the formed state) once, then relax."""
    g = torch.Generator(device=s.device).manual_seed(seed)
    base = float(score_images(model.image(s), model.target, wavelength).mean())
    res = {"base": base}
    for sg in sigmas:
        sp = model.perturb(s, sg, g)
        sr = model.run(sp, int(recover_mult * model.T_form))
        res[f"sigma_{sg}"] = {
            "after_noise": float(score_images(model.image(sp), model.target, wavelength).mean()),
            "recovered": float(score_images(model.image(sr), model.target, wavelength).mean()),
        }
    return res


def long_run_test(model, s, mults=(2, 4, 8), wavelength=11.5):
    """Persistence: score after k*T_form further steps."""
    out = {}
    done = 0
    for m in mults:
        s = model.run(s, (m - done) * model.T_form)
        done = m
        out[f"x{m}"] = float(score_images(model.image(s), model.target, wavelength).mean())
    return out
