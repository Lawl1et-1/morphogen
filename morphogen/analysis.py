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

import itertools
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

    def reseed(self, s, y0, y1, x0, x1):
        """Replace the box by naive cells drawn from the training initial-condition law."""
        s = s.clone()
        fresh = self.nca.cfg.init_noise * torch.randn(s[..., y0:y1, x0:x1].shape,
                                                      generator=self._g, device=s.device)
        s[..., y0:y1, x0:x1] = fresh
        return _src(self.nca, s)


def _src(nca, s):
    c = nca.cfg.source_channel
    if c is not None:
        s[..., c, :, :] = 0.0
        s[..., c, :, 0] = 1.0
    return s


class GSModel:
    """Gray-Scott preset. `binarised`: same dynamics, but the image is thresholded at 0.5, like
    the almost black-and-white pigment of the evolved rules (fair baseline, M9)."""

    def __init__(self, preset: str, device, T_form: int = 6000, binarised: bool = False):
        self.p = GS_PRESETS[preset]
        self.device, self.T_form = device, T_form
        self.target = preset
        self.n_params = 5 if (self.p.ax_u != 1 or self.p.ax_v != 1) else 4  # F, k, Du, Dv (+aniso)
        self.binarised = binarised
        self.name = "Gray-Scott, binarised" if binarised else "Gray-Scott"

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
        x = gray_scott_visible(s)
        return (x > 0.5).float() if self.binarised else x

    def erase(self, s, y0, y1, x0, x1):
        s = s.clone()
        s[:, 0, y0:y1, x0:x1] = 1.0  # homogeneous rest state u = 1, v = 0
        s[:, 1, y0:y1, x0:x1] = 0.0
        return s

    def perturb(self, s, sigma, g):
        sd = s.std(dim=(-2, -1), keepdim=True)
        return (s + sigma * sd * torch.randn(s.shape, generator=g, device=s.device)).clamp(0, 1)

    def reseed(self, s, y0, y1, x0, x1):
        """Replace the box by a fresh draw of the GS initial condition (noise + seed boxes)."""
        s = s.clone()
        fresh = gray_scott_init(s.shape[0], s.shape[-1], self._g, self.device)
        s[..., y0:y1, x0:x1] = fresh[..., y0:y1, x0:x1]
        return s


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

    def reseed(self, s, y0, y1, x0, x1):
        return self.erase(s, y0, y1, x0, x1)  # the model's initial condition is m = 0


# ======================================================================== scoring
def score_images(img, target, wavelength=11.5, version=2):
    """Snapshot score of each image (n,) using the training statistics."""
    if target == "flag":
        return flag_score(img, version)[0]
    return pattern_score(img, target, wavelength, version)[0]


def describe(img, target, wavelength=11.5) -> dict:
    """Morphology summary (means over the batch)."""
    if target == "flag":
        sc, t = flag_score(img)
        return {"score": float(sc.mean()),
                "score_v3": float(score_images(img, target, version=3).mean()),
                "min_frac": float(t["min_frac"].mean()), "purity": float(t["purity"].mean()),
                "posinfo": float(t["posinfo"].mean()), "profile": float(t["profile"].mean()),
                "n_segments": float(t["n_segments"].mean()),
                "frac_3_bands": float((t["n_segments"] == 3).float().mean()),
                "frac_flag": float(has_three_bands(img).float().mean())}
    st = pattern_stats(img, wavelength)
    cs = component_stats(img)
    return {
        "score": float(score_images(img, target, wavelength).mean()),
        "score_v3": float(score_images(img, target, wavelength, 3).mean()),
        "wavelength": float(st["wavelength"].mean()), "aniso": float(st["aniso"].mean()),
        "euler_density": float(st["euler_density"].mean()), "fill": float(st["fill"].mean()),
        "bimodality": float(st["bimodality"].mean()),
        "n_components": float(cs["n_components"].mean()),
        "largest_frac": float(cs["largest_frac"].mean()),
    }


def has_three_bands(labels, min_width: float = 0.1) -> torch.Tensor:
    """(n,) bool: the column-majority labels form exactly three bands of three different
    classes, each at least `min_width` of the tissue wide."""
    maj = _column_major(labels).cpu().numpy()
    out = []
    for m in maj:
        starts = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1]
        widths = np.diff(np.r_[starts, len(m)])
        out.append(bool(len(starts) == 3 and len(set(m[starts].tolist())) == 3
                        and widths.min() >= min_width * len(m)))
    return torch.tensor(out)


def classify_morphology(aniso: float, euler_density: float) -> str:
    """Pattern type from two statistics (the rule used for the M7 table): oriented power means
    stripes, many isolated blobs mean spots, anything else is labyrinth-like."""
    if aniso > 0.5:
        return "stripes"
    return "spots" if euler_density > 0.5 else "labyrinth"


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


def permutation_p(a, b) -> float:
    """Exact two-sided permutation test on the difference of means of two small samples.
    With 5 seeds against 5 the smallest possible value is 2/252 = 0.008."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pool, n, tot = np.r_[a, b], len(a), a.sum() + b.sum()
    obs = abs(a.mean() - b.mean())
    diffs = [abs(s / n - (tot - s) / len(b))
             for s in (pool[list(i)].sum() for i in itertools.combinations(range(len(pool)), n))]
    return float(np.mean(np.array(diffs) >= obs - 1e-12))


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


def _window_activity(img, box, target):
    """Pattern inside the damaged window relative to outside it:
    min(fill_in / fill_out, std_in / std_out), clipped to [0, 1.5]. 1 = the window is as
    densely and as strongly patterned as the undamaged tissue, 0 = empty / flat."""
    y0, y1, x0, x1 = box
    img = img.float()
    win = img[..., y0:y1, x0:x1]
    mask = torch.ones(img.shape[-2:], dtype=torch.bool, device=img.device)
    mask[y0:y1, x0:x1] = False
    out = img[..., mask]
    fill_r = (win > 0.5).float().mean((-2, -1)) / (out > 0.5).float().mean(-1).clamp(min=1e-6)
    std_r = win.std(dim=(-2, -1)) / out.std(-1).clamp(min=1e-6)
    return torch.minimum(fill_r, std_r).clamp(0, 1.5)


def damage_test(model, s, frac=0.5, mults=(0.25, 0.5, 1, 2, 4), wavelength=11.5):
    """Damage a formed pattern and let it relax for k * T_form steps (k in `mults`).
    Box: centred square of side frac * L (flag: full-height band over the middle third).
    Two damage modes: 'rest' = set to the model's rest state (zeros / u=1,v=0), so regrowth
    must come from the surrounding tissue; 'reseed' = replace by naive cells drawn from the
    model's own initial-condition distribution.
    Reports the global snapshot score and the window activity (pattern inside the window
    relative to outside; flag: fraction of window columns with the right majority label)."""
    img0 = model.image(s)
    H, W = img0.shape[-2:]
    if model.target == "flag":
        box = (0, H, W // 3, 2 * W // 3)
    else:
        a = int(frac * W)
        box = ((H - a) // 2, (H - a) // 2 + a, (W - a) // 2, (W - a) // 2 + a)
    y0, y1, x0, x1 = box

    def window(img):
        if model.target == "flag":
            ref = _column_major(img0)[..., x0:x1]
            return float((_column_major(img)[..., x0:x1] == ref).float().mean())
        return float(_window_activity(img, box, model.target).mean())

    out = {"box": list(box), "score_before": float(score_images(img0, model.target, wavelength).mean()),
           "window_before": window(img0)}
    states = {"before": s}
    for mode in ("rest", "reseed"):
        sd = model.erase(s, *box) if mode == "rest" else model.reseed(s, *box)
        states[f"{mode}_damaged"] = sd
        out[f"{mode}_window_damaged"] = window(model.image(sd))
        cur, done = sd, 0
        t80 = float("inf")
        for k in mults:
            cur = model.run(cur, int(round((k - done) * model.T_form)))
            done = k
            img = model.image(cur)
            out[f"{mode}_score_x{k}"] = float(score_images(img, model.target, wavelength).mean())
            out[f"{mode}_window_x{k}"] = w = window(img)
            states[f"{mode}_x{k}"] = cur
            if w >= 0.8 * out["window_before"] and t80 == float("inf"):
                t80 = k
        out[f"{mode}_t80"] = t80  # first sampled time (in T_form) with >= 80 % of window activity
    return out, states


def _column_major(lab):
    """Majority label per column: (..., W)."""
    oh = torch.nn.functional.one_hot(lab.long(), 3).float().mean(-3)  # (..., W, 3)
    return oh.argmax(-1)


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
