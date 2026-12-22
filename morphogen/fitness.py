"""Pattern statistics and target fitness functions.

Nothing here compares a pattern to a target image pixel by pixel. Every score is a
function of summary statistics (spectrum, orientation, topology, fill, contrast,
column profiles), so any pattern with the right statistics scores well, wherever its
spots or stripes happen to be. See docs/fitness.md for the exact definitions.

Conventions: a "pattern" is a float tensor (N, H, W) with values in [0, 1]
(1 = pigment). Spectral metrics assume square grids.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

HEX_AREA = 2.0 / math.sqrt(3.0)  # area per spot of a hex lattice with row spacing 1


# ------------------------------------------------------------------ spectra
def _freq_grids(H: int, W: int, device):
    fy = torch.fft.fftfreq(H, d=1.0 / H, device=device)  # integer cycles per grid
    fx = torch.fft.fftfreq(W, d=1.0 / W, device=device)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    K = torch.sqrt(FX ** 2 + FY ** 2)
    theta = torch.atan2(FY, FX)
    return K, theta


def power_spectrum(x: torch.Tensor) -> torch.Tensor:
    """|FFT(x - mean)|^2, shape (N, H, W)."""
    X = torch.fft.fft2(x - x.mean((-2, -1), keepdim=True))
    return X.real ** 2 + X.imag ** 2


def radial_spectrum(x: torch.Tensor) -> torch.Tensor:
    """Power summed over rings of integer radius k (cycles per grid). (N, L//2+1)."""
    N, H, W = x.shape
    P = power_spectrum(x)
    K, _ = _freq_grids(H, W, x.device)
    nb = min(H, W) // 2 + 1
    kb = torch.round(K).long().clamp(max=nb)  # bin nb collects corners (dropped)
    out = torch.zeros(N, nb + 1, device=x.device, dtype=P.dtype)
    out.scatter_add_(1, kb.flatten().expand(N, -1), P.reshape(N, -1))
    return out[:, :nb]


def dominant_wavelength(x: torch.Tensor) -> torch.Tensor:
    """Wavelength (pixels) of the radial-spectrum peak, refined by a 3-bin centroid."""
    L = x.shape[-1]
    pr = radial_spectrum(x)
    pr[:, 0] = 0
    kmax = pr.argmax(1)
    ks = torch.arange(pr.shape[1], device=x.device, dtype=pr.dtype)
    lo = (kmax - 1).clamp(min=1)
    hi = (kmax + 1).clamp(max=pr.shape[1] - 1)
    num = torch.zeros_like(kmax, dtype=pr.dtype)
    den = torch.zeros_like(kmax, dtype=pr.dtype)
    for off in (lo, kmax, hi):
        w = pr.gather(1, off[:, None])[:, 0]
        num += w * ks[off]
        den += w
    kc = num / den.clamp(min=1e-12)
    return L / kc.clamp(min=1e-6)


def _band_weight(K: torch.Tensor, k_target: float, width: float = 0.25) -> torch.Tensor:
    """Gaussian in log-wavenumber around k_target (cycles per grid)."""
    Kc = K.clamp(min=1e-6)
    w = torch.exp(-(torch.log(Kc / k_target) ** 2) / (2 * width ** 2))
    w[K < 0.5] = 0.0
    return w


def spectral_band_score(x: torch.Tensor, wavelength: float, width: float = 0.25):
    """Fraction of (non-DC) power near the target wavelength. In [0, 1]."""
    N, H, W = x.shape
    P = power_spectrum(x)
    K, _ = _freq_grids(H, W, x.device)
    w = _band_weight(K, W / wavelength, width)
    tot = P.sum((-2, -1)).clamp(min=1e-12)
    return (P * w).sum((-2, -1)) / tot


def orientation_anisotropy(x: torch.Tensor, wavelength: float | None = None,
                           width: float = 0.35, eps: float = 0.0) -> torch.Tensor:
    """|<exp(2 i theta)>| of spectral power (optionally weighted around the target
    wavelength). 0 = isotropic (spots, labyrinths), 1 = perfectly parallel stripes."""
    N, H, W = x.shape
    P = power_spectrum(x)
    K, th = _freq_grids(H, W, x.device)
    if wavelength is None:
        w = (K >= 0.5).to(P.dtype)
    else:
        w = _band_weight(K, W / wavelength, width)
    Pw = P * w
    c = (Pw * torch.cos(2 * th)).sum((-2, -1))
    s = (Pw * torch.sin(2 * th)).sum((-2, -1))
    # eps > 0 only when training by backprop: sqrt(0) has no gradient on a uniform field
    return torch.sqrt(c ** 2 + s ** 2 + eps) / Pw.sum((-2, -1)).clamp(min=1e-12)


def stripe_angle(x: torch.Tensor) -> torch.Tensor:
    """Dominant wave-vector angle (radians, mod pi); stripes run perpendicular to it."""
    N, H, W = x.shape
    P = power_spectrum(x)
    K, th = _freq_grids(H, W, x.device)
    Pw = P * (K >= 0.5)
    c = (Pw * torch.cos(2 * th)).sum((-2, -1))
    s = (Pw * torch.sin(2 * th)).sum((-2, -1))
    return 0.5 * torch.atan2(s, c)


# ------------------------------------------------------------------ topology
def euler_number(b: torch.Tensor) -> torch.Tensor:
    """Euler characteristic (8-connected foreground) of binary images on a torus,
    via 2x2 quad counting (Gray 1971). b: (N,H,W) bool/float. Returns (N,) float."""
    b = b.float()
    a = b
    r = torch.roll(b, -1, -1)
    d = torch.roll(b, -1, -2)
    dr = torch.roll(r, -1, -2)
    s = a + r + d + dr
    q1 = (s == 1).sum((-2, -1)).float()
    q3 = (s == 3).sum((-2, -1)).float()
    diag = ((a == dr) & (r == d) & (a != r)).sum((-2, -1)).float()  # 2-quads on diagonal
    # 8-connectivity: E = (Q1 - Q3 - 2 QD) / 4
    return (q1 - q3 - 2.0 * diag) / 4.0


def periodic_components(b: np.ndarray):
    """Label 8-connected components of a 2-D bool array on a torus.
    Returns (labels, n) with labels in 0..n (0 = background)."""
    lab, n = ndimage.label(b, structure=np.ones((3, 3), int))
    if n == 0:
        return lab, 0
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union_edges(e1, e2):
        # e1, e2 are adjacent edges (1-D label arrays); 8-connectivity -> check +-1 shift
        for sh in (-1, 0, 1):
            a = e1
            bb = np.roll(e2, sh)
            m = (a > 0) & (bb > 0)
            for i, j in zip(a[m], bb[m]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    union_edges(lab[0, :], lab[-1, :])
    union_edges(lab[:, 0], lab[:, -1])
    roots = np.array([find(i) for i in range(n + 1)])
    uniq, inv = np.unique(roots, return_inverse=True)
    lab = inv[lab]
    # background (label 0) maps to the index of root 0 which is 0 (root of 0 is 0)
    return lab, len(uniq) - 1


def component_stats(x: torch.Tensor, thr: float = 0.5) -> dict:
    """Connected-component summary per pattern (CPU, for reporting)."""
    bs = (x > thr).cpu().numpy()
    out = {"n_components": [], "largest_frac": [], "mean_area": []}
    for b in bs:
        lab, n = periodic_components(b)
        if n == 0:
            out["n_components"].append(0)
            out["largest_frac"].append(0.0)
            out["mean_area"].append(0.0)
            continue
        areas = np.bincount(lab.ravel())[1:]
        out["n_components"].append(int(n))
        out["largest_frac"].append(float(areas.max() / max(areas.sum(), 1)))
        out["mean_area"].append(float(areas.mean()))
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ summary stats
def pattern_stats(x: torch.Tensor, wavelength: float) -> dict[str, torch.Tensor]:
    """All statistics used by the pattern fitness functions (batched, on device)."""
    L = x.shape[-1]
    b = x > 0.5
    n_expected = (L * L) / (HEX_AREA * wavelength ** 2)
    return {
        "spec": spectral_band_score(x, wavelength, SPEC_WIDTHS[0]),
        "aniso": orientation_anisotropy(x, wavelength),
        "euler_density": euler_number(b) / n_expected,
        "fill": b.float().mean((-2, -1)),
        "bimodality": (2 * x - 1).abs().mean((-2, -1)),
        "std": x.std((-2, -1)),
        "wavelength": dominant_wavelength(x),
    }


def _window(v: torch.Tensor, lo: float, hi: float, soft: float = 0.1) -> torch.Tensor:
    """1 inside [lo, hi], Gaussian fall-off outside."""
    d = torch.relu(lo - v) + torch.relu(v - hi)
    return torch.exp(-(d / soft) ** 2)


def _gauss(v: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    return torch.exp(-((v - mu) / sd) ** 2 / 2)


TARGET_WEIGHTS = {
    # shape terms (all in [0, 1]); they multiply the spectral gate, see pattern_score
    "spots": {"iso": 0.25, "topo": 0.40, "fill": 0.15, "bimodality": 0.20},
    "stripes": {"aniso": 0.45, "topo": 0.20, "fill": 0.15, "bimodality": 0.20},
    "labyrinth": {"iso": 0.30, "topo": 0.35, "fill": 0.15, "bimodality": 0.20},
}
# Pattern fitness v3 = v2 without the bimodality term, remaining weights renormalised.
# Bimodality rewards a binary image, whose sharp edges put power in the harmonics that the
# spectral term penalises, so the two terms pull against each other (see DECISIONS.md).
TARGET_WEIGHTS_V3 = {
    t: {k: v / (1 - w["bimodality"]) for k, v in w.items() if k != "bimodality"}
    for t, w in TARGET_WEIGHTS.items()
}
SPEC_WIDTHS = (0.25, 0.6)  # narrow + wide log-wavenumber bands (wide = shaping signal)
SHAPE_FLOOR = 0.3          # score = gate * spec * (SHAPE_FLOOR + (1-SHAPE_FLOOR) * shape)
# Labyrinth v2: isotropy is a multiplicative gate (1 for aniso <= 0.4, Gaussian fall-off
# with width 0.25 above). With iso only an additive shape term, 3/5 labyrinth seeds
# converged to oriented stripes (aniso ~0.85) and still scored like the isotropic ones.
LABYRINTH_ISO_MAX, LABYRINTH_ISO_SOFT = 0.4, 0.25


def pattern_terms(x: torch.Tensor, target: str, wavelength: float) -> dict[str, torch.Tensor]:
    """Per-term scores in [0,1] for a pattern target."""
    s = pattern_stats(x, wavelength)
    wide = spectral_band_score(x, wavelength, SPEC_WIDTHS[1])
    t = {
        "spec": 0.5 * s["spec"] + 0.5 * wide,
        "bimodality": s["bimodality"],
        "contrast_gate": (s["std"] / 0.3).clamp(0, 1),
    }
    if target == "spots":
        t["iso"] = 1 - s["aniso"]
        t["topo"] = _gauss(s["euler_density"], 1.0, 0.35)
        t["fill"] = _window(s["fill"], 0.08, 0.45)
    elif target == "stripes":
        t["aniso"] = s["aniso"]
        t["topo"] = _gauss(s["euler_density"], 0.0, 0.25)
        t["fill"] = _window(s["fill"], 0.3, 0.7)
    elif target == "labyrinth":
        t["iso"] = 1 - s["aniso"]
        t["topo"] = _gauss(s["euler_density"], 0.0, 0.25)
        t["fill"] = _window(s["fill"], 0.3, 0.7)
        t["iso_gate"] = _window(s["aniso"], 0.0, LABYRINTH_ISO_MAX, LABYRINTH_ISO_SOFT)
    else:
        raise ValueError(target)
    return t


def pattern_score(x: torch.Tensor, target: str, wavelength: float, version: int = 2):
    """Static score of a snapshot in [0, 1] (version 2 = original, 3 = no bimodality):
        contrast_gate * spec * (SHAPE_FLOOR + (1 - SHAPE_FLOOR) * sum_k w_k * term_k)
    The spectrum is a multiplicative gate: without structure at the target wavelength
    nothing else counts (otherwise high-contrast pixel noise scores ~0.3, see DECISIONS)."""
    t = pattern_terms(x, target, wavelength)
    w = {2: TARGET_WEIGHTS, 3: TARGET_WEIGHTS_V3}[version][target]
    shape = sum(w[k] * t[k] for k in w)
    t["shape"] = shape
    score = t["contrast_gate"] * t["spec"] * (SHAPE_FLOOR + (1 - SHAPE_FLOOR) * shape)
    if "iso_gate" in t:
        score = score * t["iso_gate"]
    return score, t


# ------------------------------------------------------------------ French flag
def _class_maps(labels: torch.Tensor, n_classes: int = 3) -> torch.Tensor:
    """(N, H, W) int labels or (N, K, H, W) class probabilities -> (N, H, W, K) float."""
    if labels.dim() == 4:
        return labels.permute(0, 2, 3, 1).float()
    return torch.nn.functional.one_hot(labels.long(), n_classes).float()


def flag_terms(labels: torch.Tensor, n_classes: int = 3) -> dict[str, torch.Tensor]:
    """Score 'three contiguous bands across x, uniform along y' from a label map
    (N, H, W) of ints in [0, n_classes), or soft class probabilities (N, K, H, W).
    Uses only column statistics."""
    onehot = _class_maps(labels, n_classes)  # N,H,W,K
    N, H, W, _ = onehot.shape
    col = onehot.mean(1)  # N, W, K: class fractions per column
    purity, major = col.max(-1)  # N, W
    frac = col.mean(1)  # N, K
    ent = -(frac * torch.log(frac.clamp(min=1e-9))).sum(-1) / math.log(n_classes)
    major_np = major.cpu().numpy()
    band = np.zeros(N)
    nseg_arr = np.zeros(N)
    for i in range(N):
        m = major_np[i]
        change = np.flatnonzero(m[1:] != m[:-1]) + 1
        starts = np.r_[0, change]
        widths = np.diff(np.r_[starts, W])
        segl = m[starts]
        nseg = len(starts)
        nseg_arr[i] = nseg
        if nseg == 3 and len(set(segl.tolist())) == 3:
            err = np.abs(widths / W - 1 / 3).sum() / (4 / 3)
            band[i] = 1.0 - err
        else:
            band[i] = 0.3 * math.exp(-abs(nseg - 3) / 2.0)
    return {
        "purity": purity.mean(1),
        "coverage": ent,
        "band": torch.as_tensor(band, dtype=torch.float32, device=labels.device),
        "n_segments": torch.as_tensor(nseg_arr, dtype=torch.float32, device=labels.device),
    }


FLAG_WEIGHTS = {"purity": 0.3, "coverage": 0.3, "band": 0.4}  # v1, kept for the record


def _thirds_profile(W: int, n_classes: int = 3, device=None) -> torch.Tensor:
    """(W, K) one-hot column profile of K equal contiguous bands."""
    idx = torch.clamp((torch.arange(W, device=device) * n_classes) // W, max=n_classes - 1)
    return torch.nn.functional.one_hot(idx, n_classes).float()


def flag_profile_match(labels: torch.Tensor, n_classes: int = 3) -> torch.Tensor:
    """Best match (over the K! orderings of the classes) between the column class
    fractions and an ideal K-band profile: 1 - mean_x TV(col_x, ideal_x). (N,)"""
    import itertools
    col = _class_maps(labels, n_classes).mean(1)  # N,W,K
    N, W = col.shape[:2]
    ideal = _thirds_profile(W, n_classes, labels.device)
    best = torch.zeros(N, device=labels.device)
    for perm in itertools.permutations(range(n_classes)):
        tv = 0.5 * (col[..., list(perm)] - ideal).abs().sum(-1).mean(-1)
        best = torch.maximum(best, 1 - tv)
    return best


def flag_positional_info(labels: torch.Tensor, n_classes: int = 3) -> torch.Tensor:
    """Mutual information between a cell's class and its column, I(class; x) / log K.
    0 for a uniform tissue and for x-independent noise, 1 for K pure equal bands.
    (N,)"""
    col = _class_maps(labels, n_classes).mean(1).clamp(min=1e-9)  # N,W,K
    p = col.mean(1)  # N,K
    h = -(p * p.log()).sum(-1)
    h_cond = -(col * col.log()).sum(-1).mean(-1)
    return ((h - h_cond) / math.log(n_classes)).clamp(0, 1)


FLAG_MIN_FRAC = 0.25  # smallest class fraction that gets full credit in flag v3


def flag_score(labels: torch.Tensor, version: int = 2, gate_strength: float = 1.0):
    """v2 (default): score = sqrt(positional_info * profile).
    positional_info (mutual information of class and column) is 0 for both easy
    non-solutions - salt-and-pepper noise (v1 exploit) and a single uniform class
    (the first v2 attempt) - and grows with any x-dependent structure; profile
    (best column-profile match to three equal bands) adds order and contiguity.
    Noise -> ~0, uniform -> 0, two bands -> 0.65, many thin bands -> ~0.6, flag -> 1.
    v3: v2 times a gate on the smallest class fraction, min(1, f_min / 0.25), so a tissue
    that leaves one class out scores 0. `gate_strength` in [0, 1] fades the gate in
    (0 = v2, 1 = full gate); reported v3 scores always use 1."""
    t = flag_terms(labels)
    if version == 1:
        return sum(FLAG_WEIGHTS[k] * t[k] for k in FLAG_WEIGHTS), t
    t["posinfo"] = flag_positional_info(labels)
    t["profile"] = flag_profile_match(labels)
    score = (t["posinfo"] * t["profile"]).clamp(min=0).sqrt()
    t["min_frac"] = _class_maps(labels).mean((1, 2)).min(-1).values
    if version == 3:
        gate = (t["min_frac"] / FLAG_MIN_FRAC).clamp(0, 1)
        score = score * (1 - gate_strength + gate_strength * gate)
    return score, t


# ------------------------------------------------------------------ combined
def stability_factor(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """1 if the pattern did not change between snapshots, 0 if mean |dx| >= 0.3."""
    d = (x1 - x0).abs().mean((-2, -1))
    return (1 - d / 0.3).clamp(0, 1)


def combine(score_t: torch.Tensor, score_t2: torch.Tensor, stab: torch.Tensor,
            alive: torch.Tensor) -> torch.Tensor:
    """Final fitness of one rollout: mean of the static scores at T and T+dT,
    scaled by pixel stability (0.4 .. 1) and by `alive` (0 if the state blew up)."""
    return 0.5 * (score_t + score_t2) * (0.4 + 0.6 * stab) * alive
