"""Rule interpretation (M6).

1. Sparse regression (SINDy-style STLSQ) of the learned update f(perception) onto libraries
   of increasing richness:
       R    : polynomial reaction terms in the local state (degree <= 3)
       RD   : R + linear (cross-)diffusion terms  lap(s_j)
       RDG  : RD + linear gradient terms  d_x s_j, d_y s_j
       FULL : RDG + state-dependent diffusion s_i * lap(s_j) + gradient products
   If RD explains (almost) as much as FULL, the evolved rule *is* a reaction-diffusion
   system in disguise. The pipeline is validated on Gray-Scott data, where it must recover the
   true equations.
2. Filter importance: share of the update's variance attributable to each perception type
   (identity / d_x / d_y / Laplacian), and causal ablations (zero the weights reading a
   filter type and re-run the rule).
3. Linear stability: homogeneous fixed point(s) of the rule, Jacobian w.r.t. each filter,
   exact lattice dispersion relation  growth(k) = max |eig(I + r * sum_f J_f sigma_f(k))|,
   predicted wavelength vs observed wavelength, and whether the instability is
   diffusion-driven (Turing: stable at k = 0, unstable at finite k).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .nca import FILTER_NAMES, NCA


# ======================================================================== data
@torch.no_grad()
def collect_samples(nca: NCA, theta, n_grids=8, size=64, steps=256, times=(8, 16, 32, 64, 128, 256),
                    n_samples=40000, seed=0):
    """Run the rule from noise and sample (state, perception features, deterministic update)
    at several times (transient + formed pattern). Returns numpy arrays."""
    g = torch.Generator(device=nca.device).manual_seed(seed)
    s0 = nca.init_state(1, n_grids, size, size, generator=g)
    _, rec = nca.rollout(torch.as_tensor(theta)[None], s0, steps, record=list(times), generator=g)
    rng = np.random.default_rng(seed)
    per_t = n_samples // len(times)
    P_list, F_list = [], []
    th = torch.as_tensor(theta, dtype=torch.float32)[None]
    for t in times:
        s = rec[t][0]  # (B, C, H, W)
        p = nca.perceive(s)  # (B, F, H, W)
        f = nca.mlp(p.permute(0, 2, 3, 1), th)  # (B, H, W, C)
        p = p.permute(0, 2, 3, 1).reshape(-1, p.shape[1]).cpu().numpy()
        f = f.reshape(-1, f.shape[-1]).cpu().numpy()
        idx = rng.choice(len(p), per_t, replace=False)
        P_list.append(p[idx])
        F_list.append(f[idx])
    return np.concatenate(P_list), np.concatenate(F_list)


def split_features(P: np.ndarray, C: int, nf: int = 4):
    """Perception (N, C*nf) -> dict filter_name -> (N, C)."""
    P = P.reshape(len(P), C, nf)
    return {name: P[:, :, i] for i, name in enumerate(FILTER_NAMES[:nf])}


# ======================================================================== library
def build_library(feats: dict, kind: str, degree: int = 3, channels=None):
    """Return (Theta (N, M), names). `feats` from split_features (keys id, dx, dy, lap)."""
    s = feats["id"]
    N, C = s.shape
    ch = list(range(C)) if channels is None else list(channels)
    cols, names = [np.ones(N)], ["1"]
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(ch, d):
            cols.append(np.prod(s[:, combo], axis=1))
            names.append("*".join(f"s{c}" for c in combo))
    if kind in ("RD", "RDG", "FULL"):
        for j in ch:
            cols.append(feats["lap"][:, j])
            names.append(f"lap(s{j})")
    if kind in ("RDG", "FULL"):
        for j in ch:
            cols.append(feats["dx"][:, j])
            names.append(f"dx(s{j})")
            cols.append(feats["dy"][:, j])
            names.append(f"dy(s{j})")
    if kind == "FULL":
        for i in ch:
            for j in ch:
                cols.append(s[:, i] * feats["lap"][:, j])
                names.append(f"s{i}*lap(s{j})")
        for i, j in itertools.combinations_with_replacement(ch, 2):
            cols.append(feats["dx"][:, i] * feats["dx"][:, j] + feats["dy"][:, i] * feats["dy"][:, j])
            names.append(f"grad(s{i}).grad(s{j})")
    return np.stack(cols, 1), names


# ======================================================================== regression
def _ridge(A, y, alpha):
    M = A.shape[1]
    return np.linalg.solve(A.T @ A + alpha * np.eye(M), A.T @ y)


def stlsq(Theta, y, threshold=0.02, alpha=1e-6, max_iter=20):
    """Sequentially thresholded least squares (Brunton et al. 2016). Columns are
    standardised, so `threshold` is an effect size (std(y) per std(term)). A constant column
    (all ones) is treated as the intercept. Returns coefficients in original units."""
    const = Theta.std(0) < 1e-12
    X = Theta[:, ~const]
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    ys = y.std() + 1e-12
    yz = (y - y.mean()) / ys
    xi = _ridge(Z, yz, alpha)
    for _ in range(max_iter):
        big = np.abs(xi) >= threshold
        xi_new = np.zeros_like(xi)
        if big.any():
            xi_new[big] = _ridge(Z[:, big], yz, alpha)
        done = np.array_equal(xi_new != 0, xi != 0)
        xi = xi_new
        if done:
            break
    c = xi * ys / sd
    coef = np.zeros(Theta.shape[1])
    coef[~const] = c
    if const.any():
        coef[np.argmax(const)] = y.mean() - (c * mu).sum()
    return coef


def stepwise(Theta, y, tol=1e-3, min_terms=1):
    """Backward stepwise elimination from the full library: repeatedly drop the term whose
    removal costs least R^2 (closed form: dRSS_j = x_j^2 / (G^-1)_jj), stop before the
    cumulative loss exceeds `tol`. Unlike STLSQ (which keeps large mutually cancelling terms
    on collinear polynomial libraries) or forward selection (which fails when terms only
    matter in combination, e.g. reaction balancing diffusion near steady state), this
    recovers the exact Gray-Scott equations (tests/test_interpret.py).
    Returns (coef, r2_path, kept): r2_path[m] = R^2 of the best model with m+1 terms found."""
    const = Theta.std(0) < 1e-12
    X = Theta[:, ~const]
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    yc = y - y.mean()
    G = Z.T @ Z + 1e-9 * len(Z) * np.eye(Z.shape[1])
    bvec = Z.T @ yc
    yy = yc @ yc
    S = list(range(Z.shape[1]))

    def fit(S):
        Gi = np.linalg.inv(G[np.ix_(S, S)])
        x = Gi @ bvec[S]
        return x, Gi, (bvec[S] @ x) / yy

    x, Gi, r_full = fit(S)
    path = {len(S): r_full}
    best_S = list(S)
    while len(S) > min_terms:
        cost = x ** 2 / np.diag(Gi)
        j = int(np.argmin(cost))
        S_new = S[:j] + S[j + 1:]
        x_new, Gi_new, r_new = fit(S_new)
        path[len(S_new)] = r_new
        S, x, Gi = S_new, x_new, Gi_new
        if r_full - r_new <= tol:
            best_S = list(S)
    xb, _, _ = fit(best_S)
    coef = np.zeros(Theta.shape[1])
    nc_idx = np.flatnonzero(~const)
    c = xb / sd[best_S]
    coef[nc_idx[best_S]] = c
    if const.any():
        coef[np.argmax(const)] = y.mean() - (c * mu[best_S]).sum()
    r2_path = [float(path[m]) for m in sorted(path)]
    return coef, r2_path, [int(nc_idx[j]) for j in best_S]


def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def fit_family(P, F, C, nf=4, degree=3, threshold=1e-3, channels=None, train_frac=0.7, seed=0):
    """R^2 (held-out) of dense least squares and of the sparse stepwise fit (stop when a new
    term adds < `threshold` R^2) for each library kind, per output channel. Returns dict kind -> {'r2_dense': [C], 'r2_sparse': [C], 'n_terms': [C]} and the
    sparse RD equations."""
    feats = split_features(P, C, nf)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(P))
    ntr = int(train_frac * len(P))
    tr, te = idx[:ntr], idx[ntr:]
    out, eqs = {}, {}
    for kind in ("R", "RD", "RDG", "FULL"):
        Th, names = build_library(feats, kind, degree, channels)
        res = {"r2_dense": [], "r2_sparse": [], "n_terms": [], "n_library": len(names)}
        for i in range(F.shape[1]):
            y = F[:, i]
            w = np.linalg.lstsq(Th[tr], y[tr], rcond=None)[0]
            res["r2_dense"].append(float(r2(y[te], Th[te] @ w)))
            ws, _, _ = stepwise(Th[tr], y[tr], tol=threshold)
            res["r2_sparse"].append(float(r2(y[te], Th[te] @ ws)))
            res["n_terms"].append(int((np.abs(ws) > 0).sum()))
            if kind == "RD":
                eqs[i] = format_equation(ws, names, f"ds{i}")
        out[kind] = res
    return out, eqs


def format_equation(coef, names, lhs, max_terms=12):
    nz = [(c, n) for c, n in zip(coef, names) if abs(c) > 0]
    nz.sort(key=lambda t: -abs(t[0]))
    terms = [f"{c:+.3g}{'' if n == '1' else ' ' + n}" for c, n in nz[:max_terms]]
    more = f" (+{len(nz) - max_terms} more)" if len(nz) > max_terms else ""
    return f"{lhs} = " + " ".join(terms) + more


# ======================================================================== importance
def filter_importance(nca: NCA, theta, P: np.ndarray):
    """Share of the update attributable to each filter type, via the mean absolute
    first-order contribution |J_f(p) * (p_f - mean p_f)| summed over channels."""
    th = torch.as_tensor(theta, dtype=torch.float32)[None]
    p = torch.as_tensor(P[:5000], dtype=torch.float32, device=nca.device).requires_grad_(True)
    f = nca.mlp(p, th)
    C, nf = nca.cfg.channels, nca.n_filters
    contrib = torch.zeros(nf, device=nca.device)
    pc = (p - p.mean(0)).detach()
    for i in range(f.shape[1]):
        gr, = torch.autograd.grad(f[:, i].sum(), p, retain_graph=True)
        c = (gr * pc).abs().reshape(-1, C, nf).sum(1).mean(0)
        contrib += c.detach()
    share = (contrib / contrib.sum()).cpu().numpy()
    return {name: float(v) for name, v in zip(FILTER_NAMES[:nf], share)}


def ablate_filters(nca: NCA, theta, filters: tuple[str, ...]):
    """Copy of theta with all W1 rows reading the given filter types set to zero."""
    w = nca.unpack(theta)
    W1 = w["W1"][0].clone()  # (F, Hd)
    C, nf = nca.cfg.channels, nca.n_filters
    for f in filters:
        j = FILTER_NAMES.index(f)
        W1[torch.arange(C) * nf + j] = 0.0
    return torch.cat([W1.flatten(), w["b1"][0].flatten(), w["W2"][0].flatten()]).cpu().numpy()


# ======================================================================== stability
def filter_symbols(nca: NCA, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Fourier symbol of each perception filter: (nf, *k.shape) complex.
    Cross-correlation: out(x) = sum_o K[o] in(x + o)  =>  sigma(k) = sum_o K[o] e^{i k.o}."""
    K = nca.filters.cpu().numpy()
    nf, kh, kw = K.shape
    r = kh // 2
    sig = np.zeros((nf,) + kx.shape, complex)
    for a in range(kh):
        for b in range(kw):
            ph = np.exp(1j * (kx * (b - r) + ky * (a - r)))
            sig += K[:, a, b].reshape(nf, *([1] * kx.ndim)) * ph
    return sig


def homogeneous_f(nca: NCA, theta, s: torch.Tensor) -> torch.Tensor:
    """Update of a spatially uniform state s (..., C): perception = [s, 0, 0, 0]."""
    C, nf = nca.cfg.channels, nca.n_filters
    p = torch.zeros(*s.shape[:-1], C, nf, device=s.device, dtype=s.dtype)
    p[..., 0] = s
    return nca.mlp(p.reshape(*s.shape[:-1], C * nf), torch.as_tensor(theta, dtype=torch.float32)[None])


def find_fixed_points(nca: NCA, theta, n_starts=64, seed=0, tol=1e-6):
    """Roots of the homogeneous update f(s) = 0 inside the clamp box, found by damped
    Newton from random starts (and from s = 0). Duplicates merged."""
    C = nca.cfg.channels
    B = nca.cfg.bound
    gen = torch.Generator().manual_seed(seed)
    starts = torch.cat([torch.zeros(1, C), 2.0 * torch.randn(n_starts - 1, C, generator=gen)])
    starts = starts.to(nca.device)
    roots = []
    for x in starts:
        x = x.clone()
        for _ in range(100):
            J = torch.autograd.functional.jacobian(lambda z: homogeneous_f(nca, theta, z), x)
            fx = homogeneous_f(nca, theta, x)
            try:
                dx = torch.linalg.solve(J, -fx)
            except RuntimeError:
                break
            step = 1.0
            while step > 1e-3:
                xn = x + step * dx
                if homogeneous_f(nca, theta, xn).norm() < fx.norm():
                    break
                step /= 2
            x = xn
            if fx.norm() < tol:
                break
        if homogeneous_f(nca, theta, x).norm() < 1e-4 and x.abs().max() <= B:
            if not any((x - r).norm() < 1e-3 for r in roots):
                roots.append(x.detach())
    return [r.cpu().numpy() for r in roots]


def homogeneous_attractor(nca: NCA, theta, steps=2000):
    """Where does a uniform state starting at 0 go under the mean-field homogeneous
    dynamics s <- clamp(s + r * dt * f(s))?  (spatial noise switched off)"""
    C = nca.cfg.channels
    s = torch.zeros(C, device=nca.device)
    traj = []
    r = nca.cfg.fire_rate * nca.cfg.dt
    for t in range(steps):
        s = (s + r * homogeneous_f(nca, theta, s)).clamp(-nca.cfg.bound, nca.cfg.bound)
        if t >= steps - 200:
            traj.append(s.detach().cpu().numpy())
    traj = np.array(traj)
    return {"final": traj[-1], "osc_amplitude": float(traj.std(0).max()),
            "speed": float(np.linalg.norm(homogeneous_f(nca, theta, s).detach().cpu().numpy()))}


def jacobians(nca: NCA, theta, s_star: np.ndarray) -> np.ndarray:
    """J[f] = d f / d (filter-f perception of all channels) at the homogeneous state s*:
    shape (nf, C, C) with J[f][i, j] = d f_i / d p_{j, f}."""
    C, nf = nca.cfg.channels, nca.n_filters
    p0 = torch.zeros(C, nf, device=nca.device)
    p0[:, 0] = torch.as_tensor(s_star, dtype=torch.float32, device=nca.device)
    th = torch.as_tensor(theta, dtype=torch.float32)[None]
    J = torch.autograd.functional.jacobian(lambda p: nca.mlp(p.reshape(C * nf), th), p0)  # (C, C, nf)
    return J.permute(2, 0, 1).cpu().numpy()


def dispersion(nca: NCA, theta, s_star, L=64, drop: tuple[str, ...] = ()):
    """Growth factor per step of every lattice Fourier mode around s* (mean-field of the
    stochastic update). Returns dict with the (L, L) growth map and summary numbers."""
    J = jacobians(nca, theta, s_star)
    for f in drop:
        J[FILTER_NAMES.index(f)] = 0.0
    k = 2 * np.pi * np.fft.fftfreq(L)
    KX, KY = np.meshgrid(k, k)
    sig = filter_symbols(nca, KX, KY)  # (nf, L, L)
    M = np.einsum("fij,fxy->xyij", J, sig)  # (L, L, C, C)
    r = nca.cfg.fire_rate * nca.cfg.dt
    A = np.eye(J.shape[1])[None, None] + r * M
    ev = np.linalg.eigvals(A)
    growth = np.abs(ev).max(-1)  # (L, L)
    kmag = np.sqrt(KX ** 2 + KY ** 2)
    g0 = growth[0, 0]
    gmask = growth.copy()
    gmask[0, 0] = -np.inf
    iy, ix = np.unravel_index(np.argmax(gmask), gmask.shape)
    kstar = kmag[iy, ix]
    # radial profile of growth (max over each ring of integer |k| index)
    kidx = np.round(kmag / (2 * np.pi / L)).astype(int)
    radial = np.array([growth[kidx == i].max() if (kidx == i).any() else np.nan
                       for i in range(L // 2 + 1)])
    unstable = growth > 1 + 1e-6
    if g0 > 1 + 1e-6:
        kind = "homogeneous-unstable"
    elif unstable.any():
        kind = "Turing (diffusion-driven)"
    else:
        kind = "linearly stable"
    return {
        "growth": growth, "radial": radial, "growth_k0": float(g0),
        "growth_max": float(gmask[iy, ix]), "k_star": float(kstar),
        "wavelength_pred": float(2 * np.pi / kstar) if kstar > 0 else float("inf"),
        "angle_star": float(np.arctan2(KY[iy, ix], KX[iy, ix])),
        "kind": kind, "frac_unstable_modes": float(unstable.mean()),
    }


def participation_ratio(states: np.ndarray) -> float:
    """Effective number of channels used by the formed pattern: (sum lambda)^2 / sum lambda^2
    of the channel covariance."""
    X = states.reshape(-1, states.shape[-1])
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


# ======================================================================== Gray-Scott reference
def gs_fixed_points(F: float, k: float):
    """Homogeneous steady states of Gray-Scott: (1, 0) and, if F >= 4 (F + k)^2, two more."""
    pts = [(1.0, 0.0)]
    disc = 1 - 4 * (F + k) ** 2 / F
    if disc >= 0:
        for sgn in (+1, -1):
            v = F * (1 + sgn * np.sqrt(disc)) / (2 * (F + k))
            u = 1 - (F + k) * v / F
            pts.append((float(u), float(v)))
    return pts


def gs_dispersion(p, u, v, L=64):
    """Growth factor per Euler step of lattice modes around a homogeneous GS state
    (5-point Laplacian, anisotropy factors included)."""
    J = np.array([[-v * v - p.F, -2 * u * v], [v * v, 2 * u * v - (p.F + p.k)]])
    k = 2 * np.pi * np.fft.fftfreq(L)
    KX, KY = np.meshgrid(k, k)
    lx, ly = 2 * np.cos(KX) - 2, 2 * np.cos(KY) - 2
    growth = np.zeros((L, L))
    for iy in range(L):
        for ix in range(L):
            D = np.diag([p.Du * (p.ax_u * lx[iy, ix] + ly[iy, ix]),
                         p.Dv * (p.ax_v * lx[iy, ix] + ly[iy, ix])])
            growth[iy, ix] = np.abs(np.linalg.eigvals(np.eye(2) + p.dt * (J + D))).max()
    g0 = growth[0, 0]
    gm = growth.copy()
    gm[0, 0] = -np.inf
    kind = ("homogeneous-unstable" if g0 > 1 + 1e-9 else
            "Turing (diffusion-driven)" if (growth > 1 + 1e-9).any() else "linearly stable")
    iy, ix = np.unravel_index(np.argmax(gm), gm.shape)
    kmag = np.sqrt(KX ** 2 + KY ** 2)
    return {"growth_k0": float(g0), "growth_max": float(gm[iy, ix]), "kind": kind,
            "wavelength_pred": float(2 * np.pi / kmag[iy, ix])}


# ======================================================================== function-class test
def _invariants(feats: dict) -> np.ndarray:
    """Rotation-invariant gradient features: grad(s_i) . grad(s_j), i <= j."""
    dx, dy = feats["dx"], feats["dy"]
    C = dx.shape[1]
    cols = [dx[:, i] * dx[:, j] + dy[:, i] * dy[:, j] for i in range(C) for j in range(i, C)]
    return np.stack(cols, 1)


FUNCTION_CLASSES = {
    "R": "g(s)  (reaction only)",
    "RD": "g(s) + D lap(s)  (reaction + linear cross-diffusion)",
    "RDnl": "g(s, lap s)  (nonlinear, Laplacian only)",
    "ISO": "g(s, lap s, grad s_i . grad s_j)  (any rotation-invariant rule)",
    "FULL": "g(s, lap s, grad s)  (true class of the NCA)",
}


def function_class_r2(P: np.ndarray, F: np.ndarray, C: int, nf: int = 4, hidden: int = 64,
                      steps: int = 2000, lr: float = 3e-3, seed: int = 0, device="cpu") -> dict:
    """Held-out R^2 of capacity-matched MLP fits restricted to the function classes above.
    The difference between classes says which structure the evolved update has, independent
    of a polynomial basis. Returns {class: {'r2': [per channel], 'r2_mean': float}}."""
    torch.manual_seed(seed)
    feats = split_features(P, C, nf)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(P))
    ntr = int(0.7 * len(P))
    tr, te = idx[:ntr], idx[ntr:]
    inputs = {
        "R": feats["id"],
        "RD": feats["id"],
        "RDnl": np.concatenate([feats["id"], feats["lap"]], 1),
        "ISO": np.concatenate([feats["id"], feats["lap"], _invariants(feats)], 1),
        "FULL": np.concatenate([feats["id"], feats["lap"], feats["dx"], feats["dy"]], 1),
    }
    Y = torch.as_tensor(F, dtype=torch.float32, device=device)
    ymu, ysd = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    Yz = (Y - ymu) / ysd
    lap = torch.as_tensor(feats["lap"], dtype=torch.float32, device=device)
    out = {}
    for name, X in inputs.items():
        X = torch.as_tensor(X, dtype=torch.float32, device=device)
        xmu, xsd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xz = (X - xmu) / xsd
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.Tanh(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                                  torch.nn.Linear(hidden, F.shape[1])).to(device)
        params = list(net.parameters())
        D = None
        if name == "RD":
            # warm start: least squares of y on [1, s, s^2 (diag), lap s]
            s_tr = feats["id"][tr]
            A = np.concatenate([np.ones((len(tr), 1)), s_tr, s_tr ** 2, feats["lap"][tr]], 1)
            w0 = np.linalg.lstsq(A, F[tr], rcond=None)[0][-C:]
            D = torch.tensor(w0, dtype=torch.float32, device=device, requires_grad=True)
            params.append(D)
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        trt = torch.as_tensor(tr, device=device)
        for _ in range(steps):
            pred = net(Xz[trt])
            if D is not None:
                pred = pred + (lap[trt] @ D) / ysd
            loss = ((pred - Yz[trt]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            tet = torch.as_tensor(te, device=device)
            pred = net(Xz[tet])
            if D is not None:
                pred = pred + (lap[tet] @ D) / ysd
            res = ((pred - Yz[tet]) ** 2).sum(0)
            tot = ((Yz[tet] - Yz[tet].mean(0)) ** 2).sum(0)
            r2v = (1 - res / tot).cpu().numpy()
        out[name] = {"r2": r2v.tolist(), "r2_mean": float(r2v.mean())}
        if D is not None:
            out[name]["D"] = D.detach().cpu().numpy().tolist()
    return out
