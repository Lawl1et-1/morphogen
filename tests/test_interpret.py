import numpy as np
import torch

from morphogen.baselines import GS_PRESETS, laplacian5, run_gray_scott
from morphogen.interpret import (build_library, dispersion, filter_symbols, fit_family,
                                 stepwise,
                                 find_fixed_points, split_features, stlsq)
from morphogen.nca import NCA, NCAConfig


def _gs_samples(n=6000):
    p = GS_PRESETS["spots"]
    s, _ = run_gray_scott("spots", 2, 64, 3000, seed=0)
    u, v = s[:, 0], s[:, 1]
    dxk = lambda z: (torch.roll(z, -1, -1) - torch.roll(z, 1, -1)) / 2  # noqa: E731
    dyk = lambda z: (torch.roll(z, -1, -2) - torch.roll(z, 1, -2)) / 2  # noqa: E731
    du = p.Du * laplacian5(u) - u * v * v + p.F * (1 - u)
    dv = p.Dv * laplacian5(v) + u * v * v - (p.F + p.k) * v
    feats = [u, dxk(u), dyk(u), laplacian5(u), v, dxk(v), dyk(v), laplacian5(v)]
    P = torch.stack(feats, -1).reshape(-1, 8).numpy()  # channel-major: c*4+f
    F = torch.stack([du, dv], -1).reshape(-1, 2).numpy()
    idx = np.random.default_rng(0).choice(len(P), n, replace=False)
    return P[idx], F[idx], p


def test_stlsq_recovers_sparse_linear_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 10))
    Th = np.concatenate([np.ones((2000, 1)), X], 1)
    y = 0.5 + 2.0 * X[:, 3] - 1.0 * X[:, 7]
    c = stlsq(Th, y, threshold=0.05)
    assert np.allclose(c[[0, 4, 8]], [0.5, 2.0, -1.0], atol=1e-6)
    assert (np.abs(c) > 0).sum() == 3


def test_sparse_regression_recovers_gray_scott():
    P, F, p = _gs_samples()
    res, eqs = fit_family(P, F, C=2, degree=3, threshold=1e-4)
    assert min(res["RD"]["r2_sparse"]) > 0.9999
    assert max(res["R"]["r2_dense"]) < 0.99  # reaction alone is not enough
    feats = split_features(P, 2)
    Th, names = build_library(feats, "RD", 3)
    cu = dict(zip(names, stepwise(Th, F[:, 0], 1e-4)[0]))
    assert abs(cu["lap(s0)"] - p.Du) < 1e-3 and abs(cu["s0*s1*s1"] + 1) < 1e-3
    assert abs(cu["1"] - p.F) < 1e-3 and abs(cu["s0"] + p.F) < 1e-3
    assert sum(abs(v) > 1e-6 for v in cu.values()) == 4
    cv = dict(zip(names, stepwise(Th, F[:, 1], 1e-4)[0]))
    assert abs(cv["s1"] + p.F + p.k) < 1e-3 and abs(cv["lap(s1)"] - p.Dv) < 1e-3
    assert sum(abs(v) > 1e-6 for v in cv.values()) == 3


def test_filter_symbols_and_dispersion_of_pure_diffusion():
    nca = NCA(NCAConfig(channels=1, hidden=1, fire_rate=1.0))
    k = np.array([0.0, np.pi / 2, np.pi])
    sig = filter_symbols(nca, k, np.zeros(3))
    assert np.allclose(sig[0], 1)  # identity
    assert np.allclose(sig[3].imag, 0) and sig[3][0] == 0 and (sig[3].real[1:] < 0).all()
    assert np.allclose(sig[1].real, 0)  # derivative symbol is imaginary


def test_fixed_point_search_finds_root():
    nca = NCA(NCAConfig(channels=2, hidden=4))
    th = 0.5 * torch.randn(1, nca.n_params, generator=torch.Generator().manual_seed(1))
    roots = find_fixed_points(nca, th[0].numpy(), n_starts=8)
    from morphogen.interpret import homogeneous_f
    for r in roots:
        assert homogeneous_f(nca, th[0].numpy(), torch.as_tensor(r)).norm() < 1e-4
    if roots:
        d = dispersion(nca, th[0].numpy(), roots[0], L=16)
        assert d["growth"].shape == (16, 16)
