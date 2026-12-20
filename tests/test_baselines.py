"""Gray-Scott sanity checks: known parameters must give the known pattern type,
as judged by our pattern statistics (not by eye)."""
import pytest
import torch

from morphogen.baselines import (GS_PRESETS, GrayScottParams, WolpertParams, gray_scott_step,
                                 gray_scott_visible, laplacian5, run_gray_scott,
                                 wolpert_labels, wolpert_steady_profile, wolpert_thresholds,
                                 _wolpert_relax)
from morphogen.fitness import flag_score, pattern_score, pattern_stats

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_laplacian_of_constant_is_zero_and_symmetric():
    x = torch.rand(2, 8, 8)
    assert torch.allclose(laplacian5(torch.ones(1, 8, 8)), torch.zeros(1, 8, 8))
    assert abs(laplacian5(x).sum().item()) < 1e-4  # conservative on a torus


def test_homogeneous_steady_state_is_fixed():
    s = torch.zeros(1, 2, 16, 16)
    s[:, 0] = 1.0  # trivial state u=1, v=0
    out = gray_scott_step(s, GS_PRESETS["spots"], 50)
    assert torch.allclose(out, s)


@pytest.fixture(scope="module")
def gs_patterns():
    # CPU on purpose: CUDA and CPU random streams differ, so a GPU run checks different
    # samples. 8 samples, not 3: on a 64 px torus a Gray-Scott labyrinth sometimes aligns into
    # a stripe-like domain (CPU seed 0, 3rd sample: anisotropy 0.64), which flipped the
    # 3-sample mean on CPU-only machines (see DECISIONS.md).
    out = {}
    for name in GS_PRESETS:
        s, _ = run_gray_scott(name, 8, 64, 6000, seed=0, device="cpu")
        out[name] = gray_scott_visible(s)
    return out


@pytest.mark.parametrize("name", list(GS_PRESETS))
def test_gray_scott_presets_give_their_pattern(gs_patterns, name):
    x = gs_patterns[name]
    scores = {t: pattern_score(x, t, 11.5)[0].mean().item() for t in GS_PRESETS}
    assert max(scores, key=scores.get) == name, scores
    st = pattern_stats(x, 11.5)
    assert 9.0 < st["wavelength"].mean().item() < 14.0


def test_gray_scott_spots_are_isolated_and_stripes_are_oriented(gs_patterns):
    sp = pattern_stats(gs_patterns["spots"], 11.5)
    assert sp["euler_density"].mean() > 0.5 and sp["aniso"].mean() < 0.2
    st = pattern_stats(gs_patterns["stripes"], 11.5)
    assert st["aniso"].mean() > 0.8
    lab = pattern_stats(gs_patterns["labyrinth"], 11.5)
    assert lab["aniso"].mean() < 0.4 and abs(lab["euler_density"].mean()) < 0.3


def test_gray_scott_no_pattern_outside_turing_region():
    # F=0.09, k=0.059: the trivial state u=1, v=0 absorbs every seed -> uniform
    s, _ = run_gray_scott(GrayScottParams(F=0.09, k=0.059), 2, 48, 4000, seed=0, device=DEV)
    assert gray_scott_visible(s).std().item() < 0.01


def test_wolpert_french_flag():
    p = WolpertParams()
    W = 48
    hi, lo = wolpert_thresholds(W, p)
    prof = wolpert_steady_profile(W, p)
    assert (prof[1:] <= prof[:-1] + 1e-6).all()  # monotone gradient
    m = _wolpert_relax(torch.zeros(2, 16, W), p, 6000)
    sc, t = flag_score(wolpert_labels(m, hi, lo))
    assert (t["n_segments"] == 3).all() and sc.min() > 0.95
