import numpy as np
import torch

from morphogen.analysis import (EvalSpec, GSModel, NCAModel, WolpertModel, damage_test, formed,
                                spectrum_similarity)
from morphogen.nca import NCA, NCAConfig


def test_spectrum_similarity_bounds():
    a = np.array([0, 0.2, 0.5, 0.3])
    assert abs(spectrum_similarity(a, a) - 1) < 1e-9
    b = np.array([0, 0.0, 0.0, 1.0])
    c = np.array([0, 1.0, 0.0, 0.0])
    assert spectrum_similarity(b, c) < 1e-6


def test_wolpert_regrows_after_damage():
    m = WolpertModel("cpu")
    s = formed(m, EvalSpec(size=64, height=8, n=2))
    res, states = damage_test(m, s, mults=(1,))
    assert res["score_before"] > 0.95 and res["window_before"] == 1.0
    assert res["rest_window_damaged"] < 0.5
    assert res["rest_window_x1"] > 0.95 and res["rest_score_x1"] > 0.95


def test_model_wrappers_shapes():
    nca = NCA(NCAConfig())
    m = NCAModel(nca, np.zeros(nca.n_params), "spots", T_form=4)
    s = formed(m, EvalSpec(size=16, n=3))
    assert s.shape == (1, 3, 8, 16, 16) and m.image(s).shape == (3, 16, 16)
    g = GSModel("spots", "cpu", T_form=10)
    s = formed(g, EvalSpec(size=16, n=2))
    assert g.image(s).shape == (2, 16, 16)
    e = g.erase(s, 0, 8, 0, 8)
    assert torch.all(e[:, 0, :8, :8] == 1) and torch.all(e[:, 1, :8, :8] == 0)


def test_binarised_gray_scott_only_changes_the_image():
    a, b = GSModel("spots", "cpu", T_form=10), GSModel("spots", "cpu", T_form=10, binarised=True)
    s = a.init(1, 32, 32, 0)
    assert torch.equal(b.image(s), (a.image(s) > 0.5).float())
    assert torch.equal(a.run(a.init(1, 32, 32, 0), 10), b.run(b.init(1, 32, 32, 0), 10))
