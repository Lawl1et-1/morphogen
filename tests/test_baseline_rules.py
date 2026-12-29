"""Rules and models of the fair baselines (M14)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from m14_baselines import gs_params, swift_hohenberg  # noqa: E402

from morphogen.fitness import dominant_wavelength  # noqa: E402
from morphogen.nca import NCA, RDNCA, NCAConfig  # noqa: E402


def test_parameter_counts():
    assert RDNCA(NCAConfig(hidden=38, kind="rd")).n_params == 654
    assert NCA(NCAConfig(hidden=26, kind="nosobel")).n_params == 650
    assert NCA(NCAConfig()).n_params == 656


def test_rd_rule_is_reaction_plus_diffusion_and_isotropic():
    nca = RDNCA(NCAConfig(hidden=38, kind="rd"))
    th = nca.init_params(1, torch.Generator().manual_seed(0))
    s = torch.randn(1, 2, 8, 12, 12, generator=torch.Generator().manual_seed(1))
    w = nca.unpack(th)
    x = s[0].permute(0, 2, 3, 1)
    react = torch.tanh(x @ w["W1"][0] + w["b1"][0]) @ w["W2"][0]
    lap = 0.5 * (x.roll(1, 1) + x.roll(-1, 1) + x.roll(1, 2) + x.roll(-1, 2)) - 3 * x
    for a in (1, -1):
        for b in (1, -1):
            lap = lap + 0.25 * x.roll((a, b), (1, 2))
    want = (react + 0.5 * torch.sigmoid(5 * w["D"][0]) * lap).permute(0, 3, 1, 2)
    assert torch.allclose(nca.update(s, th)[0], want, atol=1e-5)
    assert torch.allclose(nca.update(s.transpose(-1, -2), th), nca.update(s, th).transpose(-1, -2), atol=1e-5)


def test_rule_without_sobel_inputs_is_isotropic_but_the_full_rule_is_not():
    s = torch.randn(1, 1, 8, 12, 12, generator=torch.Generator().manual_seed(1))
    gap = {}
    for kind, h in (("nosobel", 26), ("full", 16)):
        nca = NCA(NCAConfig(hidden=h, kind=kind))
        th = nca.init_params(1, torch.Generator().manual_seed(0))
        gap[kind] = float((nca.update(s.flip(-1), th) - nca.update(s, th).flip(-1)).abs().max())
    assert gap["nosobel"] < 1e-5 < 1e-2 < gap["full"]


def test_swift_hohenberg_has_the_target_wavelength():
    x = swift_hohenberg(0.2, 0.0, 2, 64, seed=0)
    assert ((dominant_wavelength(x) - 11.5).abs() < 1.5).all() and x.min() >= 0 and x.max() <= 1


def test_gray_scott_parameters_stay_in_the_stable_box():
    p = gs_params(torch.tensor([[-9.0] * 4, [9.0] * 4]), 1)
    assert p.Du.max() <= 0.2 and p.Du.min() >= 0.1 and p.F.min() >= 0.01 and p.k.max() <= 0.07
