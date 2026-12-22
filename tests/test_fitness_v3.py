"""Fitness v3, the flag class-fraction gate and the differentiable fitness."""
import pytest
import torch

from morphogen.fitness import (TARGET_WEIGHTS, TARGET_WEIGHTS_V3, euler_number, flag_score,
                               pattern_score)
from morphogen.nca import NCA, NCAConfig
from morphogen.softfit import soft_euler_number, soft_pattern_score
from morphogen.tasks import Task, TaskConfig


def _bands(*classes, H=32, W=60):
    idx = (torch.arange(W) * len(classes)) // W
    return torch.tensor(classes)[idx].expand(1, H, W)


def test_v3_weights_sum_to_one_and_drop_bimodality():
    for t, w in TARGET_WEIGHTS_V3.items():
        assert "bimodality" not in w and abs(sum(w.values()) - 1) < 1e-9
        assert w["topo"] / w["fill"] == pytest.approx(
            TARGET_WEIGHTS[t]["topo"] / TARGET_WEIGHTS[t]["fill"])


@pytest.mark.parametrize("target", ["spots", "stripes", "labyrinth"])
def test_v3_pixel_noise_scores_near_zero(target):
    g = torch.Generator().manual_seed(0)
    u = torch.rand(8, 64, 64, generator=g)
    for x in (u, (u > 0.5).float(), (u > 0.8).float()):
        assert pattern_score(x, target, 11.5, 3)[0].mean() < 0.1


def test_flag_v3_gate():
    g = torch.Generator().manual_seed(0)
    noise = torch.randint(0, 3, (1, 32, 60), generator=g)
    uniform, two, flag = _bands(1), _bands(0, 2), _bands(0, 1, 2)
    s = lambda x, **k: flag_score(x, 3, **k)[0].item()  # noqa: E731
    assert s(uniform) < 1e-3 and s(two) < 1e-3 and s(noise) < 0.2
    assert s(flag) == pytest.approx(1.0, abs=1e-3)
    assert s(noise) <= flag_score(noise, 2)[0].item() + 1e-6  # a gate can only lower a score
    # strength 0 is v2, and the gate fades in monotonically
    assert s(two, gate_strength=0.0) == pytest.approx(flag_score(two, 2)[0].item())
    assert s(two, gate_strength=0.0) > s(two, gate_strength=0.5) > s(two)


def test_flag_gate_schedule_ends_on_the_full_gate():
    nca = NCA(NCAConfig(padding="cylinder", source_channel=7, visible=[0, 1, 2]))
    task = Task(TaskConfig(target="flag", fitness_version=3, flag_gate_ramp=0.5), nca)
    assert task.gate_strength == 1.0
    task.set_progress(0.25)
    assert task.gate_strength == pytest.approx(0.5)
    task.set_progress(0.8)
    assert task.gate_strength == 1.0


def test_soft_euler_is_exact_on_binary_images():
    g = torch.Generator().manual_seed(1)
    b = (torch.rand(6, 32, 32, generator=g) > 0.6).float()
    assert torch.allclose(soft_euler_number(b), euler_number(b))


@pytest.mark.parametrize("target", ["spots", "stripes", "labyrinth"])
@pytest.mark.parametrize("version", [2, 3])
def test_soft_score_equals_hard_score_on_binary_images_and_has_gradients(target, version):
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    k = 2 * torch.pi * 5 / 64
    x = ((torch.cos(k * xx) + torch.cos(k * yy)) > 0.6).float()[None]
    hard = pattern_score(x, target, 11.5, version)[0]
    assert torch.allclose(soft_pattern_score(x, target, 11.5, version, tau=0.01), hard, atol=1e-3)
    y = (0.2 + 0.6 * x + 0.05 * torch.sin(3 * xx)).requires_grad_()
    soft_pattern_score(y, target, 11.5, version).sum().backward()
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum() > 0


def test_permutation_p_and_morphology_labels():
    from morphogen.analysis import classify_morphology, permutation_p
    assert permutation_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(2 / 252)
    assert permutation_p([1, 2, 3], [1, 2, 3]) == 1.0
    assert classify_morphology(0.9, 1.0) == "stripes"
    assert classify_morphology(0.1, 0.9) == "spots"
    assert classify_morphology(0.1, 0.0) == "labyrinth"


def test_has_three_bands():
    from morphogen.analysis import has_three_bands
    sliver = _bands(0, 1, 2).clone()
    sliver[:, :, :38], sliver[:, :, 38:40], sliver[:, :, 40:] = 0, 1, 2
    x = torch.cat([_bands(0, 1, 2), _bands(2, 0, 1), _bands(0, 1, 0), _bands(0, 1), sliver])
    assert has_three_bands(x).tolist() == [True, True, False, False, False]


def test_update_json_keeps_every_concurrent_entry(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from morphogen.utils import load_json, update_json
    f = tmp_path / "r.json"
    keys = [f"t{i}" for i in range(12)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda k: update_json(f, {k: {"v": k}}, order=keys), keys))
    d = load_json(f)
    assert list(d) == keys and all(d[k]["v"] == k for k in keys)
    assert not list(tmp_path.glob("*.lock"))


def _m10():
    import importlib.util

    from morphogen.utils import ROOT
    s = importlib.util.spec_from_file_location("m10", ROOT / "experiments" / "m10_backprop.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_backprop_step_is_the_nca_step():
    """Training changes the gradients only: the forward dynamics must be the evolved rules'."""
    from morphogen.nca import NCA, NCAConfig
    m10, nca = _m10(), NCA(NCAConfig(), "cpu")
    th = 0.6 * torch.randn(2, nca.n_params, generator=torch.Generator().manual_seed(0))
    prep = nca.prepare(th)
    z = z2 = nca.to_internal(nca.init_state(2, 3, 16, 16, generator=torch.Generator().manual_seed(1)))
    g, g2 = torch.Generator().manual_seed(2), torch.Generator().manual_seed(2)
    for _ in range(30):
        z = nca._step(z, prep, g)
        raw, z2 = m10.train_step(nca, z2, prep, g2)
    assert torch.equal(z, z2)
    assert z.abs().max() == nca.cfg.bound and raw.abs().max() > nca.cfg.bound  # the clamp was active


def test_soft_alive_matches_pinned_fraction_and_keeps_a_gradient():
    from morphogen.softfit import soft_alive
    raw = torch.zeros(1, 2, 4, 4)
    raw[0, 0] = 6.0
    raw.requires_grad_()
    a = soft_alive(raw, 5.0)
    assert float(a[0]) == pytest.approx(0.5)
    a.sum().backward()
    assert (raw.grad[0, 0] < 0).all() and (raw.grad[0, 1] == 0).all()


@pytest.mark.parametrize("target", ["spots", "stripes", "labyrinth"])
def test_one_uniform_sample_does_not_spoil_the_gradient_of_the_others(target):
    from morphogen.softfit import soft_pattern_score
    x = torch.rand(2, 64, 64, generator=torch.Generator().manual_seed(0))
    x[1] = 0.0  # a collapsed, perfectly uniform tissue
    x.requires_grad_(True)
    g, = torch.autograd.grad(soft_pattern_score(x, target, 11.5, 3).sum(), x)
    assert torch.isfinite(g).all() and g[0].abs().max() > 0
