"""State pool and weight noise of the backprop variants (M13)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from m10_backprop import StatePool, main, perturb_weights, soft_fitness  # noqa: E402

from morphogen import utils  # noqa: E402
from morphogen.nca import NCA, NCAConfig  # noqa: E402
from morphogen.tasks import TaskConfig  # noqa: E402

TC = TaskConfig(height=16, width=16, steps=4, extra_steps=4, fitness_version=3)


def gen(s=0):
    return torch.Generator().manual_seed(s)


def test_weight_noise_has_the_requested_relative_size_and_passes_the_gradient():
    th = (torch.randn(2, 656, generator=gen()) * torch.tensor([[0.1], [1.0]])).requires_grad_()
    n = perturb_weights(th, 0.08, gen(1))
    rel = (n - th).pow(2).mean(1).sqrt() / th.pow(2).mean(1).sqrt()
    assert torch.allclose(rel, torch.tensor([0.08, 0.08]), atol=0.01)
    assert torch.allclose(torch.autograd.grad(n.sum(), th)[0], torch.ones_like(th))


def test_a_given_start_state_reproduces_the_fixed_horizon():
    nca = NCA(NCAConfig())
    th = nca.init_params(2, gen())
    a = soft_fitness(nca, TC, th, 3, gen(5))
    g = gen(5)
    s0 = nca.init_state(2, 3, 16, 16, generator=g, shared=False)
    b, s = soft_fitness(nca, TC, th, 3, g, s0, TC.steps)
    assert torch.equal(a, b) and s.shape == s0.shape


def test_pool_restarts_one_sample_and_stores_the_rest():
    nca = NCA(NCAConfig())
    pool = StatePool(nca, TC, 2, 6, gen())
    pool.s += 10  # marks old states
    idx, s = pool.sample(4)
    assert ((s.mean((2, 3, 4)) < 5).sum(1) == 1).all()
    s[0, 0] = float("nan")
    pool.store(idx, torch.where(torch.isnan(s), s, torch.full_like(s, 3.0)))
    assert torch.isfinite(pool.s).all()
    assert ((pool.s.mean((2, 3, 4)) - 3).abs() < 1e-6).sum() == 7


def test_interrupted_pool_and_noise_run_gives_the_same_rule(tmp_path, monkeypatch):
    import m10_backprop
    monkeypatch.setenv("MORPHOGEN_DEVICE", "cpu")
    monkeypatch.setattr(m10_backprop, "RESULTS", tmp_path)
    seen = []
    monkeypatch.setattr(m10_backprop, "save_result", lambda cfg, s, out, nca, task, best, *a: seen.append(best["theta"]))
    real = m10_backprop.load_config

    def small(p):
        c = real(p)
        c["task"].update(height=16, width=16, steps=4, extra_steps=4)
        return c
    monkeypatch.setattr(m10_backprop, "load_config", small)
    monkeypatch.setattr(torch, "randint", lambda lo, hi, size, **k: torch.tensor([4]))
    arg = ["--seeds", "0", "1", "--iters", "4", "--select-every", "2", "--n-init", "2", "--pool", "4", "--weight-noise", "0.08"]
    main(arg + ["--name", "whole"])
    main(arg + ["--name", "cut", "--stop-after", "2"])
    main(arg + ["--name", "cut"])
    assert all((seen[i] == seen[i + 2]).all() for i in range(2))
