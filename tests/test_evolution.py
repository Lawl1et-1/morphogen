import numpy as np
import pytest

from morphogen.evolution import GA, CMAES, OpenAIES, centered_ranks, make_optimizer


def _sphere(X):  # maximise -> peak at x = 1
    return -((X - 1.0) ** 2).sum(1)


@pytest.mark.parametrize("algo", ["cmaes", "openai_es", "ga"])
def test_optimizers_improve_on_sphere(algo):
    kw = {"lr": 0.1} if algo == "openai_es" else {}
    opt = make_optimizer(algo, np.zeros(10), 0.5, 16, seed=0, **kw)
    f0 = _sphere(opt.mean[None])[0]
    for _ in range(150):
        X = opt.ask()
        opt.tell(_sphere(X))
    f1 = _sphere(opt.mean[None])[0]
    assert f1 > f0 + 0.8 * abs(f0), (algo, f0, f1)


def test_centered_ranks():
    r = centered_ranks(np.array([3.0, -1.0, 10.0]))
    assert np.allclose(r, [0.0, -0.5, 0.5])


def test_seeded_optimizers_are_reproducible():
    for cls in (CMAES, OpenAIES, GA):
        a = cls(np.zeros(5), 0.3, 8, seed=3).ask()
        b = cls(np.zeros(5), 0.3, 8, seed=3).ask()
        assert np.allclose(a, b)
