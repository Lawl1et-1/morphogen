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


class _Sphere:
    """Cheap stand-in for a Task; stops the run at a given evaluation, like a power cut."""

    def __init__(self, stop_at=None):
        self.nca = type("N", (), {"n_params": 12})()
        self.calls, self.stop_at = 0, stop_at

    def set_progress(self, p):
        self.p = p

    def evaluate(self, X, seed, n_init=None):
        self.calls += 1
        if self.stop_at and self.calls > self.stop_at:
            raise KeyboardInterrupt
        noise = np.random.default_rng(seed).normal(size=len(X)) * 0.01
        f = -((np.asarray(X) - 0.3) ** 2).sum(1) + noise + 0.1 * self.p
        return {"fitness": f, "terms": {"t": f}}


@pytest.mark.parametrize("algo", ["cmaes", "openai_es", "ga"])
def test_resumed_run_equals_uninterrupted_run(algo, tmp_path):
    from morphogen.evolution import EvoConfig, evolve
    cfg = EvoConfig(algo=algo, generations=40, popsize=8, sigma=0.2, seed=3)
    quiet = lambda *_: None  # noqa: E731
    best, hist = evolve(_Sphere(), cfg, log=quiet)
    ck = tmp_path / "c.pkl"
    np.random.seed(99)  # the state of the global generator before a restart must not matter
    for stop in (17, 25, None):  # interrupted twice, each time a few generations after a checkpoint
        try:
            best2, hist2 = evolve(_Sphere(stop), cfg, log=quiet, checkpoint=ck, checkpoint_every=6)
        except KeyboardInterrupt:
            np.random.rand(5)
    for k in ("gen", "best", "mean", "median", "sigma", "select_gen", "select_fit"):
        assert hist[k] == hist2[k], k
    assert np.array_equal(best["theta"], best2["theta"]) and best["gen"] == best2["gen"]


def test_checkpoint_of_another_configuration_is_refused(tmp_path):
    from morphogen.evolution import EvoConfig, evolve
    ck, quiet = tmp_path / "c.pkl", (lambda *_: None)
    evolve(_Sphere(), EvoConfig(generations=6, popsize=8), log=quiet, checkpoint=ck, checkpoint_every=3)
    with pytest.raises(ValueError):
        evolve(_Sphere(), EvoConfig(generations=6, popsize=10), log=quiet, checkpoint=ck)
