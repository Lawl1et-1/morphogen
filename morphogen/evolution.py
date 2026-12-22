"""Gradient-free optimisers (all MAXIMISE fitness) and the generic evolution loop.

* CMA-ES      — `cma` package (Hansen), full covariance by default.
* OpenAI-ES   — Salimans et al. 2017: antithetic Gaussian perturbations, centred-rank
                fitness shaping, Adam on the estimated gradient, weight decay.
* GA          — truncation selection + Gaussian mutation + elitism (no crossover).

Common interface: `ask() -> (P, n) array`, `tell(fitness)`, `mean` (current centre / best
guess), `name`.
"""
from __future__ import annotations

import os
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


class CMAES:
    name = "cmaes"

    def __init__(self, x0: np.ndarray, sigma: float, popsize: int, seed: int,
                 diagonal: bool = False):
        import cma

        opts = {"popsize": popsize, "seed": seed + 1, "verbose": -9, "CMA_diagonal": diagonal,
                "tolx": 0, "tolfun": 0, "tolflatfitness": 1000, "tolfunhist": 0,
                "tolstagnation": 10 ** 9}
        self.es = cma.CMAEvolutionStrategy(np.asarray(x0, float), sigma, opts)
        self._X = None

    def ask(self) -> np.ndarray:
        self._X = np.array(self.es.ask())
        return self._X

    def tell(self, fitness: np.ndarray) -> None:
        self.es.tell(list(self._X), list(-np.asarray(fitness, float)))  # cma minimises

    # `cma` draws from numpy's global generator. Pickling would leave the restored optimiser
    # with a private copy of it, so save the global state and point `randn` back to it.
    def __getstate__(self):
        return {**self.__dict__, "_np_state": np.random.get_state()}

    def __setstate__(self, d):
        np.random.set_state(d.pop("_np_state"))
        self.__dict__.update(d)
        self.es.opts["randn"] = self.es.sm.randn = np.random.randn

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self.es.mean)

    @property
    def sigma(self) -> float:
        return float(self.es.sigma)


def centered_ranks(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


class OpenAIES:
    name = "openai_es"

    def __init__(self, x0, sigma: float, popsize: int, seed: int, lr: float = 0.03,
                 weight_decay: float = 0.005, beta1=0.9, beta2=0.999):
        assert popsize % 2 == 0, "antithetic sampling needs an even population"
        self.theta = np.asarray(x0, float).copy()
        self._sigma = sigma
        self.P = popsize
        self.rng = np.random.default_rng(seed)
        self.lr, self.wd, self.b1, self.b2 = lr, weight_decay, beta1, beta2
        self.m = np.zeros_like(self.theta)
        self.v = np.zeros_like(self.theta)
        self.t = 0
        self._eps = None

    def ask(self) -> np.ndarray:
        half = self.rng.standard_normal((self.P // 2, len(self.theta)))
        self._eps = np.concatenate([half, -half])
        return self.theta + self._sigma * self._eps

    def tell(self, fitness) -> None:
        w = centered_ranks(np.asarray(fitness, float))
        g = (w @ self._eps) / (self.P * self._sigma)  # ascent direction
        g = g - self.wd * self.theta
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        self.theta = self.theta + self.lr * mh / (np.sqrt(vh) + 1e-8)

    @property
    def mean(self):
        return self.theta

    @property
    def sigma(self):
        return self._sigma


class GA:
    name = "ga"

    def __init__(self, x0, sigma: float, popsize: int, seed: int, elite_frac: float = 0.1,
                 parent_frac: float = 0.25, mutation: float | None = None):
        self.rng = np.random.default_rng(seed)
        self.P = popsize
        self.n_elite = max(1, int(round(elite_frac * popsize)))
        self.n_parents = max(2, int(round(parent_frac * popsize)))
        self.mut = mutation if mutation is not None else sigma / 4
        x0 = np.asarray(x0, float)
        self.pop = x0 + sigma * self.rng.standard_normal((popsize, len(x0)))
        self.best = x0.copy()

    def ask(self):
        return self.pop

    def tell(self, fitness):
        order = np.argsort(-np.asarray(fitness, float))
        elite = self.pop[order[: self.n_elite]]
        parents = self.pop[order[: self.n_parents]]
        self.best = elite[0].copy()
        idx = self.rng.integers(0, len(parents), self.P - self.n_elite)
        children = parents[idx] + self.mut * self.rng.standard_normal((len(idx), self.pop.shape[1]))
        self.pop = np.concatenate([elite, children])

    @property
    def mean(self):
        return self.best

    @property
    def sigma(self):
        return self.mut


def make_optimizer(name: str, x0, sigma: float, popsize: int, seed: int, **kw):
    name = name.lower()
    if name in ("cma", "cmaes", "cma-es"):
        return CMAES(x0, sigma, popsize, seed, **kw)
    if name in ("openai_es", "oes", "es"):
        return OpenAIES(x0, sigma, popsize, seed, **kw)
    if name == "ga":
        return GA(x0, sigma, popsize, seed, **kw)
    raise ValueError(name)


@dataclass
class EvoConfig:
    algo: str = "cmaes"
    popsize: int = 32
    generations: int = 300
    sigma: float = 0.2
    seed: int = 0
    reselect_every: int = 10   # re-evaluate the best-so-far candidates on fixed held-out inits
    n_select_inits: int = 8
    algo_kwargs: dict | None = None

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def evolve(task, cfg: EvoConfig, log=print, x0: np.ndarray | None = None,
           checkpoint: str | Path | None = None, checkpoint_every: int = 25):
    """Run neuroevolution on `task`. Each generation draws NEW initial conditions (shared
    by the whole population), so rules are selected for robustness to the initial noise,
    not for one lucky seed.

    Selection of the returned rule: every `reselect_every` generations, the generation's
    best individual and the optimiser mean are re-scored on a fixed set of held-out initial
    conditions (seed 10**6 + run seed); the returned `best` is the top of that list.

    `checkpoint`: file with the complete search state, rewritten every `checkpoint_every`
    generations. If it exists the run continues from it, with the same result as an
    uninterrupted run (unit-tested).
    """
    n = task.nca.n_params
    rng = np.random.default_rng(cfg.seed)
    if x0 is None:
        x0 = np.zeros(n)
    opt = make_optimizer(cfg.algo, x0, cfg.sigma, cfg.popsize, cfg.seed, **(cfg.algo_kwargs or {}))
    hist = {"gen": [], "best": [], "mean": [], "median": [], "sigma": [], "time": [],
            "select_gen": [], "select_fit": [], "terms_best": []}
    sel_seed = 10 ** 6 + cfg.seed
    best = {"fitness": -np.inf, "theta": np.asarray(x0, float).copy(), "gen": -1}
    g0, t0 = 0, time.time()
    checkpoint = Path(checkpoint) if checkpoint else None
    if checkpoint and checkpoint.exists():
        with open(checkpoint, "rb") as fh:
            c = pickle.load(fh)
        if c["cfg"] != asdict(cfg):
            raise ValueError(f"{checkpoint} was written by another configuration; delete it to start again")
        opt, rng, hist, best, g0, t0 = c["opt"], c["rng"], c["hist"], c["best"], c["g"], t0 - c["elapsed"]
        log(f"resumed from the checkpoint at generation {g0}")
    for g in range(g0, cfg.generations):
        X = opt.ask()
        task.set_progress(g / cfg.generations)
        res = task.evaluate(X, seed=int(rng.integers(2 ** 31)))
        f = res["fitness"]
        opt.tell(f)
        ib = int(np.argmax(f))
        hist["gen"].append(g)
        hist["best"].append(float(f[ib]))
        hist["mean"].append(float(np.mean(f)))
        hist["median"].append(float(np.median(f)))
        hist["sigma"].append(opt.sigma)
        hist["time"].append(time.time() - t0)
        hist["terms_best"].append({k: float(v[ib]) for k, v in res["terms"].items()})
        if (g + 1) % cfg.reselect_every == 0 or g == cfg.generations - 1:
            cands = np.stack([X[ib], opt.mean])
            task.set_progress(1.0)  # select on the full fitness
            r = task.evaluate(cands, seed=sel_seed, n_init=cfg.n_select_inits)
            j = int(np.argmax(r["fitness"]))
            hist["select_gen"].append(g)
            hist["select_fit"].append(float(r["fitness"][j]))
            if r["fitness"][j] > best["fitness"]:
                best = {"fitness": float(r["fitness"][j]), "theta": cands[j].copy(), "gen": g}
            log(f"gen {g + 1:4d}  best {f[ib]:.3f}  mean {np.mean(f):.3f}  "
                f"sel {r['fitness'][j]:.3f} (best-so-far {best['fitness']:.3f})  "
                f"sigma {opt.sigma:.3f}  {time.time() - t0:.0f}s")
        if checkpoint and (g + 1) % checkpoint_every == 0:
            tmp = checkpoint.with_name(checkpoint.name + ".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"cfg": asdict(cfg), "opt": opt, "rng": rng, "hist": hist, "best": best,
                             "g": g + 1, "elapsed": time.time() - t0}, fh)
            os.replace(tmp, checkpoint)  # never leaves a half-written checkpoint
    task.set_progress(1.0)
    return best, hist
