"""Larger budget and fitness v3: pilot of three search setups on spots, then the winner on
all pattern targets.

    python experiments/m9_budget.py run --arm cma_v2 --seeds 100 101     # pilot run(s)
    python experiments/m9_budget.py choose                               # apply the rule
    python experiments/m9_budget.py final --targets spots --seeds 0 1    # winner, final seeds
    python experiments/m9_budget.py aggregate

Everything is resumable: finished seeds are skipped. Pilot seeds (100, 101) are development
seeds and are not part of the final 5-seed results.
"""
from __future__ import annotations

import argparse
import os

# Several runs share the machine. With all cores per process, the CMA-ES eigendecomposition
# took 0.6 s per generation instead of 0.05 s. Must be set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch

from morphogen.runs import aggregate, load_run, run_one
from morphogen.utils import ROOT, RESULTS, load_config, load_json, save_json, set_by_path

OUT = RESULTS / "m9_budget"
BUDGET = {"evo.popsize": 64, "evo.generations": 600}
OES = {"evo.algo": "openai_es", "evo.sigma": 0.05, "evo.algo_kwargs": {"lr": 0.03}}
ARMS = {
    "cma_v2": {"task.fitness_version": 2},
    "cma_v3": {"task.fitness_version": 3},
    "oes_v3": {"task.fitness_version": 3, **OES},
}
VAL_SEED, VAL_N = 3_000_000, 32  # held-out inits for the choice; test inits are 2_000_000


def cfg_for(target, arm, name):
    cfg = load_config(ROOT / "configs" / f"{target}.yaml")
    for k, v in {**BUDGET, **ARMS[arm]}.items():
        cfg = set_by_path(cfg, k, v)
    cfg["name"] = name
    return cfg


def score_both(run_path, seed, n):
    """Fitness of a saved rule under v2 AND v3 on the same initial conditions."""
    _, nca, task, theta = load_run(run_path)
    out = {}
    for v in (2, 3):
        task.cfg.fitness_version = v
        out[f"v{v}"] = float(task.evaluate(theta[None], seed=seed, n_init=n)["fitness"][0])
    return out


def choose():
    res = {}
    for arm in ARMS:
        r = [score_both(RESULTS / "runs" / f"pilot_{arm}" / f"seed{s}", VAL_SEED, VAL_N)
             for s in (100, 101)]
        res[arm] = {"per_seed": r, "v2": float(np.mean([x["v2"] for x in r])),
                    "v3": float(np.mean([x["v3"] for x in r]))}
        res[arm]["criterion"] = 0.5 * (res[arm]["v2"] + res[arm]["v3"])
        print(arm, {k: round(v, 3) for k, v in res[arm].items() if k != "per_seed"}, r)
    winner = max(res, key=lambda a: res[a]["criterion"])
    save_json({"arms": res, "winner": winner, "val_seed": VAL_SEED, "val_n": VAL_N},
              OUT / "pilot.json", digits=5)
    print("winner:", winner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "choose", "final", "aggregate"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--targets", nargs="*", default=["spots", "stripes", "labyrinth"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "run":
        for s in a.seeds:
            run_one(cfg_for("spots", a.arm, f"pilot_{a.arm}"), s)
    elif a.stage == "choose":
        choose()
    else:
        arm = load_json(OUT / "pilot.json")["winner"]
        for t in a.targets:
            cfg = cfg_for(t, arm, f"{t}_b600")
            if a.stage == "final":
                for s in a.seeds:
                    run_one(cfg, s)
            else:
                print(t, aggregate(cfg, range(5)).get("per_seed"))


if __name__ == "__main__":
    main()
