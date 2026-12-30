"""M13, main experiment: tune E and F, train D, E, F with the seed rule, then OpenAI-ES sigma 0.01 and
CMA-ES. Everything is resumable: run the same command again after an interruption. Protocol: DECISIONS.md, M13.

    python -u experiments/m13_run.py            # about 6 h on a GTX 1660 Ti
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import m10_backprop  # noqa: E402
from m9_budget import cfg_for  # noqa: E402

from morphogen.runs import run_one  # noqa: E402
from morphogen.utils import RESULTS, load_json, save_json, set_by_path  # noqa: E402

OUT = RESULTS / "m13_main"
LRS = [1e-3, 2e-3, 4e-3, 8e-3]
COND = {"D": ("backprop_spots", []), "E": ("backprop_pool", ["--pool", "64"]), "F": ("backprop_noise08", ["--weight-noise", "0.08"])}
T0 = time.time()


def log(*m):
    line = f"[{(time.time() - T0) / 3600:.2f} h] " + " ".join(map(str, m))
    print(line, flush=True)
    with open(OUT / "progress.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tuned_lr(c):
    if c == "D":
        return 4e-3  # M10: 0.13, 0.38, 0.52, 0.44 on the same grid
    f = OUT / "tuning.json"
    d = load_json(f) if f.exists() else {}
    if c not in d:
        best = m10_backprop.main(["--seeds", *["100"] * 4, "--lrs", *map(str, LRS), "--iters", "400", "--n-init", "2",
                                  "--save", "0", *COND[c][1]])
        fit = [b["fitness"] for b in best]
        d[c] = {"lrs": LRS, "selection_fitness": fit, "chosen": LRS[int(np.argmax(fit))]}
        save_json(d, f)
        log("tuning", c, d[c])
    return d[c]["chosen"]


def train(c, seeds):
    run = COND[c][0]
    todo = [s for s in seeds if not (RESULTS / "runs" / run / f"seed{s}" / "summary.json").exists()]
    if todo:
        m10_backprop.main(["--seeds", *map(str, todo), "--lrs", str(tuned_lr(c)), "--name", run, *COND[c][1]])


def measure(run, what=("persist",)):
    for w in what:
        subprocess.run([sys.executable, str(Path(__file__).parent / "m12_flatness.py"), w, "--runs", run, "--out", "m13_main"], check=True)


def n_forming(run, seeds):
    measure(run)
    p = load_json(OUT / "persist.json")
    ok = [s for s in seeds if np.mean(p[f"{run}/{s}"]["times"]["1"]["right"]) >= 0.75]
    keep = [s for s in ok if np.mean(p[f"{run}/{s}"]["times"]["16"]["right"]) >= 0.75]
    log(run, "seeds", len(seeds), "form spots:", ok, "and keep them to 16 T:", keep)
    return len(ok)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    more = []
    for c in COND:
        train(c, range(5))
        if n_forming(COND[c][0], range(5)) < 5:
            more.append(c)
    for c in more:
        train(c, range(5, 10))
        n_forming(COND[c][0], range(10))
    for name, arm, extra in (("spots_oes_s001", "oes_v3", {"evo.sigma": 0.01}), ("spots_cma_b600", "cma_v3", {})):
        cfg = cfg_for("spots", arm, name)
        for k, v in extra.items():
            cfg = set_by_path(cfg, k, v)
        for s in range(5):
            r = run_one(cfg, s, log=lambda m: None)
            log(name, s, f"test fitness {r['test_fitness_mean']:.3f}, {r['wall_time_s'] / 60:.0f} min")
        n_forming(name, range(5))
    measure("spots_b600")
    for run in ("backprop_spots", "backprop_pool", "backprop_noise08", "spots_oes_s001", "spots_cma_b600", "spots_b600"):
        measure(run, ("flat",))
    log("all done")


if __name__ == "__main__":
    main()
