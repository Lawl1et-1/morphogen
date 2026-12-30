"""Running, saving and re-loading evolution runs (one directory per seed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .evolution import EvoConfig, evolve
from .nca import NCA, RDNCA, NCAConfig
from .tasks import Task, TaskConfig
from .utils import RESULTS, get_device, load_json, save_json, seed_everything
from .viz import hstack_frames, label_frame, labels_to_rgb, montage, save_gif, to_rgb, upscale


def build(cfg: dict, device=None):
    dev = device or get_device(None if cfg.get("device", "auto") == "auto" else cfg["device"])
    ncfg = NCAConfig.from_dict(cfg["nca"])
    nca = (RDNCA if ncfg.kind == "rd" else NCA)(ncfg, dev)
    task = Task(TaskConfig.from_dict(cfg["task"]), nca)
    return nca, task


def run_dir(cfg: dict, seed: int, root: Path | None = None) -> Path:
    return (root or RESULTS / "runs") / cfg["name"] / f"seed{seed}"


def frame_of(nca: NCA, s: torch.Tensor, target: str) -> np.ndarray:
    """RGB image of one state (C, H, W)."""
    if target == "flag":
        return labels_to_rgb(nca.labels(s))
    return to_rgb(nca.visible(s))


def emergence_frames(nca, theta, task_cfg, seed: int, every: int, scale: int = 3,
                     caption: str = "") -> list[np.ndarray]:
    g = torch.Generator(device=nca.device).manual_seed(seed)
    s = nca.init_state(1, 1, task_cfg.height, task_cfg.width, generator=g)
    total = task_cfg.steps + task_cfg.extra_steps
    _, rec = nca.rollout(theta[None], s, total, record=list(range(0, total + 1, every)),
                         generator=g)
    frames = []
    for t in sorted(rec):
        img = upscale(frame_of(nca, rec[t][0, 0], task_cfg.target), scale)
        frames.append(label_frame(img, f"{caption} t={t}"))
    return frames


def evaluate_rule(task: Task, theta: np.ndarray, seed: int, n: int) -> dict:
    r = task.evaluate(theta[None], seed=seed, n_init=n, return_states=True)
    fpi = r["fitness_per_init"][0]
    return {
        "fitness_mean": float(fpi.mean()),
        "fitness_std": float(fpi.std()),
        "fitness_per_init": fpi.tolist(),
        "terms": {k: float(v[0]) for k, v in r["terms"].items()},
        "s_T2": r["s_T2"][0],
    }


def run_one(cfg: dict, seed: int, root: Path | None = None, force: bool = False,
            log=print) -> dict:
    """Evolve one rule for `seed`, save everything, return the summary. Skips finished runs."""
    out = run_dir(cfg, seed, root)
    if (out / "summary.json").exists() and not force:
        log(f"[skip] {out} exists")
        return load_json(out / "summary.json")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    nca, task = build(cfg)
    evo = EvoConfig.from_dict({**cfg["evo"], "seed": seed})
    save_json({**cfg, "seed": seed, "n_params": nca.n_params}, out / "config.json")
    ckpt = out / "checkpoint.pkl"  # an interrupted run continues from here
    if force:
        ckpt.unlink(missing_ok=True)
    with open(out / "log.txt", "a" if ckpt.exists() else "w") as lf:
        def _log(msg):
            lf.write(msg + "\n")
            lf.flush()
            log(f"[{cfg['name']} s{seed}] {msg}")

        x0 = None
        if cfg.get("warm_start"):  # start from the rule of the same seed of an earlier run
            x0 = np.load(RESULTS / "runs" / cfg["warm_start"] / f"seed{seed}" / "best.npz")["theta"]
        best, hist = evolve(task, evo, log=_log, x0=x0, checkpoint=ckpt)
    res = save_result(cfg, seed, out, nca, task, best, hist, hist["time"][-1], evo.algo,
                      evo.popsize * evo.generations, log)
    ckpt.unlink(missing_ok=True)
    return res


def save_result(cfg, seed, out, nca, task, best, hist, wall, algo, evaluations, log=print) -> dict:
    """Test the selected rule on the held-out test inits and write the run directory."""
    theta = best["theta"]
    np.savez(out / "best.npz", theta=theta)
    save_json(hist, out / "history.json", compact=True, digits=5)

    ev = cfg["eval"]
    test = evaluate_rule(task, theta, ev["test_seed"], ev["n_test_inits"])
    imgs = [frame_of(nca, test["s_T2"][i], task.cfg.target) for i in range(min(8, ev["n_test_inits"]))]
    montage(imgs, [f"test init {i}" for i in range(len(imgs))], ncols=4, path=out / "final.png",
            suptitle=f"{cfg['name']} seed {seed}: fitness {test['fitness_mean']:.3f}"
                     f" ± {test['fitness_std']:.3f}")
    frames = emergence_frames(nca, theta, task.cfg, ev["test_seed"], ev["gif_every"],
                              caption=f"{cfg['name']} s{seed}")
    save_gif(frames, out / "emergence.gif", fps=15)
    summary = {
        "name": cfg["name"], "seed": seed, "algo": algo, "n_params": nca.n_params,
        "selection_fitness": best["fitness"], "selected_at_gen": best["gen"],
        "test_fitness_mean": test["fitness_mean"], "test_fitness_std": test["fitness_std"],
        "test_terms": test["terms"], "wall_time_s": wall,
        "evaluations": evaluations,
    }
    save_json(summary, out / "summary.json")
    log(f"[{cfg['name']} s{seed}] done: test {test['fitness_mean']:.3f} ± {test['fitness_std']:.3f}"
        f" in {wall / 60:.1f} min")
    return summary


def load_run(path: str | Path, device=None):
    """-> (cfg, nca, task, theta)."""
    path = Path(path)
    cfg = load_json(path / "config.json")
    nca, task = build(cfg, device)
    theta = np.load(path / "best.npz")["theta"]
    return cfg, nca, task, theta


def aggregate(cfg: dict, seeds, root: Path | None = None) -> dict:
    """Mean/std over seeds + a montage of one test pattern per seed."""
    base = (root or RESULTS / "runs") / cfg["name"]
    sums, imgs, titles = [], [], []
    for s in seeds:
        p = base / f"seed{s}"
        if not (p / "summary.json").exists():
            continue
        sm = load_json(p / "summary.json")
        sums.append(sm)
        _, nca, task, theta = load_run(p)
        r = task.evaluate(theta[None], seed=cfg["eval"]["test_seed"], n_init=2, return_states=True)
        for i in range(2):
            imgs.append(frame_of(nca, r["s_T2"][0, i], task.cfg.target))
            titles.append(f"seed {s} ({sm['test_fitness_mean']:.2f})")
    if not sums:
        return {}
    f = np.array([s["test_fitness_mean"] for s in sums])
    agg = {"name": cfg["name"], "n_seeds": len(sums), "test_fitness_mean": float(f.mean()),
           "test_fitness_std": float(f.std(ddof=1)) if len(f) > 1 else 0.0, "per_seed": {s["seed"]: s["test_fitness_mean"] for s in sums},
           "wall_time_min_mean": float(np.mean([s["wall_time_s"] for s in sums]) / 60)}
    terms = sums[0]["test_terms"].keys()
    agg["terms_mean"] = {k: float(np.mean([s["test_terms"][k] for s in sums])) for k in terms}
    save_json(agg, base / "aggregate.json")
    montage(imgs, titles, ncols=4, path=base / "seeds.png",
            suptitle=f"{cfg['name']}: one rule per seed, two test initial conditions each")
    return agg
