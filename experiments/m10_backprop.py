"""Backprop baseline: is the limit the architecture or the gradient-free search?

Trains the same 656-parameter NCA by gradient descent (Adam, backpropagation through the
whole 256-update rollout) on a differentiable version of the same fitness
(morphogen/softfit.py). Checkpoints are selected on the same held-out inits as the evolved
rules and tested on the same test inits, always with the original, hard fitness.

    python experiments/m10_backprop.py --seeds 0 1 2 --version 3

All seeds train at once (independent rules, inits and update masks in one batched rollout).
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch

from morphogen.runs import build, save_result
from morphogen.softfit import leaky_clamp, leaky_clamp01, soft_alive, soft_pattern_score
from morphogen.utils import RESULTS, ROOT, get_device, load_config, save_json, seed_everything


def train_step(nca, z, prep, gen, leak=0.1):
    """Same forward pass as NCA._step, but entries pinned at the state clamp keep a small
    gradient. Returns the state before and after the clamp."""
    B, PC, H, W = z.shape
    P = prep["P"]
    m = torch.rand(B, P, 1, H, W, generator=gen, device=z.device) < nca.cfg.fire_rate
    ds = (nca._increment(z, prep).view(B, P, PC // P, H, W) * m).view(B, PC, H, W)
    raw = z + nca.cfg.dt * ds
    return raw, leaky_clamp(raw, -nca.cfg.bound, nca.cfg.bound, leak)


def soft_fitness(nca, tc, theta, n_init, gen, s0=None, t1=None):
    """(P, B) differentiable fitness of P rules on fresh, independent initial conditions.
    With `s0` (P, B, C, H, W): start there, score after `t1` and `t1 + extra_steps` updates, and also
    return the final states (state-pool training)."""
    P = theta.shape[0]
    prep = nca.prepare(theta)
    t1 = t1 or tc.steps
    z = nca.to_internal(nca.init_state(P, n_init, tc.height, tc.width, generator=gen, shared=False) if s0 is None else s0)
    vis = []
    for t in range(1, t1 + tc.extra_steps + 1):
        raw, z = train_step(nca, z, prep, gen)
        if t in (t1, t1 + tc.extra_steps):
            v = nca.to_public(z, P)[:, :, nca.cfg.visible[0]]
            vis.append(leaky_clamp01(v).reshape(P * n_init, tc.height, tc.width))
    s1, s2 = (soft_pattern_score(x, tc.target, tc.wavelength, tc.fitness_version) for x in vis)
    stab = (1 - (vis[1] - vis[0]).abs().mean((-2, -1)) / 0.3).clamp(0, 1)
    f = (0.5 * (s1 + s2) * (0.4 + 0.6 * stab)).reshape(P, n_init)
    f = f * soft_alive(nca.to_public(raw, P), nca.cfg.bound)
    return f if s0 is None else (f, nca.to_public(z.detach(), P))


def perturb_weights(theta, level, gen):
    """theta + Gaussian noise of `level` times each rule's own weight RMS (gradient flows to theta)."""
    rms = theta.detach().pow(2).mean(1, keepdim=True).sqrt()
    return theta + level * rms * torch.randn(theta.shape, generator=gen, device=theta.device)


class StatePool:
    """Growing-NCA training pool (Mordvintsev et al. 2020): every step continues stored states, so rules
    are trained on patterns many formation times old. The worst sample of each batch restarts from noise."""

    def __init__(self, nca, tc, P, size, gen):
        self.nca, self.tc, self.gen = nca, tc, gen
        self.s = nca.init_state(P, size, tc.height, tc.width, generator=gen, shared=False)

    @torch.no_grad()
    def sample(self, B):
        P, n = self.s.shape[:2]
        idx = torch.rand(P, n, generator=self.gen, device=self.s.device).argsort(1)[:, :B]
        s = self.s[torch.arange(P, device=idx.device)[:, None], idx].clone()
        v = self.nca.visible(s).flatten(0, 1)
        worst = soft_pattern_score(v, self.tc.target, self.tc.wavelength, self.tc.fitness_version).view(P, B).nan_to_num(-1).argmin(1)
        s[torch.arange(P), worst.cpu()] = self.nca.init_state(P, 1, *s.shape[-2:], generator=self.gen, shared=False)[:, 0]
        return idx, s

    def store(self, idx, s):
        fresh = self.nca.init_state(*s.shape[:2], *s.shape[-2:], generator=self.gen, shared=False)
        ok = torch.isfinite(s).flatten(2).all(2)[:, :, None, None, None]
        self.s[torch.arange(len(idx), device=idx.device)[:, None], idx] = torch.where(ok, s, fresh)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--target", default="spots")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lrs", type=float, nargs="+", default=[4e-3], help="one, or one per seed (4e-3 was chosen on seed 100)")
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--init-scale", type=float, default=0.1)
    ap.add_argument("--select-every", type=int, default=50)
    ap.add_argument("--name", default="backprop_spots")
    ap.add_argument("--save", type=int, default=1)
    ap.add_argument("--recover", action="store_true", help="after a collapse (selection fitness below "
                    "half of the best) go back to the best rule and halve the learning rate of that seed")
    ap.add_argument("--weight-noise", type=float, default=0.0, help="Gaussian noise on the weights in every step, relative to their RMS")
    ap.add_argument("--pool", type=int, default=0, help="state pool of this size per rule, first score after 64-192 updates")
    ap.add_argument("--stop-after", type=int, default=None, help="stop at this iteration (tests the resume)")
    a = ap.parse_args(argv)
    dev = get_device()
    cfg = load_config(ROOT / "configs" / f"{a.target}.yaml")
    cfg["name"] = a.name
    cfg["task"]["fitness_version"] = a.version
    cfg["backprop"] = {k: v for k, v in vars(a).items() if k not in ("seeds", "save", "name", "stop_after")}
    if not a.recover:
        del cfg["backprop"]["recover"]
    for k in ("weight_noise", "pool"):  # absent from the config when unused, as in the first runs
        if not getattr(a, k):
            del cfg["backprop"][k]
    nca, task = build(cfg, dev)
    P = len(a.seeds)
    lrs = torch.tensor(a.lrs * P if len(a.lrs) == 1 else a.lrs, device=dev)[:, None]
    seed_everything(a.seeds[0])
    theta = torch.stack([a.init_scale * torch.randn(
        nca.n_params, generator=torch.Generator().manual_seed(s)) for s in a.seeds]).to(dev)
    theta.requires_grad_()
    gen = torch.Generator(device=dev).manual_seed(12345 + sum(a.seeds))
    pool = StatePool(nca, task.cfg, P, a.pool, gen) if a.pool else None
    m, v = torch.zeros_like(theta), torch.zeros_like(theta)
    best = [{"fitness": -np.inf, "theta": None, "gen": -1} for _ in a.seeds]
    hist = [{"iter": [], "soft": [], "select_gen": [], "select_fit": [], "grad_norm": []} for _ in a.seeds]
    it0, t0 = 0, time.time()
    lr_scale = torch.ones(len(a.seeds), 1, device=dev)
    # an interrupted run continues from here; one file per batch of seeds
    ckpt = RESULTS / "runs" / a.name / f"checkpoint.{'-'.join(map(str, a.seeds))}.pt"
    if a.save and ckpt.exists():
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        if c["cfg"] != cfg or c["seeds"] != a.seeds:
            raise ValueError(f"{ckpt} was written by another configuration; delete it to start again")
        theta.data.copy_(c["theta"])
        gen.set_state(c["gen"].cpu())
        m, v, best, hist, it0, t0 = c["m"], c["v"], c["best"], c["hist"], c["it"], t0 - c["elapsed"]
        lr_scale = c.get("lr_scale", lr_scale).to(dev)
        if pool:
            pool.s = c["pool"].to(dev)
        print(f"resumed from the checkpoint at iteration {it0}", flush=True)
    for it in range(it0 + 1, a.iters + 1):
        th_step = perturb_weights(theta, a.weight_noise, gen) if a.weight_noise else theta
        if pool:
            idx, s0 = pool.sample(a.n_init)
            t1 = int(torch.randint(64, 193, (1,), generator=gen, device=dev))  # mean 128, as the fixed horizon
            f, s_end = soft_fitness(nca, task.cfg, th_step, a.n_init, gen, s0, t1)
            pool.store(idx, s_end)
            f = f.mean(1)
        else:
            f = soft_fitness(nca, task.cfg, th_step, a.n_init, gen).mean(1)
        (grad,) = torch.autograd.grad(-f.sum(), theta)
        with torch.no_grad():
            gn = grad.norm(dim=1, keepdim=True)
            bad = ~torch.isfinite(gn)
            grad = torch.where(bad, torch.zeros_like(grad), grad / (gn + 1e-8))  # unit norm
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            lr = lrs * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / a.iters)))  # cosine to 10 %
            theta -= lr_scale * lr * (m / (1 - 0.9 ** it)) / ((v / (1 - 0.999 ** it)).sqrt() + 1e-8)
        if it % a.select_every == 0 or it == a.iters:
            th = theta.detach().cpu().numpy()
            for i, s in enumerate(a.seeds):
                fit = float(task.evaluate(th[i:i + 1], seed=10 ** 6 + s, n_init=8)["fitness"][0])
                h = hist[i]
                h["iter"].append(it), h["soft"].append(float(f[i])), h["grad_norm"].append(float(gn[i]))
                h["select_gen"].append(it), h["select_fit"].append(fit)
                if fit > best[i]["fitness"]:
                    best[i] = {"fitness": fit, "theta": th[i].copy(), "gen": it}
                elif a.recover and best[i]["fitness"] > 0.05 and fit < 0.5 * best[i]["fitness"]:
                    with torch.no_grad():
                        theta[i] = torch.as_tensor(best[i]["theta"], device=dev)
                        m[i] = 0
                        lr_scale[i] *= 0.5
                    h.setdefault("recovered_at", []).append(it)
                    print(f"seed {s}: collapse at {it} ({fit:.3f}), back to the rule of step "
                          f"{best[i]['gen']} ({best[i]['fitness']:.3f}), learning rate x{float(lr_scale[i]):g}",
                          flush=True)
            if it % (4 * a.select_every) == 0 or it == a.select_every:
                print(f"it {it} {time.time() - t0:.0f}s  soft " + " ".join(f"{x:.3f}" for x in f.tolist())
                      + "  hard-sel " + " ".join(f"{h['select_fit'][-1]:.3f}" for h in hist)
                      + "  best " + " ".join(f"{b['fitness']:.3f}" for b in best)
                      + "  |g| " + " ".join(f"{x:.1e}" for x in gn[:, 0].tolist()), flush=True)
            if a.save:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"cfg": cfg, "seeds": a.seeds, "theta": theta.detach(), "m": m, "v": v, "lr_scale": lr_scale,
                            "best": best, "hist": hist, "it": it, "elapsed": time.time() - t0,
                            "gen": gen.get_state(), "pool": pool.s if pool else None}, str(ckpt) + ".tmp")
                os.replace(str(ckpt) + ".tmp", ckpt)
            if a.stop_after and it >= a.stop_after:
                return
    if not a.save:
        return best
    for i, s in enumerate(a.seeds):
        out = RESULTS / "runs" / a.name / f"seed{s}"
        out.mkdir(parents=True, exist_ok=True)
        save_json({**cfg, "seed": s, "n_params": nca.n_params}, out / "config.json")
        # wall time is shared by all seeds of this batched run
        save_result(cfg, s, out, nca, task, best[i], hist[i], time.time() - t0, "adam_bptt",
                    a.iters)
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
