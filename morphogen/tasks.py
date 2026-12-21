"""Tasks = (initial conditions, rollout length, fitness). A task evaluates a whole
population of NCA rules in one batched call and returns one fitness per individual."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .fitness import combine, flag_score, pattern_score
from .nca import NCA


@dataclass
class TaskConfig:
    target: str = "spots"          # spots | stripes | labyrinth | flag
    wavelength: float = 11.5
    height: int = 64
    width: int = 64
    steps: int = 128               # T: pattern is scored at T ...
    extra_steps: int = 128         # ... and again at T + extra_steps (persistence)
    n_init: int = 4                # random initial conditions per individual
    fitness_version: int = 2       # 2 = original; 3 = no bimodality / flag class-fraction gate
    flag_gate_ramp: float = 0.0    # flag v3: fraction of the run over which the gate fades in
    chunk: int = 64                # max individuals simulated at once (GPU memory)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TaskConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def saturation(s: torch.Tensor, bound: float) -> torch.Tensor:
    """Fraction of state entries pinned at the clamp bound, per rollout: (P, B)."""
    return (s.abs() >= 0.999 * bound).float().mean((2, 3, 4))


class Task:
    def __init__(self, cfg: TaskConfig, nca: NCA):
        self.cfg = cfg
        self.nca = nca
        self.gate_strength = 1.0

    def set_progress(self, p: float) -> None:
        """Called by the optimiser with p = generation / generations (flag gate schedule).
        p = 1 restores the full fitness, which selection and testing always use."""
        r = self.cfg.flag_gate_ramp
        self.gate_strength = 1.0 if r <= 0 else min(1.0, p / r)

    # ------------------------------------------------------------ scoring
    def snapshot_score(self, s: torch.Tensor):
        """s (P, B, C, H, W) -> score (P, B), terms dict of (P, B)."""
        P, B = s.shape[:2]
        if self.cfg.target == "flag":
            # soft class fractions (see DECISIONS: argmax labels gave a flat landscape)
            pr = self.nca.class_probs(s)
            sc, t = flag_score(pr.reshape(P * B, *pr.shape[-3:]), self.cfg.fitness_version,
                               self.gate_strength)
        else:
            x = self.nca.visible(s).reshape(P * B, *s.shape[-2:])
            sc, t = pattern_score(x, self.cfg.target, self.cfg.wavelength,
                                  self.cfg.fitness_version)
        return sc.reshape(P, B), {k: v.reshape(P, B) for k, v in t.items()}

    def persistence(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Pixel-level stability between the two snapshots, (P, B) in [0, 1]."""
        if self.cfg.target == "flag":
            changed = (self.nca.labels(s1) != self.nca.labels(s2)).float().mean((-2, -1))
            return (1 - changed / 0.3).clamp(0, 1)
        d = (self.nca.visible(s2) - self.nca.visible(s1)).abs().mean((-2, -1))
        return (1 - d / 0.3).clamp(0, 1)

    @torch.no_grad()
    def evaluate(self, theta, seed: int, n_init: int | None = None, return_states=False):
        """Fitness of each row of theta. All individuals share the same `n_init` initial
        conditions (drawn from `seed`) so they are ranked on equal footing."""
        c = self.cfg
        if not isinstance(theta, torch.Tensor):
            theta = torch.as_tensor(np.asarray(theta), dtype=torch.float32)
        theta = theta.to(self.nca.device, torch.float32)
        P = theta.shape[0]
        B = n_init or c.n_init
        fits, terms_all, states = [], [], []
        for i in range(0, P, c.chunk):
            th = theta[i:i + c.chunk]
            g = torch.Generator(device=self.nca.device).manual_seed(int(seed))
            s0 = self.nca.init_state(th.shape[0], B, c.height, c.width, generator=g)
            s1, _ = self.nca.rollout(th, s0, c.steps, generator=g)
            s2, _ = self.nca.rollout(th, s1, c.extra_steps, generator=g)
            sc1, t1 = self.snapshot_score(s1)
            sc2, _ = self.snapshot_score(s2)
            stab = self.persistence(s1, s2)
            finite = torch.isfinite(s2).all(2).all(-1).all(-1).float()
            alive = finite * (1 - saturation(s2, self.nca.cfg.bound))
            f = combine(sc1, sc2, stab, alive)  # (P, B)
            f = torch.nan_to_num(f, nan=0.0)
            fits.append(f)
            t1 = dict(t1)
            t1["stability"] = stab
            t1["alive"] = alive
            t1["score_T"] = sc1
            t1["score_T2"] = sc2
            terms_all.append(t1)
            if return_states:
                states.append((s1.cpu(), s2.cpu()))
        f = torch.cat(fits, 0)  # (P, B)
        terms = {k: torch.cat([t[k] for t in terms_all], 0) for k in terms_all[0]}
        out = {
            "fitness": f.mean(1).cpu().numpy(),
            "fitness_per_init": f.cpu().numpy(),
            "terms": {k: v.float().mean(1).cpu().numpy() for k, v in terms.items()},
        }
        if return_states:
            out["s_T"] = torch.cat([s[0] for s in states], 0)
            out["s_T2"] = torch.cat([s[1] for s in states], 0)
        return out
