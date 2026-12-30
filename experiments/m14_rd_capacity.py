"""Can the RD-constrained rule of M14.2 make spots at all? Random search in a hand-built family.

    python experiments/m14_rd_capacity.py

Two of the eight channels hold an activator u and an inhibitor v:
    du = r (A tanh(k u) - u - q v + h) + Du lap u,    dv = r e (u - v) + Dv lap v.
Every member is an exact weight setting of the RD-constrained network that the evolution strategy searched.
The best of N random members is chosen on one set of starts and scored on a fresh one.
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from m9_budget import cfg_for  # noqa: E402
from morphogen.runs import build  # noqa: E402
from morphogen.utils import RESULTS, get_device, seed_everything, set_by_path  # noqa: E402

LIN, BIAS = 0.1, 3.0  # tanh(LIN x) / LIN is close to x; tanh(BIAS) is a constant


def theta_of(nca, A, k, q, h, r, e, Du, Dv):
    w = {n: torch.zeros(s) for n, s in nca.shapes.items()}
    w["W1"][0, 0] = k                           # unit 0: tanh(k u)
    w["W1"][0, 1] = w["W1"][1, 2] = LIN         # units 1, 2: u and v
    w["b1"][3] = BIAS                           # unit 3: constant
    w["W2"][0, 0], w["W2"][1, 0], w["W2"][2, 0] = r * A, -r / LIN, -r * q / LIN
    w["W2"][3, 0] = r * h / math.tanh(BIAS)
    w["W2"][1, 1], w["W2"][2, 1] = r * e / LIN, -r * e / LIN
    w["D"][:] = -2.0
    for c, d in ((0, Du), (1, Dv)):
        w["D"][c] = math.log(d / (0.5 - d)) / 5
    return torch.cat([w[n].reshape(-1) for n in nca.shapes])


def main(N=1024, chunk=64):
    seed_everything(0)
    cfg = set_by_path(set_by_path(cfg_for("spots", "oes_v3", "spots_rd_b600"), "nca.kind", "rd"), "nca.hidden", 38)
    nca, task = build(cfg, get_device())
    g = torch.Generator().manual_seed(0)
    lo = torch.tensor([1.0, 0.5, 0.5, -0.6, 0.05, 0.5, 0.01, 0.2])
    hi = torch.tensor([3.0, 3.0, 3.0, 0.6, 0.6, 3.0, 0.12, 0.49])
    par = lo + (hi - lo) * torch.rand(N, 8, generator=g)
    th = torch.stack([theta_of(nca, *p.tolist()) for p in par])
    fit = torch.cat([torch.as_tensor(task.evaluate(t, seed=11, n_init=2)["fitness"]).cpu() for t in th.split(chunk)])
    i = int(fit.argmax())
    test = float(torch.as_tensor(task.evaluate(th[i:i + 1], seed=1_000_000, n_init=16)["fitness"])[0])
    names = ("A", "k", "q", "h", "r", "e", "Du", "Dv")
    out = {"n": N, "best_selection": float(fit[i]), "test_fitness_v3": test,
           "share_above_0.206": float((fit > 0.206).float().mean()), "params": dict(zip(names, par[i].tolist())),
           "theta": th[i].tolist()}
    d = RESULTS / "m14_baselines"
    (d / "rd_capacity.json").write_text(json.dumps(out), encoding="utf8")
    print({k: v for k, v in out.items() if k != "theta"})


if __name__ == "__main__":
    main()
