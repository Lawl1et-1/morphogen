"""How long the third band lasts: share of 16 test-like runs with three clean bands (the strict
test of `has_three_bands`) after 1, 2, 4 and 8 formation times T, and 4 T after erasing the middle
third. The v2 score cannot answer this, because two bands already score about 0.65.

    python experiments/m9_flag_bands.py          # about 1 min on a GPU
"""
import torch

from morphogen.analysis import EvalSpec, NCAModel, formed, has_three_bands
from morphogen.runs import load_run
from morphogen.utils import RESULTS, get_device, save_json, seed_everything


def share(model, s):
    return float(has_three_bands(model.image(s)).float().mean())


def main():
    seed_everything(0)
    dev, out = get_device(), {}
    for run in ("flag", "flag_v3"):
        out[run] = {}
        for p in sorted((RESULTS / "runs" / run).glob("seed[0-9]")):
            _, nca, task, theta = load_run(p, dev)
            T = task.cfg.steps + task.cfg.extra_steps
            m = NCAModel(nca, theta, "flag", T_form=T)
            with torch.no_grad():
                s = formed(m, EvalSpec(size=64, height=32, n=16))
                W = m.image(s).shape[-1]
                r = {"1": share(m, s)}
                healed = m.run(m.erase(s, 0, m.image(s).shape[-2], W // 3, 2 * W // 3), 4 * T)
                r["4T after damage"] = share(m, healed)
                done = 1
                for k in (2, 4, 8):
                    s = m.run(s, (k - done) * T)
                    done = k
                    r[str(k)] = share(m, s)
            out[run][p.name] = r
            print(run, p.name, {k: round(v, 2) for k, v in r.items()}, flush=True)
    d = RESULTS / "m9_flag_bands"
    d.mkdir(parents=True, exist_ok=True)
    save_json(out, d / "results.json")


if __name__ == "__main__":
    main()
