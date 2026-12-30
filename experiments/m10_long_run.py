"""Do the gradient-trained spot rules last? Pattern score (v2) after 1 to 16 formation times T, for every backprop rule and every new evolved spot rule. Training only ever
saw T and T + 128 steps.

    python experiments/m10_long_run.py          # about 1 min on a GPU
"""
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from morphogen.analysis import EvalSpec, NCAModel, formed, score_images  # noqa: E402
from morphogen.runs import load_run  # noqa: E402
from morphogen.utils import RESULTS, get_device, save_json, seed_everything  # noqa: E402

TIMES = (1, 2, 4, 8, 16)
RUNS = ("backprop_spots", "backprop_spots_recover", "spots_b600")
OUT = RESULTS / "m10_long_run"


def main():
    seed_everything(0)
    dev, out, shots = get_device(), {}, {}
    for run in RUNS:
        out[run] = {}
        for p in sorted((RESULTS / "runs" / run).glob("seed[0-9]")):
            _, nca, task, theta = load_run(p, dev)
            T = task.cfg.steps + task.cfg.extra_steps
            m = NCAModel(nca, theta, "spots", T_form=T)
            r, imgs, done = {}, [], 1
            with torch.no_grad():
                s = formed(m, EvalSpec(size=64, n=16))
                for k in TIMES:
                    if k > done:
                        s = m.run(s, (k - done) * T)
                        done = k
                    x = m.image(s)
                    r[str(k)] = float(score_images(x, "spots", 11.5).mean())
                    imgs.append(x[0].cpu().numpy())
            out[run][p.name] = r
            shots[(run, p.name)] = imgs
            print(run, p.name, "T=%d" % T, " ".join(f"{k}T {v:.2f}" for k, v in r.items()), flush=True)
    d = OUT
    save_json(out, d / "results.json")
    rows = [("backprop_spots", "seed1"), ("backprop_spots_recover", "seed1"), ("spots_b600", "seed0")]
    names = ["backprop, seed 1", "backprop + recovery, seed 1", "evolved, new rules, seed 0"]
    fig, ax = plt.subplots(3, len(TIMES), figsize=(11, 7.4))
    for i, (key, name) in enumerate(zip(rows, names)):
        for j, k in enumerate(TIMES):
            ax[i, j].imshow(shots[key][j], cmap="magma", vmin=0, vmax=1)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])  # noqa: E702
            ax[i, j].set_title(f"{k} T, score {out[key[0]][key[1]][str(k)]:.2f}", fontsize=9)
        ax[i, 0].set_ylabel(name, fontsize=9)
    fig.suptitle("Spot rules left running (T = formation time)")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(d / "long_run.png", dpi=110)


if __name__ == "__main__":
    main()
