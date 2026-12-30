"""M13 analysis, written before any M13 rule was trained. Protocol and decision rule: DECISIONS.md, M13.

    python experiments/m13_analyse.py [--existing]      # --existing: the exploratory set of M12.4
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, rankdata

sys.path.insert(0, str(Path(__file__).parent))
from m12_flatness import EXISTING, table  # noqa: E402

from morphogen.stats import bootstrap_ci  # noqa: E402
from morphogen.utils import RESULTS, load_json, save_json  # noqa: E402

COND = {"backprop_spots": "D backprop", "backprop_pool": "E backprop + pool", "backprop_noise08": "F backprop + 8 % weight noise",
        "backprop_noise03": "F3 backprop + 3 % weight noise", "backprop_noise15": "F15 backprop + 15 % weight noise",
        "spots_b600": "A OpenAI-ES 0.05", "spots_oes_s001": "B OpenAI-ES 0.01", "spots_cma_b600": "C CMA-ES"}


def one_sided_p(a, b):
    """Exact permutation p for mean rank of a > b (at most C(20, 10) splits)."""
    r = rankdata(np.r_[a, b])
    obs = r[:len(a)].sum()
    s = [sum(c) for c in combinations(r, len(a))]
    return float(np.mean(np.array(s) >= obs - 1e-9))


def residual(y, x):
    x = x - x.mean()
    return y - y.mean() - (x * (x @ y) / (x @ x) if x @ x > 0 else 0)


def within(groups, x, y, control=None, n=20_000, seed=0):
    """Average within-group Spearman correlation (weight = group size - 1), permutation p two-sided."""
    rng, data = np.random.default_rng(seed), []
    for g in groups:
        if len(g) < 4:
            continue
        a, b = (rankdata([r[k] for r in g]) for k in (x, y))
        a, b = a - a.mean(), b - b.mean()
        if control:
            c = rankdata([control(r) for r in g])
            a, b = residual(a, c), residual(b, c)
        if a.std() > 1e-9 and b.std() > 1e-9:
            data.append((a / np.linalg.norm(a), b / np.linalg.norm(b), len(g) - 1))
    if not data:
        return {"rho": None, "p": None, "groups": 0}
    w = sum(d[2] for d in data)
    obs = sum(d[2] * (d[0] @ d[1]) for d in data) / w
    null = [sum(k * (rng.permutation(a) @ b) for a, b, k in data) / w for _ in range(n)]
    return {"rho": float(obs), "p": float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n + 1)), "groups": len(data),
            "per_group": [float(a @ b) for a, b, _ in data]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing", action="store_true")
    out = RESULTS / ("m12_existing" if ap.parse_args().existing else "m13_main")
    label = EXISTING if out.name == "m12_existing" else COND
    S = table(out)
    by = {}
    for k, s in S.items():
        by.setdefault(label[k.split("/")[0]], []).append({**s, "seed": k})
    res, lines = {}, ["", "| condition | seeds | form spots | **form and keep 16 T** | keep 64 T | flatness 8 %, median | retention 16 T, forming only | drift per T, forming only |",
                      "|---|---|---|---|---|---|---|---|"]
    for c, g in by.items():
        f = [r for r in g if r["forms"]]
        cell = lambda k: f"{np.median([r[k] for r in f]):.3g} ({min(r[k] for r in f):.3g}-{max(r[k] for r in f):.3g})" if f else "–"  # noqa: E731
        lines.append(f"| {c} | {len(g)} | {len(f)} | **{sum(r['keeps16'] for r in g)}** | {sum(r['keeps64'] for r in g)} | "
                     f"{np.median([r['flat0.08'] for r in g]):.2f} | {cell('retention16')} | {cell('drift')} |")
    evolved = [r for c, g in by.items() if "backprop" not in c for r in g if r["forms"]]
    ceil = float(np.mean([r["retention16"] > 0.95 for r in evolved])) if evolved else None
    if out.name == "m12_existing":
        measure = "drift" if ceil > 0.8 else "retention16"
        res["ceiling"] = {"share_above_0.95": ceil, "n": len(evolved), "measure": measure}
    else:
        measure = load_json(RESULTS / "m12_existing" / "analysis.json")["ceiling"]["measure"]
    forming = [[r for r in g if r["forms"]] for g in by.values()]
    ev = [[r for r in g if r["forms"]] for c, g in by.items() if "backprop" not in c]
    bp = [[r for r in g if r["forms"]] for c, g in by.items() if "backprop" in c]
    score1 = lambda r: r["score"]["1"]  # noqa: E731
    for name, g in (("all methods", forming), ("evolution only", ev), ("backprop only", bp)):
        for m in dict.fromkeys((measure, "retention16", "drift")):
            res[f"within, {name}, flatness 8 % vs {m}"] = within(g, "flat0.08", m)
            res[f"within, {name}, flatness 8 % vs {m}, score at 1 T partialled out"] = within(g, "flat0.08", m, score1)
        for c in ("bimodality", "clamped", "weight_rms"):
            res[f"within, {name}, {c} vs {measure}"] = within(g, c, measure)
    pooled = [r for g in forming for r in g]
    res[f"pooled (not evidence by itself), flatness 8 % vs {measure}"] = within([pooled], "flat0.08", measure)
    D = by.get("D backprop")
    if D:
        for c, g in by.items():
            if c == "D backprop":
                continue
            a, b = sum(r["keeps16"] for r in g), sum(r["keeps16"] for r in D)
            res[f"{c} vs D"] = {"keeps": [a, len(g)], "keeps_D": [b, len(D)], "fisher_p": float(fisher_exact([[a, len(g) - a], [b, len(D) - b]])[1]),
                                "flatter_p_one_sided_all_seeds": one_sided_p([r["flat0.08"] for r in g], [r["flat0.08"] for r in D])}
            gf, df = ([r["flat0.08"] for r in h if r["forms"]] for h in (g, D))
            res[f"{c} vs D"]["flatter_p_one_sided_forming"] = one_sided_p(gf, df) if gf and df else None
            res[f"{c} vs D"]["median_flatness_forming"] = [float(np.median(v)) if v else None for v in (gf, df)]
        F, E = res.get("F backprop + 8 % weight noise vs D"), res.get("E backprop + pool vs D")
        if F:
            rate = lambda k: k[0] / k[1]  # noqa: E731
            pf = F["flatter_p_one_sided_forming"]
            flat_ok, more = pf is not None and pf < 0.05, rate(F["keeps"]) > rate(F["keeps_D"])
            w = res[f"within, all methods, flatness 8 % vs {measure}"]
            rel = w["p"] is not None and w["p"] < 0.05 and (w["rho"] < 0 if measure == "drift" else w["rho"] > 0)
            e_wins = E and E["fisher_p"] < 0.05 and rate(E["keeps"]) > rate(E["keeps_D"])
            res["H1"] = ("supported" if flat_ok and more and F["fisher_p"] < 0.05 and rel else
                         "not supported" if (flat_ok and not more) or (e_wins and not more) else "undecided")
            res["H1 parts"] = {"F flatter than D": flat_ok, "F keeps more often": more, "significant": F["fisher_p"] < 0.05, "within-method relation": rel}
    for c, g in by.items():
        f = [r["retention16"] for r in g if r["forms"]]
        if len(f) > 1:
            res[f"retention CI, forming, {c}"] = bootstrap_ci(f)
    save_json(res, out / "analysis.json", digits=4)
    lines += [""] + [f"- {k}: {v}" for k, v in load_json(out / "analysis.json").items()]
    with open(out / "table.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
