import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from m13_analyse import one_sided_p, within  # noqa: E402


def test_a_difference_between_groups_is_not_a_relation_within_them():
    pooled, inside = [], []
    for s in range(100):
        rng = np.random.default_rng(s)
        g = [[{"x": m + rng.normal(), "y": m + rng.normal()} for _ in range(8)] for m in (0, 50)]
        pooled.append(within([g[0] + g[1]], "x", "y", n=300)["p"] < 0.05)
        inside.append(within(g, "x", "y", n=300)["p"] < 0.05)
    assert np.mean(pooled) > 0.9    # pooled: a strong, misleading correlation
    assert np.mean(inside) <= 0.12  # within: about 5 % false positives


def test_a_relation_within_groups_is_found_and_a_control_removes_it():
    g = [[{"x": i + 100 * m, "y": 2 * i - 100 * m} for i in range(6)] for m in range(3)]
    assert within(g, "x", "y")["rho"] > 0.99 and within(g, "x", "y")["p"] < 0.01
    assert within(g, "x", "y", control=lambda r: r["x"])["groups"] == 0


def test_exact_permutation_p():
    assert abs(one_sided_p([4, 5, 6], [1, 2, 3]) - 1 / 20) < 1e-12
