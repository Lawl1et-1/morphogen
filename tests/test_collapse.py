import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from m15_collapse import describe, high_share, stays  # noqa: E402


def test_high_share_separates_checkerboard_from_smooth():
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    assert high_share(((x + y) % 2).float()) > 0.99
    assert high_share(torch.sin(2 * torch.pi * x / 16)) < 0.01


def test_stays_needs_the_rest_of_the_run():
    assert stays([0, 1, 0, 1, 1], 0) == 3
    assert stays([1, 1, 0], 0) is None


def test_describe_finds_onset_and_first_channel():
    rng = np.random.default_rng(0)
    n = 128
    t = (np.arange(n) + 1) / 8
    d = {k: rng.normal(0, 0.02, (n, 16, 3)) for k in ("mean", "sd")}
    d["mean"][:, :, 1] += np.clip(t - 3, 0, None)[:, None]
    d["mean"][:, :, 0] += np.clip(t - 6, 0, None)[:, None]
    d["score"] = np.where(t < 8, 0.6, 0.1)[:, None] * np.ones((1, 16))
    d["high"] = np.full((n, 16, 3), 0.02)
    d["right"], d["clamped"] = d["score"] * 0, d["high"] * 0
    r = describe(d)
    assert r["onset"] == 8.0
    assert r["drift_start"][1] < r["drift_start"][0] and r["drift_start"][2] is None
    assert r["checkerboard_from"] == [None] * 3
