import math

import numpy as np
import torch

from morphogen import fitness as F


def _stripes(L=64, wl=8.0, angle=0.0):
    y, x = torch.meshgrid(torch.arange(L).float(), torch.arange(L).float(), indexing="ij")
    k = 2 * math.pi / wl
    phase = k * (x * math.cos(angle) + y * math.sin(angle))
    return (0.5 + 0.5 * torch.sin(phase))[None]


def _spots(L=64, wl=8, r=2):
    img = torch.zeros(1, L, L)
    y, x = torch.meshgrid(torch.arange(L), torch.arange(L), indexing="ij")
    for cy in range(wl // 2, L, wl):
        for cx in range(wl // 2, L, wl):
            img[0][((y - cy) ** 2 + (x - cx) ** 2) <= r * r] = 1.0
    return img


def test_dominant_wavelength_of_sine():
    x = _stripes(64, 8.0)
    assert abs(F.dominant_wavelength(x).item() - 8.0) < 0.3
    x = _stripes(64, 16.0)
    assert abs(F.dominant_wavelength(x).item() - 16.0) < 0.6


def test_spectral_band_score_peaks_at_target():
    x = _stripes(64, 8.0)
    on = F.spectral_band_score(x, 8.0).item()
    off = F.spectral_band_score(x, 20.0).item()
    assert on > 0.9 and off < 0.1


def test_anisotropy_stripes_vs_spots():
    assert F.orientation_anisotropy(_stripes(64, 8.0)).item() > 0.95
    assert F.orientation_anisotropy(_stripes(64, 8.0, angle=math.pi / 2)).item() > 0.95
    assert F.orientation_anisotropy(_spots()).item() < 0.1


def test_euler_number_counts_spots_and_holes():
    spots = _spots(64, 8, 2) > 0.5
    assert F.euler_number(spots).item() == 64  # 8x8 isolated disks
    # inverted: one connected background with 64 holes on a torus -> chi = -64 (+0 torus)
    assert F.euler_number(~spots).item() == -64
    # parallel stripes wrapping around the torus have chi = 0
    stripes = _stripes(64, 8.0) > 0.5
    assert F.euler_number(stripes).item() == 0


def test_periodic_components_merge_across_edges():
    b = np.zeros((16, 16), bool)
    b[0:3, 5] = True
    b[14:16, 5] = True  # wraps vertically onto the first one
    b[8, 0] = True
    b[8, 15] = True  # wraps horizontally
    _, n = F.periodic_components(b)
    assert n == 2


def test_pattern_scores_rank_synthetic_patterns():
    spots = _spots(64, 8, 2)
    stripes = _stripes(64, 8.0)
    s_sp = F.pattern_score(spots, "spots", 8.0)[0].item()
    s_st = F.pattern_score(stripes, "stripes", 8.0)[0].item()
    assert s_sp > F.pattern_score(spots, "stripes", 8.0)[0].item()
    assert s_st > F.pattern_score(stripes, "spots", 8.0)[0].item()
    # a uniform image scores 0 (contrast gate)
    flat = torch.full((1, 64, 64), 0.5)
    assert F.pattern_score(flat, "spots", 8.0)[0].item() < 1e-6


def test_flag_score():
    W = 48
    lab = torch.zeros(2, 16, W, dtype=torch.long)
    lab[0, :, 16:32] = 1
    lab[0, :, 32:] = 2
    lab[1] = torch.randint(0, 3, (16, W))
    sc, t = F.flag_score(lab)
    assert sc[0] > 0.99 and t["n_segments"][0] == 3
    assert sc[1] < 0.75


def test_stability_and_combine():
    x = torch.rand(3, 32, 32)
    assert torch.allclose(F.stability_factor(x, x), torch.ones(3))
    out = F.combine(torch.ones(3), torch.ones(3), torch.ones(3), torch.tensor([1.0, 0.0, 1.0]))
    assert out.tolist() == [1.0, 0.0, 1.0]


def test_flag_v2_rejects_noise_and_rewards_bands():
    from morphogen.fitness import flag_score
    H, W = 32, 64
    x = torch.arange(W)
    perfect = ((x * 3) // W).clamp(max=2).expand(H, W)[None]
    g = torch.Generator().manual_seed(0)
    noise = torch.randint(0, 2, (1, H, W), generator=g) * 2
    uniform = torch.zeros(1, H, W, dtype=torch.long)
    two = (x >= W // 2).long().expand(H, W)[None]
    s = {k: float(flag_score(v)[0]) for k, v in
         dict(perfect=perfect, noise=noise, uniform=uniform, two=two).items()}
    assert s["perfect"] > 0.99
    assert s["noise"] < 0.1 and s["uniform"] < 0.1
    assert max(s["noise"], s["uniform"]) < s["two"] < s["perfect"]


def test_labyrinth_iso_gate_penalises_stripes():
    from morphogen.fitness import pattern_score
    n = 64
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    stripes = (0.5 + 0.5 * torch.sin(2 * math.pi * xx / 11.5))[None].float()
    _, t = pattern_score(stripes, "labyrinth", 11.5)
    assert float(t["iso_gate"]) < 0.1
