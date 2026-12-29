import numpy as np
import torch

from morphogen.fitness import dominant_wavelength, orientation_anisotropy
from morphogen.regularity import null_patterns, peak_power, spot_metrics, stripe_width_cv
from morphogen.stats import bootstrap_ci, holm, sd


def discs(L=60, step=12, r=3.5, shift=(0, 0), squeeze=1.0):
    y, x = np.mgrid[:L, :L]
    dy = (y - shift[0] + step / 2) % step - step / 2
    dx = (x - shift[1] + step / 2) % step - step / 2
    return (dy / squeeze) ** 2 + dx ** 2 <= r ** 2


def test_regular_spots_have_zero_variation_wherever_they_sit():
    for shift in ((6, 6), (0, 0), (0, 5)):  # (0, 0) puts spots across both edges
        m = spot_metrics(discs(shift=shift))
        assert m["area_cv"] < 1e-9 and m["nn_cv"] < 1e-6
        assert abs(m["aspect"] - 1) < 1e-6


def test_spot_metrics_do_not_depend_on_a_periodic_shift():
    b = null_patterns(1, 64, 0.2, 0.25, seed=3)[0].numpy() > 0.5
    a, c = spot_metrics(b), spot_metrics(np.roll(b, (17, 40), (0, 1)))
    assert all(abs(a[k] - c[k]) < 1e-6 for k in a)


def test_long_and_uneven_spots_are_detected():
    assert spot_metrics(discs(r=2.5, squeeze=2.0))["aspect"] > 1.6
    b = discs(shift=(6, 6))
    b[:12, :12] = False
    b[5:7, 5:7] = True  # one small spot
    assert spot_metrics(b)["area_cv"] > 0.1


def test_stripe_width_cv():
    x = np.arange(60)
    even = np.tile(x % 12 < 5, (60, 1))
    uneven = np.tile((x % 12 < 5) & ~((x >= 12) & (x < 14)), (60, 1))
    assert stripe_width_cv(even) < 1e-9
    assert stripe_width_cv(np.roll(even, 3, 1)) < 1e-9
    assert stripe_width_cv(uneven) > 0.1


def test_null_has_the_requested_fill_wavelength_and_orientation():
    iso = null_patterns(16, 96, 0.1, 0.3, seed=0)
    ori = null_patterns(16, 96, 0.1, 0.5, angle_sd=0.25, seed=0)
    assert abs(float(iso.mean()) - 0.3) < 0.01
    assert abs(float(dominant_wavelength(iso).mean()) - 11.5) < 1
    assert orientation_anisotropy(iso, 11.5).mean() < 0.4 < 0.7 < orientation_anisotropy(ori, 11.5).mean()


def test_peak_power_of_a_sine_is_one():
    x = torch.sin(2 * torch.pi * 8 * torch.arange(96) / 96).expand(1, 96, 96)
    assert abs(float(peak_power(x)) - 1) < 1e-4


def test_statistics():
    assert abs(sd([1, 2, 3]) - 1) < 1e-12
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([h["a"], h["b"], h["c"]], [0.03, 0.06, 0.06])
    lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert 1 <= lo < 3 < hi <= 5
