import torch

from morphogen.nca import NCA, NCAConfig, make_filters


def test_filters_respond_like_derivatives():
    for size in (3, 5):
        k = make_filters(size)
        r = torch.arange(size).float() - size // 2
        X = r[None, :].expand(size, size)
        Y = r[:, None].expand(size, size)
        assert torch.isclose((k[1] * X).sum(), torch.tensor(1.0))  # d/dx x = 1
        assert torch.isclose((k[2] * Y).sum(), torch.tensor(1.0))
        assert torch.isclose((k[3] * (X ** 2 + Y ** 2)).sum(), torch.tensor(4.0))
        assert abs(k[1].sum()) < 1e-6 and abs(k[3].sum()) < 1e-6  # zero on constants


def test_zero_weights_do_nothing():
    nca = NCA(NCAConfig())
    s0 = nca.init_state(2, 3, 16)
    s, _ = nca.rollout(torch.zeros(2, nca.n_params), s0, 5)
    assert torch.allclose(s, s0)


def test_fire_rate_zero_freezes_and_clamp_holds():
    nca = NCA(NCAConfig(fire_rate=1.0, bound=2.0))
    th = 3.0 * torch.randn(1, nca.n_params)
    s0 = nca.init_state(1, 2, 16)
    assert torch.allclose(nca.step(s0, th, fire_rate=0.0), s0)
    s, _ = nca.rollout(th, s0, 20)
    assert s.abs().max() <= 2.0 + 1e-6


def test_population_batching_matches_individual_runs():
    nca = NCA(NCAConfig(fire_rate=1.0))
    th = 0.3 * torch.randn(3, nca.n_params, generator=torch.Generator().manual_seed(0))
    s0 = nca.init_state(3, 2, 12, generator=torch.Generator().manual_seed(1))
    # One step at a time from the same state: with these large random weights a 1e-7 rounding difference
    # grows about 10,000-fold in 10 steps, so whole rollouts differ between CPUs.
    s = s0
    for _ in range(10):
        s_all, _ = nca.rollout(th, s, 1)
        for i in range(3):
            s_i, _ = nca.rollout(th[i:i + 1], s[i:i + 1], 1)
            assert torch.allclose(s_all[i:i + 1], s_i, atol=1e-5)
        s = s_all


def test_update_is_translation_equivariant_on_torus():
    nca = NCA(NCAConfig(fire_rate=1.0))
    th = 0.3 * torch.randn(1, nca.n_params)
    s0 = nca.init_state(1, 1, 16, generator=torch.Generator().manual_seed(2))
    a, _ = nca.rollout(th, s0, 5)
    b, _ = nca.rollout(th, torch.roll(s0, (3, 5), (-2, -1)), 5)
    assert torch.allclose(torch.roll(a, (3, 5), (-2, -1)), b, atol=1e-5)


def test_locality_information_moves_at_most_one_cell_per_step():
    nca = NCA(NCAConfig(fire_rate=1.0, init_noise=0.0))
    th = 0.5 * torch.randn(1, nca.n_params)
    s0 = torch.zeros(1, 1, 8, 21, 21)
    s1 = s0.clone()
    s1[..., 10, 10] = 1.0
    a, _ = nca.rollout(th, s0, 3)
    b, _ = nca.rollout(th, s1, 3)
    diff = (a - b).abs().sum(2)[0, 0] > 1e-7
    ys, xs = torch.nonzero(diff, as_tuple=True)
    assert (ys - 10).abs().max() <= 3 and (xs - 10).abs().max() <= 3


def test_source_channel_and_cylinder_padding():
    cfg = NCAConfig(channels=6, padding="cylinder", source_channel=5, visible=[0, 1, 2])
    nca = NCA(cfg)
    s0 = nca.init_state(2, 1, 8, 12)
    assert (s0[:, :, 5, :, 0] == 1).all() and (s0[:, :, 5, :, 1:] == 0).all()
    s, _ = nca.rollout(0.3 * torch.randn(2, nca.n_params), s0, 4)
    assert (s[:, :, 5, :, 0] == 1).all() and (s[:, :, 5, :, 1:] == 0).all()
    assert nca.labels(s).shape == (2, 1, 8, 12)


def test_fast_conv_path_matches_explicit_perception_mlp():
    for size, pad in ((3, "circular"), (5, "circular"), (3, "cylinder")):
        nca = NCA(NCAConfig(neighbourhood=size, padding=pad))
        th = 0.3 * torch.randn(2, nca.n_params, generator=torch.Generator().manual_seed(3))
        s = nca.init_state(2, 2, 10, 12, generator=torch.Generator().manual_seed(4), shared=False)
        fast = nca.update(s, th)
        for i in range(2):
            p = nca.perceive(s[i]).permute(0, 2, 3, 1)  # (B, H, W, F)
            ref = nca.mlp(p, th[i:i + 1]).permute(0, 3, 1, 2)
            assert torch.allclose(fast[i], ref, atol=1e-5), (size, pad)
