"""Neural cellular automaton, batched over a population of rule parameters.

Each cell holds C channels and sees only its k x k neighbourhood (k = 3 by default)
through fixed filters: identity, d/dx (Sobel), d/dy (Sobel), Laplacian. A small MLP,
shared by all cells of a grid, maps the perception vector to a state increment:

    p  = [s, Kx*s, Ky*s, L*s]               (per channel)
    ds = W2^T tanh(W1^T p + b1)             (no output bias: zero weights -> ds = 0)
    s <- clamp(s + dt * m * ds, -B, B)      (m ~ Bernoulli(fire_rate) per cell and step)

Implementation: perception is linear, so W1^T p is a k x k convolution whose kernel is
sum_f W1[c*nf+f, :] * filter_f. All individuals are simulated at once with grouped
convolutions (groups = population size); internal layout is (batch, P*C, H, W).

Feature ordering of the explicit perception vector (used by the analysis code):
index `c * n_filters + f` for channel c and filter f (filters in FILTER_NAMES order).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as Fnn

FILTER_NAMES = ("id", "dx", "dy", "lap")


def make_filters(size: int = 3) -> torch.Tensor:
    """Return (4, size, size) kernels: identity, d/dx, d/dy, Laplacian (cross-correlation
    convention, x = last axis, y = second-to-last axis).

    size=3: Sobel/8 and the 9-point isotropic Laplacian.
    size=5: binomial-smoothed derivatives and a Gaussian-ring Laplacian, scaled to agree with
    the 3x3 versions on a linear ramp (d/dx x = 1) and a bowl (lap(x^2 + y^2) = 4)."""
    if size == 3:
        ident = torch.zeros(3, 3)
        ident[1, 1] = 1
        sx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
        lap = torch.tensor([[0.25, 0.5, 0.25], [0.5, -3.0, 0.5], [0.25, 0.5, 0.25]])
    elif size == 5:
        ident = torch.zeros(5, 5)
        ident[2, 2] = 1
        smooth = torch.tensor([1.0, 4, 6, 4, 1]) / 16
        deriv = torch.tensor([-1.0, -2, 0, 2, 1])
        r = torch.arange(5.0) - 2
        X = r[None, :].expand(5, 5)
        Y = r[:, None].expand(5, 5)
        sx = torch.outer(smooth, deriv)
        sx = sx / (sx * X).sum()
        lap = torch.exp(-(X ** 2 + Y ** 2) / 2.0)
        lap[2, 2] = 0
        lap = lap / lap.sum()
        lap[2, 2] = -1
        lap = lap * 4.0 / (lap * (X ** 2 + Y ** 2)).sum()
    else:
        raise ValueError("neighbourhood size must be 3 or 5")
    sy = sx.t().clone()
    return torch.stack([ident, sx, sy, lap])


@dataclass
class NCAConfig:
    channels: int = 8
    hidden: int = 16
    neighbourhood: int = 3
    fire_rate: float = 0.5          # 1.0 = deterministic synchronous update
    dt: float = 1.0
    bound: float = 5.0              # state clamp (numerical safety; saturation is penalised)
    padding: str = "circular"       # 'circular' (torus) or 'cylinder' (periodic in y, zero in x)
    source_channel: int | None = None  # fixed channel = 1 on the left column (French flag)
    visible: list[int] = field(default_factory=lambda: [0])
    init_noise: float = 0.1         # std of the random initial state
    kind: str = "full"              # 'full'; 'nosobel' = identity + Laplacian inputs only (M14)

    @classmethod
    def from_dict(cls, d: dict | None) -> "NCAConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


class NCA:
    def __init__(self, cfg: NCAConfig, device="cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        C = cfg.channels
        self.filters = make_filters(cfg.neighbourhood).to(self.device)  # (nf, k, k)
        if cfg.kind == "nosobel":
            self.filters = self.filters[[0, 3]]
        self.n_filters = self.filters.shape[0]
        self.n_features = C * self.n_filters
        self.shapes = {
            "W1": (self.n_features, cfg.hidden),
            "b1": (cfg.hidden,),
            "W2": (cfg.hidden, C),
        }
        self.n_params = int(sum(np.prod(s) for s in self.shapes.values()))

    # ---------------------------------------------------------------- params
    def unpack(self, theta) -> dict[str, torch.Tensor]:
        """theta (P, n_params) -> dict of (P, *shape) tensors."""
        theta = torch.as_tensor(theta, dtype=torch.float32).to(self.device)
        if theta.ndim == 1:
            theta = theta[None]
        out, i = {}, 0
        for k, s in self.shapes.items():
            n = int(np.prod(s))
            out[k] = theta[:, i:i + n].reshape(theta.shape[0], *s)
            i += n
        return out

    def init_params(self, P: int, generator: torch.Generator | None = None,
                    scale: float = 0.2) -> torch.Tensor:
        return scale * torch.randn(P, self.n_params, generator=generator, device=self.device)

    def prepare(self, theta) -> dict:
        """Fold the fixed filters into per-individual conv kernels."""
        w = self.unpack(theta)
        P = w["W1"].shape[0]
        C, Hd, nf = self.cfg.channels, self.cfg.hidden, self.n_filters
        W1 = w["W1"].reshape(P, C, nf, Hd)
        k1 = torch.einsum("pcfh,fij->phcij", W1, self.filters)  # (P, Hd, C, k, k)
        return {
            "P": P,
            "k1": k1.reshape(P * Hd, C, *self.filters.shape[-2:]).contiguous(),
            "b1": w["b1"].reshape(P * Hd).contiguous(),
            "k2": w["W2"].permute(0, 2, 1).reshape(P * C, Hd, 1, 1).contiguous(),
        }

    # ---------------------------------------------------------------- layout
    @staticmethod
    def to_internal(s: torch.Tensor) -> torch.Tensor:
        P, B, C, H, W = s.shape
        return s.permute(1, 0, 2, 3, 4).reshape(B, P * C, H, W).contiguous()

    def to_public(self, z: torch.Tensor, P: int) -> torch.Tensor:
        B, PC, H, W = z.shape
        return z.reshape(B, P, PC // P, H, W).permute(1, 0, 2, 3, 4).contiguous()

    def _pad(self, z: torch.Tensor) -> torch.Tensor:
        r = self.cfg.neighbourhood // 2
        if self.cfg.padding == "circular":
            return Fnn.pad(z, (r, r, r, r), mode="circular")
        if self.cfg.padding == "cylinder":
            z = Fnn.pad(z, (0, 0, r, r), mode="circular")
            return Fnn.pad(z, (r, r, 0, 0), mode="constant", value=0.0)
        raise ValueError(self.cfg.padding)

    # ---------------------------------------------------------------- dynamics
    def _increment(self, z: torch.Tensor, prep: dict) -> torch.Tensor:
        h = torch.tanh(Fnn.conv2d(self._pad(z), prep["k1"], prep["b1"], groups=prep["P"]))
        return Fnn.conv2d(h, prep["k2"], groups=prep["P"])

    def _source(self, z: torch.Tensor, P: int) -> torch.Tensor:
        c = self.cfg.source_channel
        if c is None:
            return z
        B, PC, H, W = z.shape
        v = z.view(B, P, PC // P, H, W)
        v[:, :, c] = 0.0
        v[:, :, c, :, 0] = 1.0
        return z

    def _step(self, z, prep, generator=None, fire_rate=None, noise_std=0.0):
        fr = self.cfg.fire_rate if fire_rate is None else fire_rate
        ds = self._increment(z, prep)
        B, PC, H, W = z.shape
        P = prep["P"]
        if fr < 1.0:
            m = torch.rand(B, P, 1, H, W, generator=generator, device=z.device) < fr
            ds = (ds.view(B, P, PC // P, H, W) * m).view(B, PC, H, W)
        z = z + self.cfg.dt * ds
        if noise_std > 0:
            z = z + noise_std * torch.randn(z.shape, generator=generator, device=z.device)
        z = z.clamp(-self.cfg.bound, self.cfg.bound)
        return self._source(z, P)

    @torch.no_grad()
    def rollout(self, theta, s0: torch.Tensor, steps: int, record: list[int] | None = None,
                generator: torch.Generator | None = None, noise_std: float = 0.0,
                fire_rate: float | None = None, prep: dict | None = None):
        """Run `steps` updates from s0 (P, B, C, H, W). Returns the final state and
        {t: state} for t in `record` (t = number of updates applied; 0 = s0).
        `noise_std` adds Gaussian noise to every channel after each update."""
        prep = prep or self.prepare(theta)
        P = prep["P"]
        assert s0.shape[0] == P, (s0.shape, P)
        z = self.to_internal(s0.to(self.device))
        rec = {}
        record = set(record or [])
        if 0 in record:
            rec[0] = s0.clone()
        for t in range(1, steps + 1):
            z = self._step(z, prep, generator, fire_rate, noise_std)
            if t in record:
                rec[t] = self.to_public(z, P)
        return self.to_public(z, P), rec

    @torch.no_grad()
    def step(self, s: torch.Tensor, theta, generator=None, fire_rate=None) -> torch.Tensor:
        prep = self.prepare(theta)
        z = self._step(self.to_internal(s), prep, generator, fire_rate)
        return self.to_public(z, prep["P"])

    @torch.no_grad()
    def update(self, s: torch.Tensor, theta) -> torch.Tensor:
        """Deterministic increment f(perception(s)) in public layout."""
        prep = self.prepare(theta)
        return self.to_public(self._increment(self.to_internal(s), prep), prep["P"])

    # ---------------------------------------------------------------- explicit path
    def perceive(self, s: torch.Tensor) -> torch.Tensor:
        """Explicit perception (N, C, H, W) -> (N, C*nf, H, W); for analysis/tests."""
        C = s.shape[1]
        kernel = self.filters.repeat(C, 1, 1).unsqueeze(1)
        return Fnn.conv2d(self._pad(s), kernel, groups=C)

    def mlp(self, p: torch.Tensor, theta) -> torch.Tensor:
        """Explicit MLP on perception vectors p (..., F) for ONE individual -> (..., C)."""
        w = self.unpack(theta)
        return torch.tanh(p @ w["W1"][0] + w["b1"][0]) @ w["W2"][0]

    # ---------------------------------------------------------------- init / readout
    def init_state(self, P: int, B: int, H: int, W: int | None = None,
                   generator: torch.Generator | None = None, shared: bool = True) -> torch.Tensor:
        """Small random initial states (P, B, C, H, W). If `shared`, all individuals get
        the same B initial conditions (common random numbers for fair ranking)."""
        W = W or H
        C = self.cfg.channels
        n = 1 if shared else P
        s = self.cfg.init_noise * torch.randn(n, B, C, H, W, generator=generator,
                                              device=self.device)
        s = s.expand(P, B, C, H, W).clone()
        if self.cfg.source_channel is not None:
            s[:, :, self.cfg.source_channel] = 0.0
            s[:, :, self.cfg.source_channel, :, 0] = 1.0
        return s

    def visible(self, s: torch.Tensor) -> torch.Tensor:
        """Pattern image(s) in [0, 1] from the first visible channel: (..., H, W)."""
        return s[..., self.cfg.visible[0], :, :].clamp(0, 1)

    def labels(self, s: torch.Tensor) -> torch.Tensor:
        """Argmax over the visible channels (French flag): (..., H, W) long."""
        return s[..., self.cfg.visible, :, :].argmax(-3)

    def class_probs(self, s: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
        """Soft cell identity: softmax over the visible channels / tau, (..., K, H, W).
        Used by the flag fitness so that small rule changes change the score."""
        return torch.softmax(s[..., self.cfg.visible, :, :] / tau, dim=-3)


class RDNCA(NCA):
    """Reaction-diffusion rule: ds = g(s) + D lap(s), g a small MLP, one diffusion constant per
    channel in (0, 0.5) (explicit stability limit of the 9-point Laplacian). Same clamp, random
    update mask and readout as NCA (M14)."""

    def __init__(self, cfg: NCAConfig, device="cpu"):
        super().__init__(cfg, device)
        C, Hd = cfg.channels, cfg.hidden
        self.shapes = {"W1": (C, Hd), "b1": (Hd,), "W2": (Hd, C), "D": (C,)}
        self.n_params = int(sum(np.prod(s) for s in self.shapes.values()))

    def prepare(self, theta) -> dict:
        w = self.unpack(theta)
        P, C, Hd = w["W1"].shape
        D = 0.5 * torch.sigmoid(5 * w["D"])
        return {"P": P, "k1": w["W1"].permute(0, 2, 1).reshape(P * Hd, C, 1, 1).contiguous(),
                "b1": w["b1"].reshape(P * Hd).contiguous(),
                "k2": w["W2"].permute(0, 2, 1).reshape(P * C, Hd, 1, 1).contiguous(),
                "lap": (D.reshape(P * C, 1, 1, 1) * self.filters[3]).contiguous()}

    def _increment(self, z, prep):
        h = torch.tanh(Fnn.conv2d(z, prep["k1"], prep["b1"], groups=prep["P"]))
        return Fnn.conv2d(h, prep["k2"], groups=prep["P"]) + Fnn.conv2d(self._pad(z), prep["lap"], groups=z.shape[1])

    def perceive(self, s):
        raise NotImplementedError("the explicit path exists only for the full rule")
