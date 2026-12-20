"""Plotting / GIF helpers (matplotlib + imageio, no display needed)."""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CMAP = "magma"
FLAG_COLORS = np.array([[0.13, 0.27, 0.62], [0.95, 0.95, 0.95], [0.80, 0.13, 0.17]])


def to_rgb(img, cmap: str = CMAP) -> np.ndarray:
    """(H,W) float in [0,1] -> (H,W,3) uint8."""
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    rgba = plt.get_cmap(cmap)(np.clip(img, 0, 1))
    return (rgba[..., :3] * 255).astype(np.uint8)


def labels_to_rgb(lab) -> np.ndarray:
    if isinstance(lab, torch.Tensor):
        lab = lab.detach().cpu().numpy()
    return (FLAG_COLORS[lab] * 255).astype(np.uint8)


def upscale(rgb: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(rgb, k, 0), k, 1)


def hstack_frames(frames: list[np.ndarray], gap: int = 4) -> np.ndarray:
    h = max(f.shape[0] for f in frames)
    parts = []
    for i, f in enumerate(frames):
        if f.shape[0] < h:
            pad = np.full((h - f.shape[0], f.shape[1], 3), 255, np.uint8)
            f = np.concatenate([f, pad], 0)
        parts.append(f)
        if i < len(frames) - 1:
            parts.append(np.full((h, gap, 3), 255, np.uint8))
    return np.concatenate(parts, 1)


def save_gif(frames: list[np.ndarray], path, fps: int = 12, hold_last: int = 8,
             ncolors: int = 32) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(f, dtype=np.uint8) for f in frames] + [np.asarray(frames[-1], dtype=np.uint8)] * hold_last
    # one shared 32-colour palette + frame-difference optimisation: ~4x smaller files than
    # imageio's default per-frame 256-colour palettes, visually identical for these maps
    from PIL import Image
    step = max(1, len(frames) // 8)
    sample = np.concatenate([f[::4, ::4] for f in frames[::step]], 0)
    pal = Image.fromarray(sample).quantize(colors=ncolors, method=Image.Quantize.MEDIANCUT)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0,
                optimize=True)


def montage(images, titles=None, ncols: int = 4, cmap: str = CMAP, path=None,
            figsize_per=2.2, suptitle: str | None = None):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * figsize_per, nrows * figsize_per + 0.3))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            im = images[i]
            if isinstance(im, torch.Tensor):
                im = im.detach().cpu().numpy()
            if im.ndim == 2:
                ax.imshow(im, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(im, interpolation="nearest")
            if titles:
                ax.set_title(titles[i], fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def label_frame(rgb: np.ndarray, text: str) -> np.ndarray:
    """Add a white caption bar above an RGB frame (uses PIL's default bitmap font)."""
    from PIL import Image, ImageDraw

    h, w, _ = rgb.shape
    bar = 14
    out = Image.new("RGB", (w, h + bar), (255, 255, 255))
    out.paste(Image.fromarray(rgb), (0, bar))
    ImageDraw.Draw(out).text((3, 1), text, fill=(20, 20, 20))
    return np.asarray(out)
