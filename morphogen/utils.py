"""Small shared helpers: device, seeding, config loading, json io."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def get_device(prefer: str | None = None) -> torch.device:
    """`prefer` may be 'cpu', 'cuda' or None (auto). Env MORPHOGEN_DEVICE overrides."""
    prefer = os.environ.get("MORPHOGEN_DEVICE", prefer)
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True  # picks among deterministic algorithms only


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a YAML config. A config may `inherit: other.yaml` (relative path)."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(path.parent / parent)
        cfg = deep_update(base, cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_by_path(cfg: dict, dotted: str, value) -> dict:
    """set_by_path(cfg, 'nca.channels', 16) -> new dict."""
    keys = dotted.split(".")
    upd: dict = {}
    cur = upd
    for k in keys[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value
    return deep_update(cfg, upd)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _round(obj, digits: int):
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    return obj


def save_json(obj, path: str | Path, compact: bool = False, digits: int | None = None) -> None:
    """Write JSON (UTF-8). compact=True: no indentation (for long per-generation logs);
    digits: round floats to this many decimals."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = json.loads(json.dumps(obj, default=_default))
    if digits is not None:
        obj = _round(obj, digits)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=None if compact else 2, separators=(",", ":") if compact else None)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)


def update_json(path: str | Path, entries: dict, order=(), **kw) -> dict:
    """Merge `entries` into a JSON dict on disk and return the merged dict. A lock file makes
    this safe when one process per target writes to the same file. `order`: keys to put first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    for _ in range(600):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except (FileExistsError, PermissionError):  # Windows: PermissionError while it is being deleted
            time.sleep(0.05)
    else:
        raise TimeoutError(f"{lock} is still there; delete it if no other run is active")
    try:
        data = load_json(path) if path.exists() else {}
        data.update(entries)
        data = {**{k: data[k] for k in order if k in data}, **data}
        save_json(data, path, **kw)
        return load_json(path)
    finally:
        os.remove(lock)
