"""Evolve NCA rules for one target over several seeds.

    python experiments/evolve.py --config configs/spots.yaml
    python experiments/evolve.py --config configs/spots.yaml --seeds 0 1 --set evo.generations=50
    python experiments/evolve.py --config configs/spots.yaml --name spots_c16 --set nca.channels=16

Finished seeds are skipped (delete results/runs/<name>/seed<k>/summary.json or pass --force).
"""
from __future__ import annotations

import argparse

import yaml

from morphogen.runs import aggregate, run_one
from morphogen.utils import load_config, set_by_path


def parse_overrides(cfg, sets):
    for s in sets or []:
        k, v = s.split("=", 1)
        cfg = set_by_path(cfg, k, yaml.safe_load(v))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--name")
    ap.add_argument("--set", nargs="*", help="dotted overrides, e.g. evo.popsize=64")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = parse_overrides(load_config(args.config), args.set)
    if args.name:
        cfg["name"] = args.name
    seeds = args.seeds if args.seeds else cfg["seeds"]
    for s in seeds:
        run_one(cfg, s, force=args.force)
    agg = aggregate(cfg, cfg["seeds"] if not args.seeds else seeds)
    if agg:
        print(f"{cfg['name']}: test fitness {agg['test_fitness_mean']:.3f} ± "
              f"{agg['test_fitness_std']:.3f} over {agg['n_seeds']} seeds")


if __name__ == "__main__":
    main()
