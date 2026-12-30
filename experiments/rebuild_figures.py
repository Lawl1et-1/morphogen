"""Rebuild the figures of the README and docs from the saved measurements and saved rules, without training anything.

    python experiments/rebuild_figures.py                 # writes to results/rebuilt/
    python experiments/rebuild_figures.py --only main budget

Nothing under results/ is overwritten except results/rebuilt/. Curves, bars and tables come from saved
JSON files. Pictures of patterns are drawn by running the saved rules again.
The CPU and the GPU draw different random numbers, so these pictures start from other noise on another device.
"""
import argparse
import importlib
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from morphogen.utils import RESULTS, get_device, load_json, seed_everything  # noqa: E402

ROOT = RESULTS / "rebuilt"


def mod(name, out, **attrs):
    m = importlib.import_module(name)
    m.OUT = ROOT / out
    m.OUT.mkdir(parents=True, exist_ok=True)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def saved_aggregate(cfg, seeds, **_):
    """The stored aggregate of a run: the original function would write into results/runs/."""
    f = RESULTS / "runs" / cfg["name"] / "aggregate.json"
    return load_json(f) if f.exists() else None


def main_figure():
    mod("m13_figure", "m13_main").main()


def compare():
    for d in ("m5_compare", "m5_compare_b600", "m5_compare_flag_v3"):
        mod("m5_compare", d).make_tables(load_json(RESULTS / d / "results.json"))


def interpret():
    for d in ("m6_interpret", "m6_interpret_b600"):
        mod("m6_interpret", d).plots(load_json(RESULTS / d / "results.json"))


def ablations():
    mod("m7_ablations", "m7_ablations", aggregate=saved_aggregate).table()


def overview():
    for suffix in ("", "_b600"):
        m = mod("m8_figures", "figures", SUFFIX=suffix)
        m.hero(get_device())
        m.fitness_curves()
        if suffix:
            m.before_after(get_device())


def before_after():
    mod("m9_before_after", "m9_before_after").figure(load_json(RESULTS / "m9_before_after" / "results.json"),
                                                     load_json(RESULTS / "m9_fair_baseline" / "results.json"))


def budget():
    mod("m9_budget", "m9_budget").budget_curves(["spots", "stripes", "labyrinth"])


def long_run():
    mod("m10_long_run", "m10_long_run").main()


def regrowth():
    mod("m11_regrowth", "m11_regrowth").main()


def gallery():
    mod("m1_baselines", "m1_baselines", RESULTS=ROOT).main()


STEPS = {"main": main_figure, "compare": compare, "interpret": interpret, "ablations": ablations,
         "overview": overview, "before_after": before_after, "budget": budget, "long_run": long_run,
         "regrowth": regrowth, "gallery": gallery}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STEPS), default=list(STEPS))
    ap.add_argument("--clean", action="store_true", help="empty results/rebuilt/ first")
    a = ap.parse_args()
    sys.argv = sys.argv[:1]  # some steps read the command line themselves
    if a.clean and ROOT.exists():
        shutil.rmtree(ROOT)
    failed = []
    for name in a.only:
        t = time.time()
        seed_everything(0)
        try:
            STEPS[name]()
            print(f"{name}: done in {time.time() - t:.0f} s", flush=True)
        except (Exception, SystemExit):
            traceback.print_exc()
            failed.append(name)
    print("written to", ROOT, "" if not failed else f"FAILED: {failed}")
    sys.exit(bool(failed))
