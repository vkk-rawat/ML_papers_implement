"""Run every experiment of the paper's evaluation (scaled to this machine), one at a time.

    uv run python experiments/run_all.py                            # the small run the README reports
    uv run python experiments/run_all.py --preset quick             # smoke test
    uv run python experiments/run_all.py --preset standard          # bigger models, up to 4 processes
    uv run python experiments/run_all.py --only fig6,fig7_8         # a subset
    uv run python experiments/run_all.py --plot-only                # re-draw from saved JSON

Every experiment module ``experiments/exp_*.py`` implements the same interface:

    NAME: str                                   # results file stem, e.g. "fig6_latency_breakdown"
    KEY: str                                    # its section in presets.py, e.g. "fig6"
    def run(preset: str, out_dir: Path) -> dict # run, save out_dir/NAME.json, return the data
    def plot(data: dict, out_dir: Path) -> list # write PNG figure(s), return their paths

Experiments must run one at a time on an otherwise idle machine: they measure time.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from miniddp.bench import load_json, save_json  # noqa: E402

# Order: the experiments that measure the time of a training step come first.  The last two use
# every core and heat up the processor, which would slow down whatever is measured right after.
MODULES = [
    ("fig2ab", "exp_allreduce_size"),
    ("fig6", "exp_latency_breakdown"),
    ("official", "exp_ours_vs_official"),
    ("fig7_8", "exp_bucket_size"),
    ("fig9_10", "exp_scalability"),
    ("fig12", "exp_round_robin"),
    ("fig2cd", "exp_backward_timeline"),
    ("fig11", "exp_convergence"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="small", choices=["quick", "small", "standard", "full"])
    ap.add_argument("--out", default=str(HERE.parent / "results"))
    ap.add_argument("--only", default="", help="comma-separated keys, e.g. fig6,fig7_8")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)
    only = {k.strip() for k in args.only.split(",") if k.strip()}
    timings = {}
    for key, module_name in MODULES:
        if only and key not in only:
            continue
        mod = importlib.import_module(module_name)
        t0 = time.perf_counter()
        if args.plot_only:
            path = out_dir / f"{mod.NAME}.json"
            if not path.exists():
                print(f"[skip] {key}: {path.name} not found")
                continue
            data = load_json(path)
        else:
            print(f"[run ] {key} ({module_name}) preset={args.preset}", flush=True)
            data = mod.run(args.preset, out_dir)
        figures = mod.plot(data, out_dir)
        timings[key] = round(time.perf_counter() - t0, 1)
        print(f"[done] {key} in {timings[key]:.0f}s -> {', '.join(Path(f).name for f in figures)}", flush=True)
    if not args.plot_only:
        save_json(out_dir / f"_timings_{args.preset}.json", timings)
    print(f"total {sum(timings.values()):.0f}s")


if __name__ == "__main__":
    main()
