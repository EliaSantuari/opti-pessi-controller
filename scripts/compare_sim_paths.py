#!/usr/bin/env python3
"""Paths of several sim_animate.py runs in one figure, the same as 6_paths of analyze_tests.py (same code: paths_plot.py).

  1. one run per formulation, change obstacles.formulation in config.yaml between them:
       sim_animate.py --goal 1.0 0.2 --record ~/colcon_ws/tests/sim_paths/S4/support.json
       sim_animate.py --goal 1.0 0.2 --record ~/colcon_ws/tests/sim_paths/S4/robust.json --no-anim
  2. compare_sim_paths.py ~/colcon_ws/tests/sim_paths/S4/*.json [--out ~/colcon_ws/tests/sim_paths/S4]
       -> <out>/6_paths.png and .pdf (default out: folder of the first file)

Colour = note of the run (default the formulation), one panel per obstacle speed, end marker = outcome
(o goal reached, X not reached), star = goal. Also prints time to goal, minimum distance and solve time of each run.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from paths_plot import plot_paths  # noqa: E402


def load(path):
    d = json.load(open(path))
    p = {k: np.array(d["path"][k], float) for k in ("t", "x", "y")}
    obs = np.array(d["obs"][0], float) if d["obs"] else np.zeros((0, 3))
    return dict(row=dict(speed=d["obstacle_speed"], outcome=d["outcome"], note=d["note"]),
                path=p, obs=obs, goal=tuple(d["goal"]), result=d["result"], file=os.path.basename(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help=".json files of sim_animate.py --record")
    ap.add_argument("--out", default=None, help="output folder (default: folder of the first file)")
    args = ap.parse_args()

    series = [load(f) for f in args.runs]
    out = os.path.abspath(os.path.expanduser(args.out or os.path.dirname(os.path.abspath(args.runs[0]))))
    os.makedirs(out, exist_ok=True)
    plot_paths(series, os.path.join(out, "6_paths.png"))

    print(f"{'run':24s} {'note':12s} {'v obs':>6s} {'outcome':8s} {'time [s]':>9s} {'min dist [m]':>13s} "
          f"{'solve mean/p95 [ms]':>20s} {'fails':>6s}")
    for s in series:
        r = s["result"]
        t = f"{r['time']:.2f}" if r["reached"] else "-"
        print(f"{s['file']:24s} {s['row']['note']:12s} {s['row']['speed']:6.2f} {s['row']['outcome']:8s} {t:>9s} "
              f"{r['min_clear']:+13.3f} {r['solve_mean_ms']:>11.1f} / {r['solve_p95_ms']:<6.1f} {r['fails']:>6d}"
              f"{'  COLLISION' if r['collided'] else ''}")
    print(f"\nfigure: {os.path.join(out, '6_paths.png')} (+ .pdf)")


if __name__ == "__main__":
    main()
