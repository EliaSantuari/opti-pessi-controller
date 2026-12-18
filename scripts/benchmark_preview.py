#!/usr/bin/env python3
"""Preview of the benchmark scenarios (no MPC): start, goal and the first T s of the obstacles of some runs.
The robot is replaced by a point walking straight to the goal at 1.1 m/s (only the ambushes look at it).

  ~/colcon_ws/tests/benchmark/preview/<scenario>_N<n>.png/.pdf   grid of runs 0..7
  ~/colcon_ws/tests/benchmark/preview/overview.png/.pdf          one run of every scenario, 4 obstacles

  cd ~/colcon_ws/src/legged_control/acados_legged_controller/scripts
  PYTHONPATH= ~/opti_pessi_acados/acados_env/bin/python benchmark_preview.py [--n-obs 1 6] [--runs 8] [--t 8]
"""
import argparse
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark_scenarios import SCENARIOS, V_CRUISE, sample_run  # noqa: E402
from sim_animate import Obstacle  # noqa: E402

OUT = os.path.expanduser("~/colcon_ws/tests/benchmark/preview")
DT = 0.02
OBS_COLORS = ["#d23c32", "#e08a1e", "#8e44ad", "#2a7ab9", "#13915e", "#b5651d"]


def rollout(rd, t_end):
    """Robot point (straight to the goal at V_CRUISE) and obstacle paths, triggers of the ambushes."""
    start, goal = np.array(rd["start"]), np.array(rd["goal"])
    obs = [Obstacle(i, 0.0, 0.0) for i in rd["instances"]]
    L = np.linalg.norm(goal - start)
    u = (goal - start) / L
    paths = [[o.p.copy()] for o in obs]
    trig = [None] * len(obs)
    for k in range(int(t_end / DT)):
        t = (k + 1) * DT
        r = start + u * min(V_CRUISE * t, L)
        for i, o in enumerate(obs):
            o.update(DT, r)
            paths[i].append(o.p.copy())
            if o.kind == "ambush" and trig[i] is None and o.t_trig is not None:
                trig[i] = o.p.copy()
    return [np.array(p) for p in paths], trig, obs


def draw(ax, rd, t_end, r_obs, legend=False):
    import matplotlib.pyplot as plt
    start, goal = np.array(rd["start"]), np.array(rd["goal"])
    paths, trig, obs = rollout(rd, t_end)
    ax.plot(*np.array([start, goal]).T, "--", color="0.55", lw=1, label="straight path of the robot" if legend else None)
    ax.plot(*start, "ks", ms=7, label="robot start" if legend else None)
    ax.plot(*goal, "k*", ms=13, label="goal" if legend else None)
    for i, (P, o) in enumerate(zip(paths, obs)):
        c = OBS_COLORS[i % len(OBS_COLORS)]
        ax.plot(P[:, 0], P[:, 1], color=c, lw=1.3, alpha=0.8,
                label=f"obstacle paths, first {t_end:.0f} s" if legend and i == 0 else None)
        ax.add_patch(plt.Circle(P[0], r_obs, color=c, alpha=0.85, zorder=5))
        k = min(len(P) - 1, int(0.5 / DT))                       # arrow: direction at the start
        if np.linalg.norm(P[k] - P[0]) > 1e-3:
            ax.annotate("", xy=P[k], xytext=P[0], arrowprops=dict(arrowstyle="->", color=c, lw=1.5), zorder=6)
        if trig[i] is not None:
            first = legend and all(t is None for t in trig[:i])
            ax.plot(*trig[i], "x", color=c, ms=8, mew=2, label="ambush: lunge starts" if first else None)
    if rd["instances"] and rd["instances"][0]["type"] == "random":
        b = rd["instances"][0]["box"]
        ax.plot([b[0], b[1], b[1], b[0], b[0]], [b[2], b[2], b[3], b[3], b[2]], ":", color="0.4", lw=1,
                label="box of the obstacles" if legend else None)
    if rd["instances"] and rd["instances"][0]["type"] == "circular":
        for P in paths:
            ax.add_patch(plt.Circle(goal, np.linalg.norm(P[0] - goal), fill=False, ls=":", color="0.6", lw=0.7))
    if rd["instances"] and rd["instances"][0]["type"] in ("linear", "ambush"):     # the lane, not the far paths
        ax.set_xlim(-0.7, 6.7)
        ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--n-obs", nargs="+", type=int, default=[1, 6])
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--t", type=float, default=8.0, help="s of obstacle motion drawn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config", "config.yaml"))
    args = ap.parse_args()
    h = yaml.safe_load(open(args.config))["obstacle_types"]["human"]
    os.makedirs(OUT, exist_ok=True)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(os.path.join(OUT, name + ".png/.pdf"))

    for sc in args.scenarios:
        for n in args.n_obs:
            cols = 4
            rows = int(np.ceil(args.runs / cols))
            fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3.8 * rows), squeeze=False)
            for run in range(args.runs):
                ax = axs.flat[run]
                rd = sample_run(sc, n, args.seed, run, h["radius"], h["y_dot_max"], h["a_max"])
                draw(ax, rd, args.t, h["radius"], legend=run == 0)
                ax.set_title(f"run {run}", fontsize=10)
            for ax in axs.flat[args.runs:]:
                ax.axis("off")
            # same limits in all the panels: union of the data
            xl = [min(a.get_xlim()[0] for a in axs.flat[:args.runs]), max(a.get_xlim()[1] for a in axs.flat[:args.runs])]
            yl = [min(a.get_ylim()[0] for a in axs.flat[:args.runs]), max(a.get_ylim()[1] for a in axs.flat[:args.runs])]
            for a in axs.flat[:args.runs]:
                a.set_xlim(xl)
                a.set_ylim(yl)
            fig.suptitle(f"{sc}: {n} obstacle{'s' if n > 1 else ''}, runs 0-{args.runs - 1} (seed {args.seed})")
            h_, l_ = axs.flat[0].get_legend_handles_labels()
            fig.legend(h_, l_, loc="lower center", ncol=len(l_), fontsize=9, frameon=False)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            save(fig, f"{sc}_N{n}")

    fig, axs = plt.subplots(1, len(args.scenarios), figsize=(4.5 * len(args.scenarios), 4.5), squeeze=False)
    for ax, sc in zip(axs.flat, args.scenarios):
        rd = sample_run(sc, 4, args.seed, 0, h["radius"], h["y_dot_max"], h["a_max"])
        draw(ax, rd, args.t, h["radius"], legend=True)
        ax.set_title(f"{sc} (4 obstacles, run 0)")
    h_, l_ = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l_:
                h_.append(hh)
                l_.append(ll)
    fig.legend(h_, l_, loc="lower center", ncol=len(l_), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "overview")


if __name__ == "__main__":
    main()
