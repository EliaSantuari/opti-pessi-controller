#!/usr/bin/env python3
"""Monte Carlo: N closed-loop simulations (sim_animate.py, no animation) with a random circular obstacle.

Every run, from --seed (same seed = same runs for every formulation):
  obstacle speed         U(0, y_dot_max)
  radius of the circle   U(0.45, 5) m, centred in the goal
  start angle            U(0, 2 pi)
  robot start (CoM)      U in a 7 x 7 m square centred in the goal, at least 0.60 m from the obstacle centre
                         (and outside the goal tolerance)
Goal (1.0, 0.2), at most 30 s per run. Everything else from config.yaml (weights, horizon, margins, ...).

  cd ~/colcon_ws/src/legged_control/acados_legged_controller/scripts
  LD_LIBRARY_PATH=$HOME/acados/lib ~/opti_pessi_acados/acados_env/bin/python monte_carlo.py --formulation support
  ... monte_carlo.py --formulation robust --n 20            (formulation: support | leonardelli | robust | naive)

Writes <out>/<formulation>_seed<seed>.csv (one row per run) and prints the summary.
Do not run two at the same time: the OCP is generated in the same folder (/tmp/sim_animate_ocp).
"""
import argparse
import copy
import csv
import math
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_animate import FORMULATIONS, Cfg, build_solver, simulate  # noqa: E402

GOAL = np.array([1.0, 0.2])
R_CIRCLE = (0.45, 2.0)        # m, radius of the circle of the obstacle
SQUARE = 7.0                  # m, side of the square of the robot start
MIN_DIST_OBS = 0.60           # m, robot start - obstacle centre
T_MAX = 30.0                  # s per run


def sample_runs(n, seed, y_dot_max, goal_tol):
    """The n random runs: (speed, circle radius, start angle, obstacle start, robot start)."""
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n):
        v = rng.uniform(0.0, y_dot_max)
        R = rng.uniform(*R_CIRCLE)
        ang = rng.uniform(0.0, 2 * math.pi)
        obs = GOAL + R * np.array([math.cos(ang), math.sin(ang)])
        while True:
            start = GOAL + rng.uniform(-SQUARE / 2, SQUARE / 2, 2)
            if np.linalg.norm(start - obs) >= MIN_DIST_OBS and np.linalg.norm(start - GOAL) > goal_tol:
                break
        runs.append(dict(speed=v, radius=R, angle=ang, obs=obs, start=start))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formulation", choices=FORMULATIONS, default=None,
                    help="default: obstacles.formulation of config.yaml")
    ap.add_argument("--n", type=int, default=100, help="number of runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config", "config.yaml"))
    ap.add_argument("--out", default=os.path.expanduser("~/colcon_ws/tests/monte_carlo"))
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config))
    if args.formulation:
        raw["obstacles"]["formulation"] = args.formulation
    form = raw["obstacles"].get("formulation", raw["obstacles"]["margin_kind"])
    y_dot_max = float(raw["obstacle_types"]["human"]["y_dot_max"])
    a_max = float(raw["obstacle_types"]["human"]["a_max"])
    r_obs = float(raw["obstacle_types"]["human"]["radius"])
    runs = sample_runs(args.n, args.seed, y_dot_max, raw["simulation"]["goal_tolerance"])

    os.makedirs(args.out, exist_ok=True)
    out_csv = os.path.join(args.out, f"{form}_seed{args.seed}.csv")
    print(f"formulation {form}, {args.n} runs, seed {args.seed} -> {out_csv}")

    solver = build_solver(Cfg(copy.deepcopy(raw)), GOAL)      # one OCP for all the runs
    rows = []
    wall0 = time.time()
    for i, r in enumerate(runs):
        d = copy.deepcopy(raw)
        d["robot"]["x_init"] = r["start"].tolist()
        d["obstacles"]["instances"] = [dict(type="circular", pos=r["obs"].tolist(), center=GOAL.tolist(),
                                            r_obs=r_obs, speed=r["speed"], clockwise=False,
                                            y_dot_max=y_dot_max, a_max=a_max)]
        _, _, res = simulate(Cfg(d), GOAL, T_MAX, 0.0, args.seed, solver=solver, verbose=False)
        row = dict(run=i, speed=round(r["speed"], 3), radius=round(r["radius"], 3), angle=round(r["angle"], 3),
                   start_x=round(r["start"][0], 3), start_y=round(r["start"][1], 3), **res)
        rows.append(row)
        print(f"[{i + 1:3d}/{args.n}] v={r['speed']:.2f} R={r['radius']:.2f}  "
              f"{'GOAL %5.1f s' % res['time'] if res['reached'] else 'NO GOAL     '}  "
              f"min dist {res['min_clear']:+.3f} m{'  COLLISION' if res['collided'] else ''}  "
              f"solve {res['solve_mean_ms']:.1f} +- {res['solve_std_ms']:.1f} ms  fails {res['fails']}", flush=True)
        with open(out_csv, "w", newline="") as f:          # after every run: a stopped campaign keeps its rows
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    reached = [r for r in rows if r["reached"]]
    coll = [r for r in rows if r["collided"]]
    t = np.array([r["time"] for r in reached])
    print(f"\n===== {form}: {args.n} runs, {time.time() - wall0:.0f} s of wall time =====")
    print(f"goal reached        {len(reached)}/{args.n}")
    if t.size:
        print(f"time to goal        {t.mean():.2f} +- {t.std():.2f} s (median {np.median(t):.2f})")
    print(f"collisions          {len(coll)}/{args.n}" +
          (f", worst penetration {-min(r['min_clear'] for r in coll) * 100:.1f} cm, "
           f"mean {-np.mean([r['min_clear'] for r in coll]) * 100:.1f} cm" if coll else ""))
    print(f"min distance        {np.mean([r['min_clear'] for r in rows]):.3f} m mean, "
          f"{min(r['min_clear'] for r in rows):+.3f} m worst")
    # all the solves of all the runs together: mean and std from mean, std and number of solves of each run
    sv = [r for r in rows if r["solve_n"] > 0]
    n_tot = sum(r["solve_n"] for r in sv)
    m_all = sum(r["solve_n"] * r["solve_mean_ms"] for r in sv) / n_tot
    s_all = math.sqrt(max(sum(r["solve_n"] * (r["solve_std_ms"]**2 + r["solve_mean_ms"]**2) for r in sv) / n_tot
                          - m_all**2, 0.0))
    print(f"solve time          {m_all:.1f} +- {s_all:.1f} ms (all {n_tot} solves), "
          f"p95 {np.mean([r['solve_p95_ms'] for r in sv]):.1f} ms, max {max(r['solve_max_ms'] for r in sv):.1f} ms")
    print(f"  mean per run      {np.mean([r['solve_mean_ms'] for r in sv]):.1f} +- "
          f"{np.std([r['solve_mean_ms'] for r in sv]):.1f} ms (std between the runs)")
    print(f"failed solves       {sum(r['fails'] for r in rows)} in {sum(r['fails'] > 0 for r in rows)} runs")
    print(f"rows: {out_csv}")


if __name__ == "__main__":
    main()
