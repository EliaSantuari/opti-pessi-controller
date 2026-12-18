#!/usr/bin/env python3
"""Benchmark campaign: monte_carlo.py --scenario for every scenario x number of obstacles x formulation, ONE AT A TIME
(the OCP is generated in the same folder /tmp/sim_animate_ocp: never two at the same time).

  ~/colcon_ws/tests/benchmark/<campaign>/<scenario>/N<n>/<formulation>_seed<seed>.csv   (+ .log, config_snapshot.yaml)

A cell (scenario, N, formulation) whose csv already has --n runs is skipped, a partial one goes on (--resume of
monte_carlo.py): after a stop (Ctrl-C, crash, ACADOS_NAN hang killed) run the same command again.

  cd ~/colcon_ws/src/legged_control/acados_legged_controller/scripts
  LD_LIBRARY_PATH=$HOME/acados/lib PYTHONPATH= ~/opti_pessi_acados/acados_env/bin/python benchmark_campaign.py \\
      --campaign pilot --scenarios crossing arena --n-obs 1 6 --formulations naive robust support --n 10
  ... benchmark_campaign.py --campaign campaign_v1 --n 50 --dry      (only the list of the cells and what is done)
"""
import argparse
import csv
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark_scenarios import SCENARIOS  # noqa: E402

ALL_FORMS = ("naive", "robust", "robust_support", "scenario", "leonardelli", "support", "support_switch")
ROOT = os.path.expanduser("~/colcon_ws/tests/benchmark")


def rows_done(path):
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True, help="folder in ~/colcon_ws/tests/benchmark (pilot, campaign_v1, ...)")
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    ap.add_argument("--n-obs", nargs="+", type=int, default=[1, 2, 4, 6])
    ap.add_argument("--formulations", nargs="+", choices=ALL_FORMS, default=list(ALL_FORMS))
    ap.add_argument("--n", type=int, default=50, help="runs per cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config", "config.yaml"))
    ap.add_argument("--dry", action="store_true", help="only print the cells and how many runs each one has")
    args = ap.parse_args()

    cells = [(s, n, f) for s in args.scenarios for n in args.n_obs for f in args.formulations]
    print(f"campaign {args.campaign}: {len(cells)} cells x {args.n} runs = {len(cells) * args.n} runs")
    todo = []
    for s, n, f in cells:
        out = os.path.join(ROOT, args.campaign, s, f"N{n}")
        done = rows_done(os.path.join(out, f"{f}_seed{args.seed}.csv"))
        print(f"  {s:9s} N={n}  {f:15s} {min(done, args.n):3d}/{args.n}")
        if done < args.n:
            todo.append((s, n, f, out))
    print(f"{len(todo)} cells to do")
    if args.dry or not todo:
        return

    wall0 = time.time()
    for j, (s, n, f, out) in enumerate(todo):
        os.makedirs(out, exist_ok=True)
        log = os.path.join(out, f"{f}_seed{args.seed}.log")
        print(f"\n[{j + 1}/{len(todo)}] {s} N={n} {f}  (log {log})  elapsed {(time.time() - wall0) / 60:.1f} min",
              flush=True)
        cmd = [sys.executable, os.path.join(HERE, "monte_carlo.py"), "--scenario", s, "--n-obs", str(n),
               "--formulation", f, "--n", str(args.n), "--seed", str(args.seed), "--config", args.config,
               "--out", out, "--resume"]
        with open(log, "a") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:          # log file + only the lines of the runs and the summary on screen
                lf.write(line)
                lf.flush()
                if line.startswith(("[", "=====", "goal reached", "collisions", "solve time")):
                    print("   " + line.rstrip(), flush=True)
            rc = proc.wait()
        if rc != 0:
            print(f"   monte_carlo.py exited with {rc}: see {log}; run the same command again to go on", flush=True)
            sys.exit(rc)
    print(f"\ncampaign {args.campaign} done in {(time.time() - wall0) / 60:.1f} min")


if __name__ == "__main__":
    main()
