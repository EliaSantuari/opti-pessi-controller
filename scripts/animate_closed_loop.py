#!/usr/bin/env python3
"""Animation of closed_loop_test.py runs recorded with --record (HTML page, robot + obstacle + opti/pessi plans).

For every solve it draws: the robot (hip rectangle of the OCP), the obstacle (true radius), the optimistic plan (CoM and
body at the end of each node), the pessimistic plan, the pessimistic set of the obstacle at the end of each step of
the pessimistic plan (k (r + v_max t) for leonardelli, support-function set for support) with the constant-velocity
prediction y0 + v0 t, and the separating lines (a, b) of the solve.

  python3 animate_closed_loop.py RESULTS.json [RESULTS2.json ...] --runs support:G,leonardelli:G --out anim_dir
  (then open anim_dir/index.html; with --split the data go to anim_dir/data.json, to serve with python3 -m http.server)

--runs: variant:scenario[:speed[:rep]] (default: all the runs with frames)
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NUB_BASE = 8


def r(v, n=3):
    return round(float(v), n)


def compact(run):
    """Only what the page draws, per solve."""
    p = run["params"]
    frames = []
    for f in run["frames"]:
        t, rx, ry, th, ox, oy, ovx, ovy = f[:8]
        if len(f) < 13:
            raise SystemExit("frames without the full plan: record again with the current closed_loop_test.py --record")
        status, X, U, xr, t_left = f[10:15]
        nub = len(U[0]) // 2
        opti, pess, sets, hyp = [], [], [], []
        for k, xx in enumerate(X):
            opti.append([r(xx[0]), r(xx[1]), r(xx[2])])
            pess.append([r(xx[11]), r(xx[12]), r(xx[13])])
        for k, uu in enumerate(U):
            # pessimistic set of node k at the END of step k: t0 + x[10] + dt (lipm_model.py), robot at node k+1
            sets.append(r(X[k][21] + uu[nub + 7]))
            hyp.append([[r(uu[8], 4), r(uu[9], 4), r(uu[10], 4)],                    # optimistic (a, b) obstacle 0
                        [r(uu[nub + 8], 4), r(uu[nub + 9], 4), r(uu[nub + 10], 4)]])  # pessimistic
        frames.append(dict(t=r(t), robot=[r(rx), r(ry), r(th, 4)], obs=[r(ox), r(oy), r(ovx), r(ovy)],
                           st=int(status), opti=opti, pess=pess, tset=sets, hyp=hyp, tl=t_left))
    return dict(variant=run["variant"], scenario=run["scenario"], speed=run["speed"], rep=run["rep"],
                reached=run["reached"], collided=run["collided"], time=run["time"], min_clear=run["min_clear"],
                kind=p["kind"], k=p["k_safe"], r=p["r"], vmax=p["vmax"], amax=p["amax"], off_x=p["off_x"],
                off_y=p["off_y"], goal=p["goal"], path=run["path"], obs_path=run["obs_path"], frames=frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", action="store_true", help="data in data.json next to index.html (not inline)")
    args = ap.parse_args()

    runs = []
    for fn in args.results:
        runs += [x for x in json.load(open(fn)) if x.get("frames")]
    if args.runs:
        keep = []
        for sel in args.runs.split(","):
            s = sel.split(":")
            for x in runs:
                if x["variant"] == s[0] and x["scenario"] == s[1] and (len(s) < 3 or abs(x["speed"] - float(s[2])) < 1e-6) \
                        and (len(s) < 4 or x["rep"] == int(s[3])):
                    keep.append(x)
                    break
            else:
                raise SystemExit(f"run {sel} not found")
        runs = keep
    data = json.dumps([compact(x) for x in runs], separators=(",", ":"))
    os.makedirs(args.out, exist_ok=True)
    html = open(os.path.join(HERE, "animate_closed_loop.html")).read()
    if args.split:
        with open(os.path.join(args.out, "data.json"), "w") as f:
            f.write(data)
        html = html.replace("/*DATA*/", "")
    else:
        html = html.replace("/*DATA*/", "window.ANIM_DATA = " + data + ";")
    with open(os.path.join(args.out, "index.html"), "w") as f:
        f.write(html)
    print(f"{len(runs)} runs, {len(data) / 1e6:.1f} MB of data -> {os.path.join(args.out, 'index.html')}")


if __name__ == "__main__":
    main()
