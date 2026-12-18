#!/usr/bin/env python3
"""Closed-loop simulation of config.yaml (no Gazebo) + animation of robot, obstacles and opti/pessi plans.

Everything comes from config/config.yaml: obstacles.formulation (support | leonardelli | robust | naive), safety_factor, pos/vel_uncertainty, obstacles.instances
(static, dynamic, circular, adversarial, random, linear, ambush), robot.x_init / theta_init, horizon and limits. Change it and run again.
The robot follows the LIPM of the OCP (the plan of the last solve), the MPC solves again every DT_SUB s.

  cd ~/colcon_ws/src/legged_control/acados_legged_controller/scripts
  LD_LIBRARY_PATH=$HOME/acados/lib PYTHONPATH= ~/opti_pessi_acados/acados_env/bin/python sim_animate.py --goal 1.0 0.2
  ... sim_animate.py --goal 1.0 0.2 --save run.gif      (also writes a GIF)
  ... sim_animate.py --monitor monitor.png              (cost, slacks and branches over time; 'show' = window)
  ... sim_animate.py --bench crossing 4 12            (run 12 of the benchmark, scenario crossing, 4 obstacles)
  ... sim_animate.py --bench arena 2 0 --formulation support_switch

The OCP is generated in /tmp/sim_animate_ocp (c_generated_code is not touched).
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DT_SUB = 0.03      # s between two solves
H_SIM = 0.01       # s, integration step of robot and obstacles (and collision check)
FORMULATIONS = ("support", "leonardelli", "robust", "robust_support", "naive", "scenario",
                "support_switch")     # obstacles.formulation of config.yaml (support_switch: support + homotopy restart)

class Cfg:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, Cfg(v) if isinstance(v, dict) else v)


# ---------------- obstacles (as ObstacleManager.hpp) ----------------
class Obstacle:
    def __init__(self, inst, pos_unc, vel_unc):
        self.kind = inst["type"]
        self.p = np.array(inst["pos"], float)
        self.v = np.zeros(2)
        self.r = inst.get("r_obs", 0.2)
        self.r_ocp = self.r + pos_unc                 # radius seen by the OCP
        self.vmax, self.amax = inst.get("y_dot_max", 1.0), inst.get("a_max", 1.0)
        self.e_v = vel_unc
        self.speed = inst.get("speed", 0.0)
        self.t = 0.0
        if self.kind == "dynamic":                    # trapezoidal back and forth between pos and pos_end
            self.s0, self.e = self.p.copy(), np.array(inst["pos_end"], float)
            self.L = np.linalg.norm(self.e - self.s0)
            self.vp = min(self.speed, math.sqrt(self.amax * self.L))
            self.ta = self.vp / self.amax
            self.tl = 2 * self.ta + (self.L - self.vp * self.ta) / self.vp
        elif self.kind == "circular":
            self.c = np.array(inst["center"], float)
            d = self.p - self.c
            self.R, self.a0 = np.linalg.norm(d), math.atan2(d[1], d[0])
            self.w = (-1 if inst.get("clockwise", False) else 1) * self.speed / self.R
        elif self.kind == "random":
            # aggressive random walk: acceleration of modulus a_max in a random direction, a new one every turn_time s;
            # with probability p_reverse it is opposite to the velocity (U-turn). Speed saturated at min(speed, y_dot_max)
            self.rng = np.random.default_rng(inst.get("seed", 0))
            self.box = np.array(inst.get("box", [-2.0, 4.0, -3.0, 3.0]), float)     # xmin xmax ymin ymax
            self.turn = inst.get("turn_time", [0.5, 2.0])                        # s, [min, max] between changes
            self.p_rev = inst.get("p_reverse", 0.4)
            self.speed_min = inst.get("speed_min", 0.3 * self.speed)
            self.v = self._random_velocity()          # already walking at t = 0
            self.acc = self._new_acc()
            self.t_next = self.rng.uniform(*self.turn)
        elif self.kind == "linear":                   # constant velocity vel (already walking at t = 0), forever
            self.v = np.array(inst["vel"], float)
        elif self.kind == "ambush":
            # walks at speed along dir; when the robot CoM is closer than d_trig it lunges at the robot for t_lunge s
            # (desired velocity y_dot_max towards the robot, |dv| <= a_max dt), then goes on straight at speed
            self.dir0 = np.array(inst.get("dir", [-1.0, 0.0]), float)
            self.v = self.speed * self.dir0
            self.d_trig, self.t_lunge = inst.get("d_trig", 1.5), inst.get("t_lunge", 1.5)
            self.t_trig = None
        elif self.kind not in ("static", "adversarial"):
            raise SystemExit(f"obstacle type {self.kind} not supported here")

    def _random_velocity(self):
        """Random direction, speed in [speed_min, speed] (at most y_dot_max)."""
        ang = self.rng.uniform(0.0, 2 * math.pi)
        sp = self.rng.uniform(self.speed_min, min(self.speed, self.vmax))
        return sp * np.array([math.cos(ang), math.sin(ang)])

    def _new_acc(self):
        """a_max opposite to the velocity (U-turn, probability p_reverse) or in a random direction."""
        sp = np.linalg.norm(self.v)
        if sp > 1e-3 and self.rng.uniform() < self.p_rev:
            return -self.amax * self.v / sp
        ang = self.rng.uniform(0.0, 2 * math.pi)
        return self.amax * np.array([math.cos(ang), math.sin(ang)])

    def update(self, dt, robot_xy):
        self.t += dt
        if self.kind == "dynamic":
            tau = math.fmod(self.t, 2 * self.tl)
            back = tau > self.tl
            tau = tau - self.tl if back else tau
            if tau < self.ta:
                s, v = 0.5 * self.amax * tau**2, self.amax * tau
            elif tau < self.tl - self.ta:
                s, v = 0.5 * self.vp * self.ta + self.vp * (tau - self.ta), self.vp
            else:
                rr = self.tl - tau
                s, v = self.L - 0.5 * self.amax * rr**2, self.amax * rr
            if back:
                s, v = self.L - s, -v
            u = (self.e - self.s0) / self.L
            self.p, self.v = self.s0 + s * u, v * u
        elif self.kind == "circular":
            a = self.a0 + self.w * self.t
            self.p = self.c + self.R * np.array([math.cos(a), math.sin(a)])
            self.v = self.w * self.R * np.array([-math.sin(a), math.cos(a)])
        elif self.kind == "random":
            if self.t >= self.t_next:                 # new acceleration: random direction or U-turn
                self.acc = self._new_acc()
                self.t_next = self.t + self.rng.uniform(*self.turn)
            lo, hi = self.box[[0, 2]], self.box[[1, 3]]
            if np.any(self.p < lo + self.r) or np.any(self.p > hi - self.r):     # leaving the box: a_max to its centre
                d = 0.5 * (lo + hi) - self.p
                self.acc = self.amax * d / np.linalg.norm(d)
            self.v = self.v + self.acc * dt           # |a| = a_max, |v| <= y_dot_max: inside the model of the OCP
            sp, cap = np.linalg.norm(self.v), min(self.speed, self.vmax)
            if sp > cap:
                self.v *= cap / sp
            self.p = self.p + self.v * dt
        elif self.kind == "linear":
            self.p = self.p + self.v * dt
        elif self.kind == "ambush":
            d = robot_xy - self.p
            n = np.linalg.norm(d)
            if self.t_trig is None and n < self.d_trig:
                self.t_trig = self.t
            if self.t_trig is not None and self.t - self.t_trig < self.t_lunge:
                vd = self.vmax * d / max(n, 1e-6)
            else:
                nv = np.linalg.norm(self.v)
                vd = self.speed * (self.v / nv if nv > 1e-6 else self.dir0)
            dv = vd - self.v
            if np.linalg.norm(dv) > self.amax * dt:
                dv *= self.amax * dt / np.linalg.norm(dv)
            self.v = self.v + dv
            self.p = self.p + self.v * dt
        elif self.kind == "adversarial":              # towards the robot at speed, |dv| <= a_max dt
            d = robot_xy - self.p
            n = np.linalg.norm(d)
            vd = d / n * self.speed if n > 1e-3 else np.zeros(2)
            dv = vd - self.v
            if np.linalg.norm(dv) > self.amax * dt:
                dv *= self.amax * dt / np.linalg.norm(dv)
            self.v = self.v + dv
            self.p = self.p + self.v * dt

    def params(self):          # one slot of p: x, y, r, v_max, a_max, vx, vy, e_v, t0
        return [self.p[0], self.p[1], self.r_ocp, self.vmax, self.amax, self.v[0], self.v[1], self.e_v, 0.0]


GHOST = [15.0, 15.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


# ---------------- margin of the pessimistic set (as lipm_model.obstacle_margin) ----------------
def margin(kind, u0, t, vmax, amax):
    if kind == "leonardelli":
        return vmax * t
    if kind == "min_max":
        return min(vmax * t, u0 * t + 0.5 * amax * t * t)
    u0 = min(max(u0, -vmax), vmax)
    ts = (vmax - u0) / amax
    return vmax * t - 0.5 * amax * ts**2 + 0.5 * amax * max(ts - t, 0.0)**2


def set_polygon(kind, k, o, y0, v0, t0, t1, n=72):
    """Pessimistic set of the step [t0, t1]: {y: d.(y - y0) <= k (r + max(margin(t0), margin(t1))) for every unit d}."""
    lines = []
    for an in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([math.cos(an), math.sin(an)])
        u0 = d @ v0 + o.e_v
        m = max(margin(kind, u0, t0, o.vmax, o.amax), margin(kind, u0, t1, o.vmax, o.amax))
        lines.append((d, d @ y0 + k * (o.r_ocp + m)))
    pts = []
    for i in range(n):
        (d1, h1), (d2, h2) = lines[i], lines[(i + 1) % n]
        pts.append(np.linalg.solve(np.array([d1, d2]), np.array([h1, h2])))
    return np.array(pts)


def body(c, th, hx, hy):
    ct, st = math.cos(th), math.sin(th)
    loc = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy], [hx, hy]])
    return loc @ np.array([[ct, st], [-st, ct]]) + c


def formulation(cfg):
    """obstacles.formulation of config.yaml (missing: opti-pessi with obstacles.margin_kind, as before)."""
    form = getattr(cfg.obstacles, "formulation", cfg.obstacles.margin_kind)
    if form not in FORMULATIONS:
        raise SystemExit(f"obstacles.formulation '{form}' unknown: {' | '.join(FORMULATIONS)}")
    return form


def body_size(cfg):
    """Half sizes of the body box of the obstacle constraints (lipm_model.py corners), not the hips."""
    return (getattr(cfg.robot, "body_half_length", cfg.robot.off_x), getattr(cfg.robot, "body_half_width", cfg.robot.off_y))


def clearance(o_p, r, c, th, hx, hy):
    """Distance obstacle disc - robot rectangle (< 0: collision)."""
    d = o_p - c
    ct, st = math.cos(th), math.sin(th)
    lx, ly = ct * d[0] + st * d[1], -st * d[0] + ct * d[1]
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0)) - r


# ---------------- simulation ----------------
def ocp_setup(cfg):
    """OCP of obstacles.formulation: (ocp formulation of lipm_model, pessimistic flag of each branch).
    Sets obstacles.margin_kind of cfg to the pessimistic set of the formulation."""
    form = formulation(cfg)
    if form in ("support", "leonardelli", "support_switch"):
        ocp_form, cfg.obstacles.margin_kind = "opti_pessi", "leonardelli" if form == "leonardelli" else "support"
    elif form in ("robust", "robust_support"):          # pessimistic branch only
        ocp_form = "robust"
        cfg.obstacles.margin_kind = "support" if form == "robust_support" else "leonardelli"
    else:
        ocp_form = form                     # naive | scenario
    return ocp_form, {"opti_pessi": [False, True], "robust": [True], "naive": [False], "scenario": [False]}[ocp_form]


def scenario_cfg(cfg):
    """obstacles.scenario of config.yaml: eps, beta, M, seed (defaults 0.05, 1e-6, 10, 0)."""
    sc = getattr(cfg.obstacles, "scenario", None)
    get = (lambda k, d: getattr(sc, k, d)) if sc is not None else (lambda k, d: d)
    return dict(eps=float(get("eps", 0.05)), beta=float(get("beta", 1e-6)), M=int(get("M", 10)), R=int(get("R", 0)),
                seed=int(get("seed", 0)), sigma=float(get("sigma", 0.0)))


def build_solver(cfg, goal):
    """acados solver of obstacles.formulation, generated in /tmp/sim_animate_ocp (one process at a time)."""
    from lipm_model import create_lipm_ocp
    ocp_form, pess = ocp_setup(cfg)
    export = os.path.join(tempfile.gettempdir(), "sim_animate_ocp")
    os.makedirs(export, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(export)
    solver = create_lipm_ocp(cfg=cfg, N=cfg.simulation.N_horizon, c_target=goal, theta_target=0.0,
                             x_init=np.zeros(11 * len(pess)), export_dir=os.path.join(export, "c_generated_code"),
                             formulation=ocp_form)
    os.chdir(cwd)
    return solver


def simulate(cfg, goal, t_max, noise, seed, solver=None, verbose=True):
    """Closed loop of cfg. solver: one of build_solver (same cfg and goal) to reuse it, None = generate it.
    Returns frames, obstacles, result (dict of the run)."""
    form = formulation(cfg)
    ocp_form, PESS = ocp_setup(cfg)
    nb = len(PESS)
    i_op = PESS.index(False) if False in PESS else None     # branch drawn as "optimistic plan"
    i_pe = PESS.index(True) if True in PESS else None       # branch drawn as "pessimistic plan"

    N, NO = cfg.simulation.N_horizon, cfg.obstacles.N_OBS_MAX
    kind, k_safe = cfg.obstacles.margin_kind, cfg.obstacles.safety_factor
    scen = ocp_form == "scenario"
    nub = 8 if scen else 8 + 3 * NO               # scenario: no separating-line controls
    hx, hy = cfg.robot.off_x, cfg.robot.off_y     # hips (kinematics)
    bx, by = body_size(cfg)       # body box of the obstacle constraints (collision check)
    w = math.sqrt(cfg.robot.g / cfg.robot.h_com)
    hip = {0: (hx, hy), 1: (hx, -hy), 2: (-hx, hy), 3: (-hx, -hy)}   # LF RF LH RH
    pairs = [(1, 2), (0, 3)]
    rng = np.random.default_rng(seed)

    obstacles = [Obstacle(i, cfg.obstacles.pos_uncertainty, cfg.obstacles.vel_uncertainty)
                 for i in (cfg.obstacles.instances or [])]
    if len(obstacles) > NO:
        raise SystemExit(f"{len(obstacles)} obstacles but N_OBS_MAX = {NO}")

    if solver is None:
        solver = build_solver(cfg, goal)
    else:                 # reused solver (monte_carlo.py): no memory of the previous run (multipliers, slacks, QP)
        solver.reset()
    lbu0, ubu0 = np.array(solver.ocp.constraints.lbu, float), np.array(solver.ocp.constraints.ubu, float)
    nb_branch = nub - 4                           # bounded controls of one branch (alpha, beta, gamma, dt, lines)
    if scen:                                      # scenario-based MPC: offline batch of samples, S from eps / beta / M
        from scenario_sampling import GHOST_HALFPLANE, ScenarioSampler, sample_size
        sc = scenario_cfg(cfg)
        S_sc = sample_size(sc["eps"], sc["beta"], sc["M"], sc["R"])
        sampler = ScenarioSampler(N, S_sc, sc["M"], seed=sc["seed"], R=sc["R"], sigma=sc["sigma"])
        ghost_hs = list(GHOST_HALFPLANE) * sc["M"]
        if verbose:
            print(f"scenario: eps {sc['eps']}, beta {sc['beta']}, M {sc['M']}, R {sc['R']}, sigma {sc['sigma']} -> S = {S_sc} samples per node and time")
    ny, nyn = solver.ocp.cost.yref.size, solver.ocp.cost.yref_e.size

    # robot state: c(2) theta c_dot(2) theta_dot p0(2) p1(2) t
    stance = 1
    x = np.zeros(11)
    x[0:2] = cfg.robot.x_init
    x[2] = cfg.robot.theta_init
    x[6:8] = x[0:2] + hip[pairs[stance][0]]
    x[8:10] = x[0:2] + hip[pairs[stance][1]]
    u_init = np.zeros(nb * nub)
    for b in range(nb):
        u_init[nub * b + 7] = cfg.limits.dt_max / cfg.simulation.step_per_phase
    x_prev, u_prev = [np.concatenate([x] * nb) for _ in range(N + 1)], [u_init.copy() for _ in range(N)]
    step_T = (cfg.limits.dt_min + cfg.limits.dt_max) / (2 * cfg.simulation.step_per_phase)
    t_left, new_step, u0, t = step_T, False, u_init.copy(), 0.0
    u0[4] = 0.5
    frames, min_clear, reached, fails = [], 1e9, False, 0


    hr = getattr(cfg.obstacles, "homotopy_restart", None)
    hr_K = int(getattr(hr, "K", 0)) if hr is not None else 0
    hr_dis = bool(getattr(hr, "only_if_disagree", True)) if hr is not None else True
    if form == "support_switch" and hr_K <= 0:   # support_switch: always with the restart (K of config, default 1)
        hr_K = 1
    n_iter, n_restart, n_switch = 0, 0, 0


    while t < t_max:
        dist_goal = np.linalg.norm(goal - x[0:2])
        if dist_goal < cfg.simulation.goal_tolerance:
            reached = True
            break
        # TIMING of the whole MPC iteration: parameters, sampling + half-planes (scenario), warm start, solve, read
        tic = time.perf_counter()
        t_sampling = 0.0
        slots = [o.params() for o in obstacles] + [GHOST] * (NO - len(obstacles))

        # parameters, bounds and references (as mpcThreadLoop)
        bearing = math.atan2(goal[1] - x[1], goal[0] - x[0])
        th_path = bearing + math.pi if abs(math.remainder(bearing - x[2], 2 * math.pi)) > math.pi / 2 else bearing
        w_path = cfg.heading.path_weight if dist_goal > cfg.heading.blend_dist[0] else 0.0
        x[10] = 0.0
        x0 = np.concatenate([x] * nb)
        solver.set(0, "lbx", x0)
        solver.set(0, "ubx", x0)
        p_nodes = []
        for kk in range(N + 1):
            pp = pairs[(1 - stance + kk) % 2]
            p = [*hip[pp[0]], *hip[pp[1]]]
            for s in slots:
                p += s
            p_nodes.append(p + [1.0 - w_path, th_path])
            # scenario: half-planes of the node set in the warm start loop (they need the times of the nodes)
            solver.set(kk, "p", np.array(p_nodes[kk] + (ghost_hs * NO if scen else [])))
        lbu, ubu = lbu0.copy(), ubu0.copy()
        for b in range(nb):
            lbu[3 + nb_branch * b] = ubu[3 + nb_branch * b] = max(t_left, 1e-3)
        solver.constraints_set(0, "lbu", lbu)
        solver.constraints_set(0, "ubu", ubu)
        yref, yref_e = np.zeros(ny), np.zeros(nyn)
        for b in range(nb):
            yref[17 * b: 17 * b + 2] = goal
            yref_e[6 * b: 6 * b + 2] = goal
        for kk in range(N):
            solver.cost_set(kk, "yref", yref)
        solver.cost_set(N, "yref", yref_e)

        # warm start (as setWarmStart): previous plan, shifted after a touchdown, hyperplanes towards the obstacles
        shift = 1 if new_step else 0
        new_step = False
        t_node = [0.0] * nb
        sc_frame = dict(H=[], kept=[], xhat=[], cloud=None) if scen else None
        for kk in range(N):
            xp, up = x_prev[min(kk + shift, N)], u_prev[min(kk + shift, N - 1)]
            ug, xg = np.zeros(nb * nub), xp.copy()
            pp = pairs[(1 - stance + kk) % 2]
            for br in range(nb):
                ix, iu = 11 * br, nub * br
                c = xp[ix:ix + 2]
                ct, st = math.cos(xp[ix + 2]), math.sin(xp[ix + 2])
                hips = [c + np.array([ct * hip[f][0] - st * hip[f][1], st * hip[f][0] + ct * hip[f][1]]) for f in pp]
                ug[iu:iu + 2], ug[iu + 2:iu + 4], ug[iu + 4] = hips[0], hips[1], 0.5
                ug[iu + 7] = max(t_left, 1e-3) if kk == 0 else up[iu + 7]
                if scen:
                    # samples of step kk at its start and end, linearized at the CoM of the previous plan at the
                    # end of the step (de Groot eq. 7a), the M closest -> parameters of node kk
                    t_s, t_e = t_node[br], t_node[br] + ug[iu + 7]
                    x_hat = x_prev[min(kk + 1 + shift, N)][0:2]
                    hs, Hk, Kk = [], [], []
                    for o in obstacles:
                        tic_s = time.perf_counter()
                        smp = sampler.node_samples(kk, o.p, o.v, t_s, t_e, o.amax, o.vmax)
                        H, kept = sampler.halfplanes(smp, x_hat, k_safe * o.r_ocp)
                        t_sampling += time.perf_counter() - tic_s
                        hs += H.ravel().tolist()
                        Hk.append(H)
                        Kk.append(kept)
                        if kk == N - 1 and sc_frame["cloud"] is None:
                            sc_frame["cloud"] = smp[::max(1, len(smp) // 200)].copy()
                    hs += ghost_hs * (NO - len(obstacles))
                    solver.set(kk, "p", np.array(p_nodes[kk] + hs))
                    sc_frame["H"].append(Hk)
                    sc_frame["kept"].append(Kk)
                    sc_frame["xhat"].append(x_hat.copy())
                for i, s in enumerate(slots if not scen else []):
                    y0, v0 = np.array(s[0:2]), np.array(s[5:7])
                    tt = t_node[br]
                    tgt = y0 + v0 * tt if PESS[br] == 1 else y0
                    cands = [c, hips[0], hips[1]]
                    j = int(np.argmin([np.linalg.norm(tgt - q) for q in cands]))
                    a = (tgt - cands[j]) / (np.linalg.norm(tgt - cands[j]) + 1e-5)
                    if PESS[br] == 1:
                        u0_obs = -(a @ v0) + s[7]      # set of the whole step, as lipm_model.py
                        m = k_safe * (s[2] + max(margin(kind, u0_obs, tt, s[3], s[4]),
                                                 margin(kind, u0_obs, tt + ug[iu + 7], s[3], s[4])))
                    else:
                        m = k_safe * s[2]
                    body_front = max(a @ q for q in body(c, xp[ix + 2], bx, by)[:4])    # body corner closest to the set
                    b = m + 0.5 * max(a @ y0 - body_front - m, 0.0) - a @ y0
                    ug[iu + 8 + 3 * i: iu + 11 + 3 * i] = [a[0], a[1], b]
                xg[ix + 10] = t_node[br]
                t_node[br] += ug[iu + 7]
            if kk == 0:
                if nb == 2:
                    ug[0:8] = ug[nub:nub + 8]
                else:
                    solver.set(kk, "x", xg)
            else:
                solver.set(kk, "x", xg)
            solver.set(kk, "u", ug)
        solver.set(N, "x", xg)

        
        status = solver.solve()
        # MONITOR: cost (total and slacks) of the first solve and of the restart, agreement of the two branches
        mon = dict(Ja=np.nan, Sa=np.nan, Jb=np.nan, Sb=np.nan, restart=False, switch=False, dot_min=np.nan)
        cost_after = False
        if status in (0, 2):
            x_prev = [solver.get(kk, "x") for kk in range(N + 1)]
            u_prev = [solver.get(kk, "u") for kk in range(N)]
            if nb == 2 and obstacles:
                mon["dot_min"] = min(float(np.dot(u_prev[kk][8 + 3 * i: 10 + 3 * i], u_prev[kk][nub + 8 + 3 * i: nub + 10 + 3 * i]))
                                     for kk in range(1, N) for i in range(len(obstacles)))
            cost_after = True
            # HOMOTOPY RESTART: second solve with the optimistic branch started on the pessimistic plan
            # (e.g. optimistic in front of the obstacle, pessimistic behind), the cheaper solution is kept
            disagree = nb == 2 and any(np.dot(u_prev[kk][8 + 3 * i: 10 + 3 * i], u_prev[kk][nub + 8 + 3 * i: nub + 10 + 3 * i]) < 0.0
                           for kk in range(1, N) for i in range(len(obstacles)))
            if hr_K > 0 and nb == 2 and obstacles and n_iter % hr_K == 0 and (disagree or not hr_dis):
                J_a = solver.get_cost()
                mon.update(Ja=J_a, Sa=solver.get_cost(slacks_cost_only=True), restart=True)
                cost_after = False
                solver.reset()                          # no memory of the first solve (multipliers, QP)
                for kk in range(N + 1):
                    xpe = x_prev[kk][11:22]
                    solver.set(kk, "x", np.concatenate([xpe, xpe]))
                    if kk < N:
                        upe = u_prev[kk][nub:2 * nub]
                        solver.set(kk, "u", np.concatenate([upe, upe]))
                status_b = solver.solve()
                n_restart += 1
                if status_b in (0, 2):
                    mon.update(Jb=solver.get_cost(), Sb=solver.get_cost(slacks_cost_only=True))
                if status_b in (0, 2) and mon["Jb"] < J_a:
                    mon["switch"] = True
                    x_prev = [solver.get(kk, "x") for kk in range(N + 1)]
                    u_prev = [solver.get(kk, "u") for kk in range(N)]
                    n_switch += 1
            u0 = u_prev[0].copy()
            last_ok = True
        else:                    # as the controller: keep the last good plan, restart the warm start
            fails += 1
            last_ok = False
            x_prev = [np.concatenate([x] * nb) for _ in range(N + 1)]
            u_prev = [u_init.copy() for _ in range(N)]
        ms_total = (time.perf_counter() - tic) * 1e3
        if cost_after:           # no restart: the solver still holds the first solution (outside the timing)
            mon.update(Ja=solver.get_cost(), Sa=solver.get_cost(slacks_cost_only=True))

        frames.append(dict(
            t=t, robot=x[0:3].copy(), status=status, ms=solver.get_stats("time_tot") * 1e3,
            ms_total=ms_total, ms_sampling=t_sampling * 1e3,
            obs=[(o.p.copy(), o.v.copy()) for o in obstacles],
            # pessimistic set of node k: whole step k, [t0 + x[10], t0 + x[10] + dt] (lipm_model.py)
            opti=np.array([xx[11 * i_op: 11 * i_op + 3] for xx in x_prev]) if i_op is not None else np.zeros((0, 3)),
            pess=np.array([xx[11 * i_pe: 11 * i_pe + 3] for xx in x_prev]) if i_pe is not None else np.zeros((0, 3)),
            t_start=[x_prev[kk][11 * i_pe + 10] for kk in range(N)] if i_pe is not None else [],
            t_set=[x_prev[kk][11 * i_pe + 10] + u_prev[kk][nub * i_pe + 7] for kk in range(N)] if i_pe is not None else [],
            scenario=sc_frame, mon=mon))

        # apply DT_SUB of the step: LIPM of the OCP with the CoP of u0, obstacles move
        h = min(DT_SUB, t_left)
        c, cd, th, thd = x[0:2].copy(), x[3:5].copy(), x[2], x[5]
        p0, p1 = x[6:8], x[8:10]
        cop = p0 + u0[4] * (p1 - p0)
        tau = 0.0
        while tau < h - 1e-9:
            dt = min(H_SIM, h - tau)
            tau += dt
            ch, sh = math.cosh(w * tau), math.sinh(w * tau)
            c_tau = ch * c + sh / w * cd + (1 - ch) * cop
            for o in obstacles:
                o.update(dt, c_tau)
                min_clear = min(min_clear, clearance(o.p, o.r, c_tau, th + thd * tau, bx, by))
        ch, sh = math.cosh(w * h), math.sinh(w * h)
        F = cfg.robot.m * w**2 * (c - cop)
        f0, f1 = np.array([u0[5] * F[0], u0[6] * F[1]]), np.array([(1 - u0[5]) * F[0], (1 - u0[6]) * F[1]])
        tau_z = ((p0[0] - c[0]) * f0[1] - (p0[1] - c[1]) * f0[0] + (p1[0] - c[0]) * f1[1] - (p1[1] - c[1]) * f1[0])
        x[0:2] = ch * c + sh / w * cd + (1 - ch) * cop
        x[3:5] = w * sh * c + ch * cd - w * sh * cop
        x[2] = th + thd * h
        x[5] = float(np.clip(thd + h / cfg.robot.Iz * tau_z, -1.5, 1.5))
        t += h
        n_iter += 1
        t_left -= h
        if t_left <= 1e-9:       # touchdown: swing feet on the footholds of the last solve
            x[6:10] = u0[0:4]
            stance = 1 - stance
            if last_ok:
                step_T = float(np.clip(u_prev[1][7], cfg.limits.dt_min, cfg.limits.dt_max))
            t_left, new_step = step_T, True
            if noise > 0:
                x[0:2] += rng.normal(0.0, noise, 2)
                x[3:5] += rng.normal(0.0, 2 * noise, 2)


    solve_ms = np.array([f["ms"] for f in frames])
    if verbose:
        print(f"\n{form}, k = {k_safe}: {'GOAL in %.1f s' % t if reached else 'goal NOT reached (%.0f s)' % t_max}, "
              f"min clearance {min_clear:+.3f} m{'  COLLISION' if min_clear < 0 else ''}, failed solves {fails}, "
              f"mean solve {solve_ms.mean() if solve_ms.size else float('nan'):.1f} ms, "
              f"whole MPC iteration {np.mean([f['ms_total'] for f in frames]) if frames else float('nan'):.1f} ms, "
              f"restarts {n_restart}, switches {n_switch}")
    result = dict(formulation=form, reached=reached, time=t if reached else float("nan"), sim_time=t,
                  min_clear=float(min_clear), collided=bool(min_clear < 0), fails=fails,
                  solve_n=int(solve_ms.size),
                  solve_mean_ms=float(solve_ms.mean()) if solve_ms.size else float("nan"),
                  solve_std_ms=float(solve_ms.std()) if solve_ms.size else float("nan"),
                  solve_p95_ms=float(np.percentile(solve_ms, 95)) if solve_ms.size else float("nan"),
                  solve_max_ms=float(solve_ms.max()) if solve_ms.size else float("nan"),
                  restarts=n_restart, switches=n_switch,
                  # whole MPC iteration (Python + acados) and sampling + half-planes of the scenario MPC
                  **{f"{name}_{st}_ms": (float(fn(arr)) if arr.size else float("nan"))
                     for name, arr in (("total", np.array([f["ms_total"] for f in frames])),
                                       ("sampling", np.array([f["ms_sampling"] for f in frames])))
                     for st, fn in (("mean", np.mean), ("std", np.std), ("p95", lambda a: np.percentile(a, 95)),
                                    ("max", np.max))},
                  final_goal_dist=float(np.linalg.norm(goal - x[0:2])), final_pose=[float(v) for v in x[0:3]])
    return frames, obstacles, result


# ---------------- animation ----------------
def animate(cfg, goal, frames, obstacles, speed, save):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    kind, k = cfg.obstacles.margin_kind, cfg.obstacles.safety_factor
    hx, hy = body_size(cfg)       # body box of the obstacle constraints
    allp = np.vstack([f["robot"][None, :2] for f in frames] + [o[0][None] for f in frames for o in f["obs"]] + [goal[None]])
    lo, hi = allp.min(0) - 0.8, allp.max(0) + 0.8

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.plot(*goal, "k*", ms=14)
    trail, = ax.plot([], [], color="0.5", lw=1)
    robot, = ax.plot([], [], color="k", lw=2)
    opti, = ax.plot([], [], "-o", color="#2563d9", ms=3, lw=1.5, label="optimistic plan")
    pess, = ax.plot([], [], "-o", color="#13915e", ms=3, lw=1.5, label="pessimistic plan")
    opti_b = [ax.plot([], [], color="#2563d9", lw=0.7, alpha=0.5)[0] for _ in frames[0]["opti"][1:]]
    pess_b = [ax.plot([], [], color="#13915e", lw=0.7, alpha=0.5)[0] for _ in frames[0]["pess"][1:]]
    N = len(frames[0]["t_set"])
    obs_art = []
    for i, o in enumerate(obstacles):
        disc = plt.Circle((0, 0), o.r, color="#d23c32", alpha=0.85, zorder=5)
        ax.add_patch(disc)
        opt_disc = plt.Circle((0, 0), k * o.r_ocp, fill=False, ls="--", color="#d23c32", lw=1,
                              label="obstacle for the optimistic branch (k r)" if i == 0 else None)
        ax.add_patch(opt_disc)
        sets = [ax.plot([], [], color="#e08a1e", lw=1, alpha=0.9 - 0.6 * kk / N,
                        label="pessimistic set of each step" if i == 0 and kk == 0 else None)[0]
                for kk in range(N)]
        pred, = ax.plot([], [], "o", mfc="none", color="#d23c32", ms=5,
                        label="predicted obstacle y0 + v0 t" if i == 0 else None)
        otrail, = ax.plot([], [], color="#d23c32", lw=0.8, alpha=0.5)
        obs_art.append((disc, opt_disc, sets, pred, otrail))
    # scenario-based MPC: samples of the obstacle, the M kept per node, their half-planes, linearization points
    sc0 = frames[0].get("scenario")
    sc_art = None
    if sc0 is not None and sc0["H"]:
        n_sc = len(sc0["H"])
        n_lines = sum(len(H) for H in sc0["H"][0])
        col = [plt.cm.autumn(kk / max(n_sc - 1, 1)) for kk in range(n_sc)]
        cloud, = ax.plot([], [], ".", color="0.55", ms=2, alpha=0.6, label="obstacle samples (last node)")
        kept = [ax.plot([], [], "o", color=col[kk], ms=3, zorder=6,
                        label="kept scenarios, node 1 (red) ... N (yellow)" if kk == 0 else None)[0] for kk in range(n_sc)]
        lines = [[ax.plot([], [], color=col[kk], lw=0.8, alpha=0.7,
                          label="scenario half-planes (fixed lines)" if kk == 0 and j == 0 else None)[0]
                  for j in range(n_lines)] for kk in range(n_sc)]
        xh, = ax.plot([], [], "x", color="k", ms=5, label="linearization points (previous plan)")
        sc_art = (cloud, kept, lines, xh)
        opti.set_label("plan (scenario)")
    # legend only for what is drawn: no pessimistic branch (naive, scenario), no pessimistic sets
    if not len(frames[0]["pess"]):
        pess.set_label("_nolegend_")
    if not len(frames[0]["t_set"]):
        for _, _, _, pred, _ in obs_art:
            pred.set_label("_nolegend_")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
    title = ax.set_title("")

    def draw(i):
        f = frames[i]
        c, th = f["robot"][:2], f["robot"][2]
        trail.set_data([g["robot"][0] for g in frames[:i + 1]], [g["robot"][1] for g in frames[:i + 1]])
        cl = min([clearance(p, o.r, c, th, hx, hy) for (p, _), o in zip(f["obs"], obstacles)], default=np.inf)
        robot.set_data(*body(c, th, hx, hy).T)
        robot.set_color("#c62828" if cl < 0 else "k")
        opti.set_data(f["opti"][:, 0], f["opti"][:, 1])
        pess.set_data(f["pess"][:, 0], f["pess"][:, 1])
        for ln, q in zip(opti_b, f["opti"][1:]):
            ln.set_data(*body(q[:2], q[2], hx, hy).T)
        for ln, q in zip(pess_b, f["pess"][1:]):
            ln.set_data(*body(q[:2], q[2], hx, hy).T)
        for (p, v), o, (disc, opt_disc, sets, pred, otrail) in zip(f["obs"], obstacles, obs_art):
            disc.center = opt_disc.center = p
            for ln, t0, ts in zip(sets, f["t_start"], f["t_set"]):
                P = set_polygon(kind, k, o, p, v, t0, ts)
                ln.set_data(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]])
            pred.set_data([p[0] + v[0] * ts for ts in f["t_set"]], [p[1] + v[1] * ts for ts in f["t_set"]])
            otrail.set_data([g["obs"][obstacles.index(o)][0][0] for g in frames[:i + 1]],
                            [g["obs"][obstacles.index(o)][0][1] for g in frames[:i + 1]])
        if sc_art is not None and f.get("scenario"):
            cloud, kept, lines, xh = sc_art
            scf = f["scenario"]
            if scf["cloud"] is not None:
                cloud.set_data(scf["cloud"][:, 0], scf["cloud"][:, 1])
            X = np.array(scf["xhat"])
            xh.set_data(X[:, 0], X[:, 1])
            for kk, (Hk, Kk) in enumerate(zip(scf["H"], scf["kept"])):
                K = np.vstack(Kk) if Kk else np.zeros((0, 2))
                kept[kk].set_data(K[:, 0], K[:, 1])
                H = np.vstack(Hk) if Hk else np.zeros((0, 3))
                for ln, (ax_, ay_, bb) in zip(lines[kk], H):
                    a_ = np.array([ax_, ay_])
                    q0 = X[kk] + (bb - a_ @ X[kk]) * a_          # point of the line closest to x_hat
                    d_ = np.array([-ay_, ax_]) * 0.45
                    ln.set_data([q0[0] - d_[0], q0[0] + d_[0]], [q0[1] - d_[1], q0[1] + d_[1]])
        title.set_text(f"{formulation(cfg)}, k = {k}   t = {f['t']:5.2f} s   clearance {cl:+.2f} m   "
                       f"solver status {f['status']}   {f['ms']:.0f} ms")
        title.set_color("#c62828" if cl < 0 else "k")
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=DT_SUB * 1000 / speed, repeat=True)
    if save:
        print(f"writing {save} ...")
        anim.save(save, writer="pillow", fps=int(round(speed / DT_SUB)))
    plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", type=float, nargs=2, default=[1.0, 0.2], metavar=("X", "Y"))
    ap.add_argument("--t-max", type=float, default=30.0, help="s of simulation at most")
    ap.add_argument("--noise", type=float, default=0.0, help="m, std of the CoM tracking error at each touchdown")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
    ap.add_argument("--save", default=None, help="also write the animation to this .gif")
    ap.add_argument("--config", default=os.path.join(HERE, "..", "config", "config.yaml"))
    ap.add_argument("--record", default=None,
                    help="write the paths of robot and obstacles to this .json (compare_sim_paths.py)")
    ap.add_argument("--note", default=None, help="label of the run in the comparison (default: the formulation)")
    ap.add_argument("--no-anim", action="store_true", help="no animation window (e.g. only --record)")
    ap.add_argument("--bench", nargs=3, default=None, metavar=("SCENARIO", "N_OBS", "RUN"),
                    help="run RUN of the benchmark (benchmark_scenarios.py, seed of --bench-seed): start, goal, "
                         "obstacles and N_OBS_MAX = N_OBS replace those of config.yaml (--goal ignored)")
    ap.add_argument("--bench-seed", type=int, default=0)
    ap.add_argument("--formulation", choices=FORMULATIONS, default=None,
                    help="default: obstacles.formulation of config.yaml")
    ap.add_argument("--monitor", default=None, metavar="FILE",
                    help="plot of cost, slacks and branches over time to FILE (.png, also .pdf); 'show' = window")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config))
    goal = np.array(args.goal)
    if args.formulation:
        raw["obstacles"]["formulation"] = args.formulation
    if args.bench:
        from benchmark_scenarios import apply_run, sample_run
        sc, n_obs, run = args.bench[0], int(args.bench[1]), int(args.bench[2])
        h = raw["obstacle_types"]["human"]
        rd = sample_run(sc, n_obs, args.bench_seed, run, h["radius"], h["y_dot_max"], h["a_max"])
        apply_run(raw, rd, n_obs)
        goal = np.array(rd["goal"])
        print(f"benchmark {sc}, {n_obs} obstacles, run {run} (seed {args.bench_seed}): start {rd['start']}, "
              f"goal {rd['goal']}")
    cfg = Cfg(raw)
    frames, obstacles, result = simulate(cfg, goal, args.t_max, args.noise, args.seed)
    if args.record:
        record(args.record, raw, goal, frames, result, args.note)
    if args.monitor:
        monitor_plot(cfg, frames, obstacles, result, args.monitor)
    if not args.no_anim:
        animate(cfg, goal, frames, obstacles, args.speed, args.save)


def monitor_plot(cfg, frames, obstacles, result, path):
    """Cost and branches over time: total cost of the first solve (A) and of the restart (B, optimistic branch
    started on the pessimistic plan), slack cost, agreement of the separating lines of the two branches
    (min a_op . a_pe, < 0: opposite sides of an obstacle), distance between the two CoM plans, robot clearance."""
    import matplotlib
    if path != "show":
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([f["t"] for f in frames])
    m = {k: np.array([f["mon"][k] for f in frames], float) for k in ("Ja", "Sa", "Jb", "Sb", "dot_min")}
    rs = np.array([f["mon"]["restart"] for f in frames])
    sw = np.array([f["mon"]["switch"] for f in frames])
    gap_max = np.array([np.max(np.linalg.norm(f["opti"][:, 0:2] - f["pess"][:, 0:2], axis=1))
                        if len(f["opti"]) and len(f["pess"]) else np.nan for f in frames])
    gap_end = np.array([np.linalg.norm(f["opti"][-1, 0:2] - f["pess"][-1, 0:2])
                        if len(f["opti"]) and len(f["pess"]) else np.nan for f in frames])
    bx, by = body_size(cfg)
    clear = np.array([min([clearance(op, o.r, f["robot"][0:2], f["robot"][2], bx, by)
                           for (op, _), o in zip(f["obs"], obstacles)] or [np.nan]) for f in frames])

    fig, ax = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    ax[0].semilogy(t, m["Ja"], color="#1f77b4", lw=1.2, label="J A (first solve)")
    if rs.any():
        ax[0].semilogy(t[rs], m["Jb"][rs], "o", ms=4, mfc="none", color="#d62728", label="J B (restart)")
    ax[0].set_ylabel("cost")
    ax[1].semilogy(t, np.maximum(m["Sa"], 1e-9), color="#1f77b4", lw=1.2, label="slack cost A")
    if rs.any():
        ax[1].semilogy(t[rs], np.maximum(m["Sb"][rs], 1e-9), "o", ms=4, mfc="none", color="#d62728", label="slack cost B")
    ax[1].set_ylabel("slack cost")
    ax[2].plot(t, m["dot_min"], color="#2ca02c", lw=1.2, label="min a_op . a_pe")
    ax[2].axhline(0.0, color="k", lw=0.8)
    ax[2].set_ylim(-1.1, 1.1)
    ax[2].set_ylabel("lines agreement")
    ax[3].plot(t, gap_max, color="#9467bd", lw=1.2, label="max over the nodes")
    ax[3].plot(t, gap_end, color="#9467bd", lw=1.0, ls="--", label="last node")
    ax[3].set_ylabel("|c_op - c_pe| [m]")
    ax[4].plot(t, clear, color="#ff7f0e", lw=1.2, label="robot - obstacles")
    ax[4].axhline(0.0, color="k", lw=0.8)
    ax[4].set_ylabel("clearance [m]")
    ax[4].set_xlabel("t [s]")
    for a in ax:
        for ts in t[rs & ~sw]:
            a.axvline(ts, color="#d62728", lw=0.5, alpha=0.25)
        for ts in t[sw]:
            a.axvline(ts, color="#d62728", lw=1.2, alpha=0.8)
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8)
    form = result.get("formulation", "")
    fig.suptitle(f"{form}: restarts {result.get('restarts', 0)} (thin red), switches {result.get('switches', 0)} (thick red), "
                 f"{'GOAL %.1f s' % result['time'] if result['reached'] else 'NO GOAL'}")
    fig.tight_layout()
    if path == "show":
        plt.show()
    else:
        fig.savefig(path, dpi=150)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        print(f"monitor: {path}")
    plt.close(fig)


def record(path, raw, goal, frames, result, note=None):
    """Paths of one run for compare_sim_paths.py: robot CoM and yaw, obstacles (t, x, y), goal, outcome, config."""
    t = [f["t"] for f in frames] + [result["sim_time"]]
    robot = [f["robot"].tolist() for f in frames] + [result["final_pose"]]
    n_obs = len(frames[0]["obs"]) if frames else 0
    obs = [[[f["t"], *f["obs"][i][0].tolist()] for f in frames] for i in range(n_obs)]
    inst = (raw["obstacles"].get("instances") or [{}])[0]
    data = dict(note=note or result["formulation"], formulation=result["formulation"], goal=goal.tolist(),
                start=robot[0][:2] if robot else None, obstacle_speed=float(inst.get("speed", 0.0)),
                outcome="success" if result["reached"] else "failed", result=result,
                path=dict(t=t, x=[r[0] for r in robot], y=[r[1] for r in robot], yaw=[r[2] for r in robot]),
                obs=obs, config=raw)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"paths written to {path}")


if __name__ == "__main__":
    main()
