#!/usr/bin/env python3
"""Scenarios of the benchmark: a run is fully defined by (scenario, n_obs, seed, run).

Every obstacle respects the bounds of the OCP model (|v| <= y_dot_max, |a| <= a_max of obstacle_types.human): the
benchmark is "in model", the pessimistic sets are never violated by construction.

NESTED sampling: the robot (start, goal) of a run comes from rng(seed, scenario, run), obstacle i from
rng(seed, scenario, run, i + 1). The obstacles do not depend on n_obs, so run k with N obstacles = run k with N - 1
obstacles + obstacle N - 1: along the N axis only the added obstacles change.

  circular  goal (1.0, 0.2); robot start U in the 7 x 7 m square centred in the goal; obstacle i on a circle centred
            in the goal: radius U(0.45, 2.0) m, start angle U(0, 2pi), direction cw / ccw (1/2 each),
            speed U(0.2, 1.0) m/s capped at sqrt(a_max R) (centripetal acceleration v^2 / R <= a_max).
            Start angle resampled until the obstacle centre is >= 0.8 m from the robot start.
  crossing  robot (0, 0) -> goal (6, 0). Obstacle i crosses the lane at x_c U(1.5, 5.0), upwards or downwards
            (1/2 each), heading +-U(0, 20) deg from the perpendicular, constant speed U(0.4, 1.0) m/s.
            It reaches the lane at t_c = x_c / 1.1 + U(-1.0, 1.0) s (1.1 m/s ~ cruise speed of the robot: robot and
            obstacle meet there, +- 1 s), so it starts at (x_c, 0) - v t_c and walks straight forever.
  arena     box [-2.5, 2.5] x [-2.5, 2.5]; robot (-2.5, U(-1.5, 1.5)) -> goal (2.5, U(-1.5, 1.5)).
            Obstacle i: type "random" of sim_animate.py, start U in the box, >= 1.0 m from the robot start and
            >= 0.5 m from the goal; speed cap U(0.6, 1.0) m/s, initial velocity random direction, speed in
            [0.3 cap, cap]; acceleration a_max in a random direction (U-turn with probability 0.4) changed every
            U(0.5, 1.5) s; a_max towards the centre when it leaves the box.
  ambush    robot (0, 0) -> goal (6, 0). Obstacle i walks at U(0.3, 0.7) m/s:
              lane (1/2): from (U(3.0, 6.0), +-U(0.7, 1.3)) towards -x, parallel to the lane of the robot
              side (1/2): from (U(2.0, 4.5), +-U(1.5, 2.5)) towards the lane, perpendicular to it
            when the robot CoM is closer than d_trig U(1.0, 2.0) m it lunges at the robot for t_lunge U(1.0, 2.0) s
            (desired velocity y_dot_max towards the robot, |dv/dt| <= a_max), then goes on straight at its speed.
"""
import math

import numpy as np

SCENARIOS = ("circular", "crossing", "arena", "ambush")
_ID = {s: i for i, s in enumerate(SCENARIOS)}
V_CRUISE = 1.1          # m/s, cruise speed of the robot (free walk: 5 m in 5.5 s)


def _rng(seed, scenario, run, *more):
    return np.random.default_rng([seed, _ID[scenario], run, *more])


def _unit(a):
    return np.array([math.cos(a), math.sin(a)])


def sample_run(scenario, n_obs, seed, run, r_obs=0.2, v_max=1.0, a_max=1.0):
    """dict(start, theta, goal, instances): instances = obstacles.instances of config.yaml (sim_animate.Obstacle)."""
    if scenario not in SCENARIOS:
        raise SystemExit(f"scenario '{scenario}' unknown: {' | '.join(SCENARIOS)}")
    rr = _rng(seed, scenario, run)
    base = dict(r_obs=r_obs, y_dot_max=v_max, a_max=a_max)
    base["class"] = "human"
    obs = []

    if scenario == "circular":
        goal = np.array([1.0, 0.2])
        start = goal + rr.uniform(-3.5, 3.5, 2)
        while np.linalg.norm(start - goal) < 0.5:
            start = goal + rr.uniform(-3.5, 3.5, 2)
        for i in range(n_obs):
            ro = _rng(seed, scenario, run, i + 1)
            R = ro.uniform(0.45, 2.0)
            v = min(ro.uniform(0.2, v_max), math.sqrt(a_max * R))
            cw = bool(ro.uniform() < 0.5)
            p = goal + R * _unit(ro.uniform(0, 2 * math.pi))
            while np.linalg.norm(p - start) < 0.8:
                p = goal + R * _unit(ro.uniform(0, 2 * math.pi))
            obs.append(dict(type="circular", pos=p.tolist(), center=goal.tolist(), speed=v, clockwise=cw, **base))

    elif scenario == "crossing":
        start, goal = np.array([0.0, 0.0]), np.array([6.0, 0.0])
        for i in range(n_obs):
            ro = _rng(seed, scenario, run, i + 1)
            xc = ro.uniform(1.5, 5.0)
            up = ro.uniform() < 0.5
            head = (math.pi / 2 if up else -math.pi / 2) + math.radians(ro.uniform(-20.0, 20.0))
            v = ro.uniform(0.4, v_max)
            tc = max(xc / V_CRUISE + ro.uniform(-1.0, 1.0), 0.0)
            vel = v * _unit(head)
            p = np.array([xc, 0.0]) - vel * tc
            obs.append(dict(type="linear", pos=p.tolist(), vel=vel.tolist(), speed=v, **base))

    elif scenario == "arena":
        box = [-2.5, 2.5, -2.5, 2.5]
        start, goal = np.array([-2.5, rr.uniform(-1.5, 1.5)]), np.array([2.5, rr.uniform(-1.5, 1.5)])
        for i in range(n_obs):
            ro = _rng(seed, scenario, run, i + 1)
            while True:
                p = ro.uniform([box[0] + r_obs, box[2] + r_obs], [box[1] - r_obs, box[3] - r_obs])
                if np.linalg.norm(p - start) >= 1.0 and np.linalg.norm(p - goal) >= 0.5:
                    break
            obs.append(dict(type="random", pos=p.tolist(), speed=ro.uniform(0.6, v_max), box=box,
                            turn_time=[0.5, 1.5], p_reverse=0.4, seed=int(ro.integers(1 << 31)), **base))

    else:   # ambush
        start, goal = np.array([0.0, 0.0]), np.array([6.0, 0.0])
        for i in range(n_obs):
            ro = _rng(seed, scenario, run, i + 1)
            side = 1.0 if ro.uniform() < 0.5 else -1.0
            if ro.uniform() < 0.5:     # lane: parallel to the robot, towards it
                p, d = np.array([ro.uniform(3.0, 6.0), side * ro.uniform(0.7, 1.3)]), np.array([-1.0, 0.0])
            else:                      # side: perpendicular, towards the lane
                p, d = np.array([ro.uniform(2.0, 4.5), side * ro.uniform(1.5, 2.5)]), np.array([0.0, -side])
            obs.append(dict(type="ambush", pos=p.tolist(), dir=d.tolist(), speed=ro.uniform(0.3, 0.7),
                            d_trig=ro.uniform(1.0, 2.0), t_lunge=ro.uniform(1.0, 2.0), **base))

    theta = math.atan2(goal[1] - start[1], goal[0] - start[0])
    return dict(start=start.tolist(), theta=theta, goal=goal.tolist(), instances=obs)


def apply_run(raw, run_def, n_obs):
    """Writes the run into the dict of config.yaml: robot start / yaw, obstacles, N_OBS_MAX = n_obs (>= 1)."""
    raw["robot"]["x_init"] = list(run_def["start"])
    raw["robot"]["theta_init"] = float(run_def["theta"])
    raw["obstacles"]["instances"] = run_def["instances"]
    raw["obstacles"]["N_OBS_MAX"] = max(int(n_obs), 1)
    return raw
