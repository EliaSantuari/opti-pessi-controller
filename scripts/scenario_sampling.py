"""Scenario-based MPC (de Groot et al., "Scenario-Based Trajectory Optimization in Uncertain Dynamic Environments",
RA-L 2021): samples of the obstacle and linearized scenario constraints (half-planes) for each node of the OCP.

Uncertainty model of the obstacle (bounded acceleration, the same bounds a_max, v_max of the pessimistic sets):
from the measured y0, v0 the obstacle moves with a CONSTANT acceleration a drawn uniformly in the disc |a| <= a_max,
the speed saturates at v_max. The samples of every node are drawn independently (Assumption 2 of the paper),
from an offline batch of standard samples (unit disc) scaled online (Sec. V, eq. 20), the same batch at every solve.

Node k of the OCP (step k, [t_start, t_end]): samples at t_start and t_end, linearized around x_hat, the CoM of the
previous plan at the end of the step (eq. 7a):
    A = (delta - x_hat) / |delta - x_hat|,   b = A^T delta - r       (robot point q safe if A^T q <= b)
the M samples closest to x_hat are kept (Sec. V: the closest scenarios span the free-space polytope).

Sample size S from the risk eps, the confidence beta and the support bound s_bar (eq. 6 / 10 with a constant eps):
    beta >= sum_{i=0}^{s_bar-1} C(S, i) eps^i (1 - eps)^(S-i)
With R discarded samples (Theorem 2 of the paper: the R samples farthest from the mean of the distribution are
removed before choosing the M closest), sampling-and-discarding bound (Campi, Garatti, JOTA 2011):
    beta >= C(R + s_bar - 1, R) sum_{i=0}^{R+s_bar-1} C(S, i) eps^i (1 - eps)^(S-i)
"""
import math

import numpy as np

GHOST_HALFPLANE = (0.0, 0.0, 1e3)     # A = 0, b = 1000: never active (empty slot)


def sample_size(eps, beta, s_bar, R=0):
    """Smallest S such that C(R+s_bar-1, R) sum_{i<R+s_bar} C(S,i) eps^i (1-eps)^(S-i) <= beta (R = 0: no discarding)."""
    log_c = math.lgamma(R + s_bar) - math.lgamma(R + 1) - math.lgamma(s_bar)
    S = s_bar + R
    while True:
        # log of each term, summed with log-sum-exp (S up to 1e5 without overflow)
        logs = [math.lgamma(S + 1) - math.lgamma(i + 1) - math.lgamma(S - i + 1) + i * math.log(eps)
                + (S - i) * math.log1p(-eps) for i in range(R + s_bar)]
        m = max(logs)
        if log_c + m + math.log(sum(math.exp(v - m) for v in logs)) <= math.log(beta):
            return S
        S += max(1, S // 100)


class ScenarioSampler:
    """Offline batch of standard samples (uniform in the unit disc), one independent set per node and per time of
    the node (start, end of the step), and the half-planes of each node."""

    def __init__(self, N, S, M, seed=0, R=0, sigma=0.0):
        rng = np.random.default_rng(seed)
        if sigma > 0.0:       # TEMPORARY: Gaussian acceleration (std sigma * a_max per axis) truncated to |a| <= a_max
            z = rng.normal(0.0, sigma, (N, 2, S, 2))
            out = np.linalg.norm(z, axis=-1) > 1.0
            while out.any():                                     # rejection: redraw the samples outside the disc
                z[out] = rng.normal(0.0, sigma, (int(out.sum()), 2))
                out = np.linalg.norm(z, axis=-1) > 1.0
            self.z = z
        else:
            rad = np.sqrt(rng.uniform(0.0, 1.0, (N, 2, S)))      # uniform in the disc
            ang = rng.uniform(0.0, 2 * math.pi, (N, 2, S))
            self.z = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)     # (N, 2, S, 2)
        self.N, self.S, self.M, self.R = N, S, M, R

    @staticmethod
    def positions(y0, v0, acc, t, v_max):
        """Positions at time t with constant acceleration acc (S, 2) from y0, v0, speed saturated at v_max."""
        v0 = np.asarray(v0, float)
        sp = np.linalg.norm(v0)
        if sp > v_max:
            v0 = v0 * v_max / sp
        if t <= 0.0:
            return np.repeat(np.asarray(y0, float)[None], len(acc), 0)
        # saturation instant: |v0 + a tau| = v_max  ->  |a|^2 tau^2 + 2 (v0.a) tau + |v0|^2 - v_max^2 = 0
        aa = np.sum(acc * acc, 1)
        va = acc @ v0
        cc = v0 @ v0 - v_max**2                                  # <= 0
        disc = np.maximum(va**2 - aa * cc, 0.0)
        tau = np.where(aa > 1e-12, (-va + np.sqrt(disc)) / np.maximum(aa, 1e-12), np.inf)
        tau = np.minimum(tau, t)[:, None]
        v_sat = v0 + acc * tau
        return y0 + v0 * tau + 0.5 * acc * tau**2 + v_sat * (t - tau)

    def node_samples(self, k, y0, v0, t_start, t_end, a_max, v_max):
        """Samples of node k at t_start and at t_end, each without its R samples farthest from its mean
        (discarding of Theorem 2): (2 (S - R), 2)."""
        out = []
        for j, t in enumerate((t_start, t_end)):
            P = self.positions(y0, v0, a_max * self.z[k, j], t, v_max)
            if self.R > 0:
                d = np.sum((P - P.mean(0))**2, 1)
                P = P[np.argpartition(d, len(P) - self.R - 1)[:len(P) - self.R]]
            out.append(P)
        return np.vstack(out)

    def halfplanes(self, samples, x_hat, r):
        """The M half-planes (A_x, A_y, b) of the samples closest to x_hat (eq. 7a) and the kept samples."""
        d = samples - x_hat
        dist = np.linalg.norm(d, axis=1)
        keep = np.argpartition(dist, self.M - 1)[:self.M]
        A = d[keep] / np.maximum(dist[keep], 1e-6)[:, None]
        b = np.sum(A * samples[keep], 1) - r
        return np.column_stack([A, b]), samples[keep]
