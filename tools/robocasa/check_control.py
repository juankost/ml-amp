#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Check 4: how the robot tracks AMP's actions through the adapter, measured on the sim.

Arm and torso: step responses and a minimum-jerk ramp sent as per-step joint targets, fitted with
the robot server's own first-order lag (executor.Tracker: q' = a q + (1 - a) u, tau = -dt / ln a)
and the tracking residuals. Base: per-step base_pose_delta along a straight move and a turn, the
lag and the final error. Gripper: close and open in free air, the readings and their timing.

    tools/robocasa/run.sh check_control.py [--task robocasa365_OpenDrawer]
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import out_dir, write

from amp.benchmarks import capgym
from amp.robot_server.executor import TRACK_FIT_MAX_RAD, TRACK_FIT_MIN_RAD
from amp.robots.capgym import embodiment_robocasa as ER
from amp.robots.capgym import official_robocasa as O


def fit_tau(us, qs, dt: float, lo: float = TRACK_FIT_MIN_RAD, hi: float = TRACK_FIT_MAX_RAD):
    """The Tracker's fit: a = 1 - sum(x y) / sum(x x) over steps with lo < |x| < hi, x = u - q_prev,
    y = q_now - q_prev; (tau_s, a, samples)."""
    us, qs = np.asarray(us), np.asarray(qs)
    x = us[1:] - qs[:-1]
    y = qs[1:] - qs[:-1]
    m = (np.abs(x) > lo) & (np.abs(x) < hi)
    if not m.any():
        return None, None, 0
    a = 1.0 - float((x[m] * y[m]).sum() / (x[m] * x[m]).sum())
    tau = -dt / np.log(a) if 0.0 < a < 1.0 else None
    return tau, a, int(m.sum())


def minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Driver:
    def __init__(self, ad):
        self.ad = ad
        f = ad.observe()
        self.q = f.q.copy()
        self.g = 0.0

    def step(self, arm=None, torso=None, base=(0.0, 0.0, 0.0), g=None):
        arm = self.q[:7] if arm is None else np.asarray(arm)
        torso = self.q[7:8] if torso is None else np.atleast_1d(torso)
        self.g = self.g if g is None else g
        self.ad.apply(np.r_[base, torso, arm, self.g])
        f = self.ad.observe()
        return f

    def hold(self, n, arm, torso):
        for _ in range(n):
            f = self.step(arm, torso)
        return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="robocasa365_OpenDrawer")
    a = ap.parse_args()
    t = capgym.robocasa_tasks()[a.task]
    ad = O.RobocasaAdapter(tasks={a.task: t})
    ad.load(a.task)
    ad.reset(0)
    dt = ad.control_dt()
    drv = Driver(ad)
    q0 = drv.q[:7].copy()
    h0 = drv.q[7:8].copy()
    out: dict = {"task": a.task, "dt": dt, "arm_kp": ER.ARM_KP, "torso_kp": ER.TORSO_KP,
                 "base_gain": O.BASE_GAIN}

    hold = drv.hold(20, q0, h0)
    out["hold_offset_rad"] = np.abs(hold.q[:7] - q0).round(6).tolist()

    us, qs = [q0.copy()], [hold.q[:7].copy()]
    delta = np.array([0.1, -0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    for k in range(40):
        u = q0 + (delta if k < 20 else 0.0)
        f = drv.step(u, h0)
        us.append(u)
        qs.append(f.q[:7].copy())
    tau, alpha, n = fit_tau(us, qs, dt)
    per = [fit_tau(np.asarray(us)[:, [j]], np.asarray(qs)[:, [j]], dt)[0] for j in range(7)]
    resp = np.asarray(qs)[1:21] - q0
    t63 = [int(np.argmax(np.abs(resp[:, j]) >= 0.632 * abs(delta[j]))) + 1 for j in range(7)]
    out["arm_step"] = {"delta_rad": delta.tolist(), "tau_s_pooled": tau, "alpha": alpha,
                       "samples": n, "tau_s_per_joint": per,
                       "steps_to_63pct": t63, "overshoot_rad": float(
                           np.max(np.abs(resp) - np.abs(delta), initial=0.0)),
                       "final_error_rad": np.abs(np.asarray(qs)[20] - (q0 + delta)).round(5).tolist()}

    drv.hold(20, q0, h0)
    us, qs = [], []
    T = 40
    d2 = np.array([0.3, -0.3, 0.3, 0.3, -0.3, 0.3, 0.3])
    f = ad.observe()
    qs.append(f.q[:7].copy())
    us.append(q0.copy())
    for k in range(1, T + 25):
        u = q0 + d2 * minjerk(min(1.0, k / T))
        f = drv.step(u, h0)
        us.append(u)
        qs.append(f.q[:7].copy())
    us, qs = np.asarray(us), np.asarray(qs)
    tau_r, alpha_r, n_r = fit_tau(us, qs, dt)
    lag = np.abs(us[1:T + 1] - qs[1:T + 1])
    out["arm_minjerk_ramp"] = {"delta_rad": d2.tolist(), "duration_s": T * dt,
                               "tau_s_pooled": tau_r, "alpha": alpha_r, "samples": n_r,
                               "max_lag_rad": lag.max(axis=0).round(4).tolist(),
                               "rms_lag_rad": float(np.sqrt((lag**2).mean())),
                               "settled_error_rad": np.abs(us[-1] - qs[-1]).round(5).tolist()}

    drv.hold(20, q0, h0)
    us, hs = [h0.copy()], [ad.observe().q[7:8].copy()]
    for k in range(40):
        u = h0 + (0.1 if k < 25 else 0.0)
        f = drv.step(q0, u)
        us.append(u)
        hs.append(f.q[7:8].copy())
    tau_t, alpha_t, n_t = fit_tau(us, hs, dt, lo=1e-4, hi=0.5)
    out["torso_step"] = {"delta_m": 0.1, "tau_s": tau_t, "alpha": alpha_t, "samples": n_t,
                         "final_error_m": float(abs(hs[25][0] - (h0[0] + 0.1))),
                         "trace_m": np.asarray(hs)[:, 0].round(4).tolist()}

    drv.hold(20, q0, h0)
    us, hs = [h0.copy()], [ad.observe().q[7:8].copy()]
    for k in range(1, T + 15):
        u = h0 + 0.05 * minjerk(min(1.0, k / 30))
        f = drv.step(q0, u)
        us.append(u)
        hs.append(f.q[7:8].copy())
    tau_tr, alpha_tr, n_tr = fit_tau(us, hs, dt, lo=1e-4, hi=0.5)
    lag_t = np.abs(np.asarray(us) - np.asarray(hs))[:, 0]
    out["torso_minjerk_ramp"] = {"delta_m": 0.05, "duration_s": 30 * dt, "tau_s": tau_tr,
                                 "alpha": alpha_tr, "samples": n_tr,
                                 "max_lag_m": float(lag_t.max()),
                                 "settled_error_m": float(lag_t[-1])}

    drv.hold(20, q0, h0)
    ad.idle()
    start = ad._base.pose(ad.base_q())
    cmd = start.copy()
    xs, cmds = [start.copy()], [cmd.copy()]
    plan = [(-0.01, 0.0, 0.0)] * 20 + [(0.0, 0.0, 0.0)] * 15 + [(0.0, 0.0, 0.02)] * 15 + \
        [(0.0, 0.0, 0.0)] * 15 + [(0.0, 0.01, 0.0)] * 10 + [(0.0, 0.0, 0.0)] * 15
    for d in plan:
        c, s = np.cos(cmd[2]), np.sin(cmd[2])
        cmd = cmd + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        drv.step(q0, h0, base=d)
        xs.append(ad._base.pose(ad.base_q()))
        cmds.append(cmd.copy())
    xs, cmds = np.asarray(xs), np.asarray(cmds)
    e = cmds - xs
    tau_b, alpha_b, n_b = fit_tau(cmds[:, :2], xs[:, :2], dt, lo=1e-4, hi=0.5)
    out["base"] = {"plan": "20 x dx -1 cm, hold 15, 15 x dyaw +0.02 rad, hold 15, 10 x dy +1 cm, "
                           "hold 15 (per-step base_pose_delta)",
                   "max_lag_xy_m": float(np.hypot(e[:, 0], e[:, 1]).max()),
                   "max_lag_yaw_rad": float(np.abs(e[:, 2]).max()),
                   "final_error_xy_m": float(np.hypot(*e[-1, :2])),
                   "final_error_yaw_rad": float(abs(e[-1, 2])), "tau_s_xy": tau_b,
                   "alpha_xy": alpha_b, "samples": n_b,
                   "travel_m": float(np.hypot(*(xs[-1, :2] - xs[0, :2])))}
    out["base"]["contacts_during_move"] = list(ad.observe().body_contacts or ())

    readings = []
    for k in range(30):
        f = drv.step(q0, h0, g=1.0)
        readings.append(f.grippers[ER.HAND])
    opening = []
    for k in range(30):
        f = drv.step(q0, h0, g=0.0)
        opening.append(f.grippers[ER.HAND])
    r = np.asarray(readings)
    o = np.asarray(opening)
    out["gripper"] = {"close_readings": r.round(4).tolist(), "closed_empty": float(r[-1]),
                      "steps_to_95pct_closed": int(np.argmax(r >= 0.95 * r[-1])) + 1,
                      "open_readings": o.round(4).tolist(), "open_final": float(o[-1]),
                      "steps_to_open_5pct": int(np.argmax(o <= 0.05 + o[-1])) + 1}
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, {kk: vv for kk, vv in v.items() if "trace" not in kk and "readings" not in kk})
        else:
            print(k, v)
    write(out_dir("control") / "control.json", out)
    ad.close()


if __name__ == "__main__":
    main()
