#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Check 2: FK of the exported robot description (AMP's geometry) against MuJoCo's own poses of
gripper0_right_eef and its grip site, over random arm, torso and base configurations; the frame the
adapter observes (ee, T_world_base) against the same.

    tools/robocasa/run.sh check_kinematics.py [--task robocasa365_OpenDrawer] [--n 20]
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
from _common import out_dir, write

from amp.benchmarks import capgym
from amp.geometry.embodiment import Embodiment
from amp.robots.capgym import embodiment_robocasa as ER
from amp.robots.capgym import official_robocasa as O


def err(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(position error mm, rotation error deg) between two 4x4 poses."""
    dp = float(np.linalg.norm(A[:3, 3] - B[:3, 3])) * 1e3
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0
    return dp, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def quat_mat(wxyz) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(wxyz, dtype=np.float64))
    return R.reshape(3, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="robocasa365_OpenDrawer")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = capgym.robocasa_tasks()[a.task]
    ad = O.RobocasaAdapter(tasks={a.task: t})
    ad.load(a.task)
    ad.reset(0)
    desc, meshes = ad.robot_description()
    blobs = {f"{k}/{n}": a for n, vf in meshes.items() for k, a in zip(("verts", "faces"), vf)}
    emb = Embodiment(ad.spec, desc, blobs)
    rs = ad.rs
    m, d = rs.sim.model._model, rs.sim.data._data
    ids = ad._joint_ids()
    rng = np.random.default_rng(a.seed)
    lo, hi = np.array(ER.Q_MIN), np.array(ER.Q_MAX)
    rows = []
    base0 = d.qpos[ids["base"]].copy()
    for i in range(a.n):
        q = lo + (hi - lo) * rng.uniform(0.1, 0.9, 7)
        h = rng.uniform(*ER.TORSO_MIN, *ER.TORSO_MAX) if i else 0.0
        b = base0 + (np.r_[rng.uniform(-0.5, 0.5, 2), rng.uniform(-np.pi, np.pi)] if i else 0.0)
        d.qpos[ids["arm"]], d.qpos[ids["torso"]], d.qpos[ids["base"]] = q, h, b
        mujoco.mj_forward(m, d)
        body = lambda n: O._pose(d.xpos[rs.sim.model.body_name2id(n)],  # noqa: E731
                                 d.xmat[rs.sim.model.body_name2id(n)])
        T_wr, T_we = body(ER.ROOT), body(ER.EE_LINK)
        site = rs.sim.model.site_name2id("gripper0_right_grip_site")
        T_ws = O._pose(d.site_xpos[site], d.site_xmat[site])
        emb.set_group_q(ER.TORSO_GROUP, [h])
        T_re = emb.ee_pose(q)
        links = emb.link_poses(np.r_[q, h])
        frame = ad.observe()
        T_obs = np.eye(4)
        T_obs[:3, :3], T_obs[:3, 3] = quat_mat(frame.ee[ER.HAND][1]), frame.ee[ER.HAND][0]
        truth = np.linalg.inv(T_wr) @ T_we
        rows.append({
            "q": q.round(4).tolist(), "torso": float(h), "base_offset": (b - base0).round(4).tolist(),
            "fk_ee_vs_mujoco": err(T_re, truth),
            "fk_link_tree_vs_mujoco": err(links[ER.EE_LINK], truth),
            "fk_world_vs_mujoco_site": err(T_wr @ T_re, T_ws),
            "observed_ee_vs_mujoco": err(T_obs, truth),
            "observed_T_world_base_vs_mujoco": err(frame.T_world_base, T_wr),
            "observed_q_matches": bool(np.allclose(frame.q, np.r_[q, h]))})
    keys = [k for k in rows[0] if k.endswith(("mujoco", "mujoco_site"))]
    summary = {k: {"max_mm": max(r[k][0] for r in rows), "max_deg": max(r[k][1] for r in rows)}
               for k in keys}
    summary["observed_q_matches"] = all(r["observed_q_matches"] for r in rows)
    summary["pass_1mm_0.5deg"] = all(v["max_mm"] <= 1.0 and v["max_deg"] <= 0.5
                                     for k, v in summary.items() if isinstance(v, dict))
    summary["configs"] = len(rows)
    for k, v in summary.items():
        print(k, v)
    write(out_dir("kinematics") / "kinematics.json", {"summary": summary, "rows": rows})
    ad.close()


if __name__ == "__main__":
    main()
