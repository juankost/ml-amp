#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Measure the PandaOmron gripper's tip reach: how far the finger collision geometry extends past
the TCP along the approach axis (TCP +z), with the fingers open and closed. This is the
GripperSpec.tip_reach_m (open, closing) the SDK reports as gripper["tip_reach_m"].

  tools/robocasa/run.sh measure_tip_reach.py [--task robocasa365_TurnOnMicrowave]"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
from _common import out_dir, write

from amp.benchmarks import capgym
from amp.robots.capgym import embodiment_robocasa as ER
from amp.robots.capgym import official_robocasa as O

FINGER_BODY_PREFIXES = (
    "gripper0_right_leftfinger",
    "gripper0_right_rightfinger",
    "gripper0_right_finger_joint1_tip",
    "gripper0_right_finger_joint2_tip",
)


def geom_points(m, d, g: int) -> np.ndarray:
    """World points of a collision geom: mesh vertices, else its local AABB corners."""
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        local = m.mesh_vert[a : a + n]
    else:
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        local = np.array([c + h * (2 * np.array(s) - 1) for s in np.ndindex(2, 2, 2)])
    return local @ R.T + p


def reach(ad, m, d) -> tuple[float, list[str]]:
    ee = d.body(ER.EE_LINK)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.xmat[ee.id].reshape(3, 3), d.xpos[ee.id]
    T = T @ np.array(ER.T_EE_TCP).reshape(4, 4)
    z, o = T[:3, 2], T[:3, 3]
    best, names = -np.inf, []
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if (
            not body.startswith(FINGER_BODY_PREFIXES)
            or m.geom_contype[g] == 0
            and m.geom_conaffinity[g] == 0
        ):
            continue
        r = float(np.max((geom_points(m, d, g) - o) @ z))
        names.append(
            f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)}@{body}: {r * 1e3:.1f} mm"
        )
        best = max(best, r)
    return best, names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="robocasa365_TurnOnMicrowave")
    a = ap.parse_args()
    t = capgym.robocasa_tasks()[a.task]
    ad = O.RobocasaAdapter(tasks={a.task: t})
    ad.load(a.task)
    ad.reset(0)
    m, d = ad.rs.sim.model._model, ad.rs.sim.data._data
    out = {}
    for label, fingers in (("open", ER.FINGER_OPEN), ("closed", ER.FINGER_CLOSED)):
        for j, v in zip(ER.FINGER_JOINTS, fingers):
            d.qpos[m.joint(j).qposadr[0]] = v
        mujoco.mj_forward(m, d)
        r, names = reach(ad, m, d)
        out[label] = {"tip_reach_m": round(r, 4), "geoms": names}
        print(label, f"{r * 1e3:.1f} mm")
    write(out_dir("tip_reach") / "tip_reach.json", out)


if __name__ == "__main__":
    main()
