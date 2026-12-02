#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Check 3: back-project each camera's depth with the K and T_root_cam the adapter sends, through
T_world_base, and compare the points on a task object with that object's ground-truth surface.
"amp" back-projects pixel (u, v) at u, v as amp.link.pointcloud.backproject does; "pixel_centre"
at u + 0.5, v + 0.5 (MuJoCo's pixel centres), to size that convention's share of the error.

Test-only use of privileged state (never sent to the agent): MuJoCo's segmentation picks the
object's pixels, and its geoms' meshes, posed by the simulator, are the surface.

    tools/robocasa/run.sh check_calibration.py [--task robocasa365_PickPlaceCounterToStove] [--obj obj]
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
from _common import out_dir, write
from scipy.spatial import cKDTree

from amp.benchmarks import capgym
from amp.robots.capgym import official_robocasa as O


def surface(m, d, geoms, n: int = 200_000, rng=None) -> np.ndarray:
    """Area-weighted samples (N, 3) on the world surface of the geoms' meshes (boxes as boxes)."""
    rng = rng or np.random.default_rng(0)
    tris = []
    for g in geoms:
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            from amp.robots.capgym.official_model import _BOX_FACES

            c = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            v, f = np.array(c, dtype=np.float64) * m.geom_size[g], _BOX_FACES
        else:
            continue
        w = v @ R.T + p
        tris.append(w[f])
    T = np.concatenate(tris)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(len(T), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * T[k, 0] + (s * (1 - r2))[:, None] * T[k, 1] + \
        (s * r2)[:, None] * T[k, 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="robocasa365_PickPlaceCounterToStove")
    ap.add_argument("--obj", default="obj")
    a = ap.parse_args()
    t = capgym.robocasa_tasks()[a.task]
    ad = O.RobocasaAdapter(tasks={a.task: t})
    ad.load(a.task)
    ad.reset(0)
    frame = ad.observe()
    rs = ad.rs
    m, d = rs.sim.model._model, rs.sim.data._data
    root = rs.obj_body_id[a.obj]
    bodies = {b for b in range(m.nbody) if b == root or _under(m, b, root)}
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
    surf = surface(m, d, geoms)
    tree = cKDTree(surf)
    report = {"task": a.task, "object": a.obj, "instruction": ad.instruction,
              "object_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root), "cameras": {}}
    for name, cam in frame.cameras.items():
        h, w = cam.depth.shape
        seg = rs.sim.render(w, h, camera_name=name, segmentation=True)
        seg = np.asarray(seg)[::-1]
        gid = seg[..., 1] if seg.ndim == 3 else seg
        mask = np.isin(gid, geoms) & np.isfinite(cam.depth) & (cam.depth > 0)
        n = int(mask.sum())
        if n < 20:
            report["cameras"][name] = {"pixels": n, "note": "object not in view"}
            continue
        v, u = np.nonzero(mask)
        z = cam.depth[mask].astype(np.float64)
        K = cam.K
        T = frame.T_world_base @ cam.T_root_cam
        row = {"pixels": n}
        for label, half in (("amp", 0.0), ("pixel_centre", 0.5)):

            pc = np.c_[(u + half - K[0, 2]) * z / K[0, 0], (v + half - K[1, 2]) * z / K[1, 1], z]
            pw = pc @ T[:3, :3].T + T[:3, 3]
            dist, idx = tree.query(pw)
            vis = surf[np.unique(idx)]
            row[label] = {"median_point_to_surface_mm": float(np.median(dist) * 1e3),
                          "p90_point_to_surface_mm": float(np.percentile(dist, 90) * 1e3),
                          "mean_offset_mm": ((pw - surf[idx]).mean(axis=0) * 1e3).round(2).tolist(),
                          "centroid_error_mm": float(np.linalg.norm(pw.mean(0) - vis.mean(0)) * 1e3)}
        report["cameras"][name] = row
        print(name, report["cameras"][name], flush=True)
    write(out_dir("calibration") / "calibration.json", report)
    ad.close()


def _under(m, b: int, root: int) -> bool:
    while b not in (0, root):
        b = int(m.body_parentid[b])
    return b == root


if __name__ == "__main__":
    main()
