#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Write the fixed program check_e2e.sh runs through AMP's kernel for TurnOnMicrowave, episode 0.

Test-only privileged state: the microwave's start-button geom position and the fixture's facing
direction in the world, read here from the simulator and written into the program as constants.
The program itself uses only the SDK (observe, base_pose, objects, gripper, move_joints, move_base,
move_to): it checks the observe/motion round trips, then presses the button (the closed fingertips
reach about 2 cm past the TCP, so the press targets 3 cm behind the button's centre and stops on
contact, fingers stacked vertically so the hand clears the cabinet below the panel) and backs off
25 cm (the task succeeds when the button was pressed and the gripper is more
than 15 cm from it).

    tools/robocasa/run.sh e2e_program.py --out prog.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from _common import out_dir, write

from amp.benchmarks import capgym
from amp.robots.capgym import official_robocasa as O

TASK = "robocasa365_TurnOnMicrowave"

PROGRAM = r'''
import json, time
import numpy as np
BTN_WORLD = np.array({btn})
FACING_WORLD = np.array({facing})
log = {{}}
obs = ep.observe()
emb = obs["embodiment"]
print("instruction:", obs["instruction"], "| budget:", ep.budget())
print("embodiment:", emb["name"], [(c["name"], c["width"], c["role"]) for c in emb["cameras"]],
      "workspace", emb["workspace"], "base", emb.get("base"),
      "groups", [g["name"] for g in emb.get("joint_groups", [])])
T0 = np.asarray(ep.base_pose()); print("T_world_base:", np.round(T0, 3).tolist())
show(ep.rgb("robot0_agentview_left"), "agentview_left at the start")
r = obs["robot"]; print("q:", np.round(r["q"], 3).tolist(), "gripper:", r["gripper_measured"],
                        "tcp:", np.round(r["tcp_pose"], 3).tolist())
t = time.time(); objs = ep.objects(); log["objects_s"] = time.time() - t
print("perceived objects:", len(objs), [(o.id, o.label, np.round(o.centroid, 2).tolist()) for o in objs][:20])
def step(): return ep.budget()["step"]
s = step(); ep.gripper(True, duration=1.0); g1 = ep.observe()["robot"]["gripper_measured"]
ep.gripper(False, duration=1.0); g0 = ep.observe()["robot"]["gripper_measured"]
print("gripper close->", g1, "open->", g0, "steps", step() - s)
h = ep.observe()["robot"]["q"][-1]
s = step(); ep.move_joints("torso", [h + 0.05], duration=1.5); h1 = ep.observe()["robot"]["q"][-1]
ep.move_joints("torso", [h], duration=1.5); h2 = ep.observe()["robot"]["q"][-1]
print("torso", h, "->", h1, "->", h2, "steps", step() - s)
for dx in (-0.03, 0.03):
    s = step()
    try:
        Tb = np.asarray(ep.move_base(dx=dx)["T_world_base"])
        moved = np.linalg.inv(T0) @ Tb
        print("base dx", dx, "m: now at", np.round(moved[:3, 3], 4).tolist(),
              "in the start frame, steps", step() - s)
    except rh.HarnessError as e:
        print("base dx", dx, "m refused:", e.message[:400])
T = np.asarray(ep.base_pose()); Ti = np.linalg.inv(T)
p = (Ti @ np.r_[BTN_WORLD, 1.0])[:3]; n = Ti[:3, :3] @ FACING_WORLD; n[2] = 0; n /= np.linalg.norm(n)
print("button in root:", np.round(p, 3).tolist(), "facing:", np.round(n, 3).tolist())
ep.gripper(True, duration=1.0)
for label, off, dur in (("pre", 0.10, 3.0), ("press", -0.03, 2.0), ("away", 0.25, 2.0)):
    pose = rh.pose_from_axes(p + off * n, approach=-n, closing=[0.0, 0.0, 1.0])
    pv = ep.preview([rh.waypoint(dur, pose, 1)])
    print(label, "preview ok:", pv["ok"], rh.explain(pv) if not pv["ok"] else "", "min_duration",
          pv.get("min_duration"))
    try:
        res = ep.move_to(pose, max(dur, (pv.get("min_duration") or 0) * 1.2), gripper=1)
        rob = ep.observe()["robot"]
        print(label, "done: tcp", np.round(rob["tcp_pose"][:3], 3).tolist(), "err mm",
              round(float(np.linalg.norm(np.asarray(rob["tcp_pose"][:3]) - (p + off * n))) * 1e3, 1),
              "last_chunk", ep.observe().get("last_chunk"))
    except rh.EpisodeOver:
        print(label, ": the episode is over (the task's own success ended it)"); break
    except rh.HarnessError as e:
        print(label, "refused:", e.message[:600])
try:
    show(ep.rgb("robot0_agentview_right"), "agentview_right at the end")
    print("end:", ep.observe()["mode"], ep.budget())
except rh.EpisodeOver:
    print("end: episode over")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = capgym.robocasa_tasks()[TASK]
    ad = O.RobocasaAdapter(tasks={TASK: t})
    ad.load(TASK)
    ad.reset(0)
    rs = ad.rs
    mw = rs.microwave
    gid = rs.sim.model.geom_name2id(f"{mw.naming_prefix}start_button")
    btn = rs.sim.data.geom_xpos[gid].copy()
    yaw = float(mw.rot)
    facing = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    base = ad.observe().T_world_base[:3, 3]
    if np.dot(base[:2] - btn[:2], facing[:2]) < 0:
        facing = -facing
    a.out.write_text(PROGRAM.format(btn=np.round(btn, 5).tolist(), facing=np.round(facing, 5).tolist()))
    write(out_dir("e2e") / "targets.json", {"task": TASK, "instruction": ad.instruction,
                                            "start_button_world": btn.tolist(),
                                            "facing_world": facing.tolist(), "fixture_rot": yaw,
                                            "base_world": base.tolist(), "scene": ad.scene})
    print(f"wrote {a.out}")
    ad.close()


if __name__ == "__main__":
    main()
