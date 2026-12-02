#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""The RoboCasa365 adapter: robocasa 1.0.1's kitchens, built by Embodied-AI's RoboCasa365TaskEnv.

The env is Embodied-AI's own construction (envs/robocasa365/gym_env.py, imported from the checkout
$AMP_ROBOCASA_EMBODIED_AI names): its task registry, split, seed, counter-region order fix, scene
witness and per-task registry horizon. AMP changes two construction inputs only, while the env is
built: the robot's composite controller (embodiment_robocasa.controller_config, joint targets
instead of the VLA's OSC deltas) and camera depth on. Steps go to the robosuite env underneath
(robocasa's gym wrapper would take its 12-D OSC action), success is the task's own
_check_success() after every step, and the episode's instruction is its ep_meta lang, unchanged.
Nothing the agent receives is privileged: cameras (rgb, metric depth, K, pose), q, the gripper,
the end effector and the base pose, and the robot's body contacts for base moves."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from amp.benchmarks import capgym
from amp.robots.capgym import embodiment_robocasa as ER
from amp.robots.capgym import robocasa_success_notes, robocasa_video
from amp.robots.capgym.adapter import CameraImage, Frame, Mesh, env_call
from amp.robots.capgym.backend import ROBOCASA_EMBODIED_AI_ENV as EMBODIED_AI_ENV
from amp.robots.capgym.official import _git_head

EMBODIMENTS = ER.EMBODIMENTS
OPENCV_FROM_MUJOCO = np.diag([1.0, -1.0, -1.0, 1.0])
GRIPPER_OPEN_ACTION, GRIPPER_CLOSE_ACTION = -1.0, 1.0
ARM_MODE = -1.0


BASE_GAIN = 0.5
BASE_LEAD_M = 0.5
FLOOR_WORDS = ("floor",)


def _log(message: str) -> None:
    print(f"[amp.robots.capgym.official_robocasa] {message}", file=sys.stderr, flush=True)


def embodied_ai_root() -> Path:
    """The Embodied-AI checkout whose envs/robocasa365 builds the env ($AMP_ROBOCASA_EMBODIED_AI)."""
    raw = os.environ.get(EMBODIED_AI_ENV, "").strip()
    if not raw:
        raise ValueError(f"${EMBODIED_AI_ENV} is not set: the Embodied-AI checkout whose "
                         "envs/robocasa365 builds RoboCasa365's envs")
    root = Path(raw).expanduser().resolve()
    if not (root / "envs" / "robocasa365" / "gym_env.py").is_file():
        raise ValueError(f"${EMBODIED_AI_ENV}={raw}: no envs/robocasa365/gym_env.py there")
    return root


def gym_env_module():
    """Embodied-AI's envs.robocasa365.gym_env, imported from embodied_ai_root()."""
    root = str(embodied_ai_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from envs.robocasa365 import gym_env

    where = Path(gym_env.__file__).resolve()
    if not where.is_relative_to(Path(root)):
        raise ValueError(f"envs.robocasa365 resolved to {where}, not under ${EMBODIED_AI_ENV}={root}")
    return gym_env


@contextlib.contextmanager
def amp_construction(controller: dict):
    """While it is open, robocasa's create_env builds with AMP's controller and camera depth.

    robocasa be22d65 env_utils.create_env reads the robot's default composite controller through
    load_composite_controller_config(controller=None, robot=...) and passes camera_depths from its
    kwargs; the gym wrapper calls it through its own module name. The controller is handed to
    robosuite's own loader as a JSON file, so robosuite processes it as it does its defaults. Both
    names are restored on exit."""
    from robocasa.utils import env_utils
    from robocasa.wrappers import gym_wrapper

    loader, create = env_utils.load_composite_controller_config, gym_wrapper.create_env
    with tempfile.TemporaryDirectory(prefix="amp-robocasa-") as tmp:
        path = os.path.join(tmp, "amp_pandaomron_joint.json")
        with open(path, "w") as f:
            json.dump(controller, f)

        def load_controller(controller=None, robot=None):
            return loader(controller=path, robot=robot)

        def create_env(*args, **kwargs):
            kwargs["camera_depths"] = True
            return create(*args, **kwargs)

        env_utils.load_composite_controller_config = load_controller
        gym_wrapper.create_env = create_env
        try:
            yield
        finally:
            env_utils.load_composite_controller_config = loader
            gym_wrapper.create_env = create


def build_env(task: capgym.RobocasaTask, px: int) -> Any:
    """Embodied-AI's RoboCasa365TaskEnv of the task, at its env seed and split, built with AMP's
    controller and camera depth at px x px."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    G = gym_env_module()
    with amp_construction(ER.controller_config()):
        return G.RoboCasa365TaskEnv(task.robocasa_task, split=task.split, seed=task.env_seed,
                                    camera_width=px, camera_height=px)


def _pose(pos, mat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.reshape(mat, (3, 3)), pos
    return T


def _mat_quat(R) -> np.ndarray:
    from amp.robots.capgym.official import _mat_quat as wxyz

    return wxyz(R)


def _yaw(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class Kinematics:
    """Body and camera poses at the current qpos, from mj_kinematics on a scratch MjData (so q,
    the end effector, the base and the cameras agree whatever the env last computed)."""

    def __init__(self):
        self._model = self._data = None

    def update(self, m, qpos) -> Any:
        import mujoco

        if self._model is not m:
            self._model, self._data = m, mujoco.MjData(m)
        d = self._data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return d


class BaseLoop:
    """base_pose_delta on robocasa's velocity base.

    The base joints (forward, side slides, then the yaw hinge, all on mobilebase0_base, the root)
    move the root in robot0_base, fixed in the world; the hinge's anchor is off the root's origin,
    so a turn alone moves the root. The loop therefore keeps the commanded root pose (x, y, yaw of
    the root's origin in the slides' frame), accumulates each delta in the commanded pose's own
    frame, and chases it with a proportional joint velocity. Each joint's frictionloss stalls the
    velocity servo below frictionloss / kv (0.25 m/s on the slides), so a moving joint's velocity
    gets that much added in its direction (friction feedforward); within TOL of the target nothing
    is added. A zero delta holds the pose last commanded; reset() forgets it."""

    TOL = (0.001, 0.001, 0.002)

    def __init__(self, qd_max: Sequence[float], dt: float, gain: float = BASE_GAIN,
                 anchor: Sequence[float] = (0.0, 0.0), friction: Sequence[float] = (0.0,) * 3):
        self.qd_max = np.asarray(qd_max, dtype=np.float64)
        self.dt, self.gain = float(dt), float(gain)
        self.anchor = np.asarray(anchor, dtype=np.float64)[:2]
        self.friction = np.asarray(friction, dtype=np.float64)
        self.target: np.ndarray | None = None

    def reset(self) -> None:
        self.target = None

    def pose(self, q: Sequence[float]) -> np.ndarray:
        """(x, y, yaw) of the root's origin in the slides' frame for base joint positions q."""
        q = np.asarray(q, dtype=np.float64)
        c, s = np.cos(q[2]), np.sin(q[2])
        a = self.anchor
        return np.array([q[0] + a[0] - (c * a[0] - s * a[1]),
                         q[1] + a[1] - (s * a[0] + c * a[1]), q[2]])

    def velocity(self, q: Sequence[float], delta: Sequence[float]) -> np.ndarray:
        """Joint velocities (forward, side, yaw) for base joint positions q and a delta in the
        commanded root pose's own frame."""
        cur = self.pose(q)
        d = np.asarray(delta, dtype=np.float64)
        if self.target is None:
            if not np.any(d):
                return np.zeros(3)
            self.target = cur.copy()
        t = self.target
        c, s = np.cos(t[2]), np.sin(t[2])
        t += np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        err = np.array([t[0] - cur[0], t[1] - cur[1], _wrap(t[2] - cur[2])])
        lead = float(np.hypot(err[0], err[1]))
        if lead > BASE_LEAD_M:
            t[:2] = cur[:2] + err[:2] * (BASE_LEAD_M / lead)
            err[:2] = t[:2] - cur[:2]
        v = err * (self.gain / self.dt)
        peak = float(np.max(np.abs(v) / self.qd_max))
        if peak > 1.0:
            v = v / peak
        cy, sy = np.cos(cur[2]), np.sin(cur[2])
        a = self.anchor
        qd = np.array([v[0] - v[2] * (sy * a[0] + cy * a[1]),
                       v[1] + v[2] * (cy * a[0] - sy * a[1]), v[2]])
        moving = np.abs(err) > np.asarray(self.TOL)
        moving[:2] = moving[:2].any()
        return qd + np.where(moving & (np.abs(qd) > 1e-9), np.sign(qd) * self.friction, 0.0)


class RobocasaAdapter:
    """A SimAdapter over RoboCasa365's tasks (task set capgym_robocasa365)."""

    features = ("grade",)


    capx_boundary = False

    def __init__(self, *, tasks: dict | None = None,
                 build: Callable[[Any, int], Any] = build_env,
                 log: Callable[[str], None] = _log, px: int | None = None):
        self.px = ER.camera_px() if px is None else int(px)
        self.spec = ER.robocasa365_panda_omron(self.px)
        self._tasks = dict(capgym.robocasa_tasks() if tasks is None else tasks)
        self._build, self.log = build, log
        self._kin = Kinematics()
        self._base = BaseLoop(ER.BASE_QD, ER.CONTROL_DT)
        self._robot: tuple[Any, dict[str, Mesh]] | None = None
        self.env: Any = None
        self.task: str | None = None
        self.unit: dict | None = None
        self._obs: dict | None = None
        self._steps = 0
        self._horizon = 0
        self._resets = 0
        self._construction_state = None
        self._fingerprint: str | None = None
        self._ids: dict | None = None
        self._baseline: set[tuple[str, str]] = set()
        self.instruction: str | None = None
        self.last_action: dict | None = None
        self.video_path: str | None = None
        self._video = None
        self._task_state: dict = {}

    def embodiment(self):
        return self.spec

    def robot_description(self) -> tuple:
        """The declared description, exported from the first task's scene."""
        if self._robot is None:
            if not self._tasks:
                raise ValueError("no RoboCasa365 task to read the robot from")
            self.load(next(iter(self._tasks)))
        return self._robot

    def success_checks(self) -> str:
        return "step"

    def tasks(self) -> list[dict]:
        return [{"name": n, "instruction": t.instruction,
                 "attributes": [t.task_set, t.robocasa_task_set, t.robocasa_task],
                 "episode_length_s": t.horizon * ER.CONTROL_DT} for n, t in self._tasks.items()]

    @property
    def rs(self):
        """The robosuite Kitchen env under robocasa's gym wrapper."""
        return self.env._sim_env

    def load(self, task: str) -> None:
        if self.env is not None and self.task == task:
            return
        if task not in self._tasks:
            raise ValueError(f"no RoboCasa365 task {task!r} in {ER.TASK_SET}")
        t = self._tasks[task]
        self.close()
        env = self._build(t, self.px)
        try:
            self._check(task, t, env)
            robot = describe_env(env)
            from amp.link.robot import description_sha256

            sha = description_sha256(*robot)
            if sha != ER.DESCRIPTION_SHA256:
                raise ValueError(f"{task}: the env's robot description is {sha[:12]}, the "
                                 f"embodiment names {ER.DESCRIPTION_SHA256[:12]}")
        except BaseException:
            _close(env)
            raise
        self.env, self.task, self._robot = env, task, robot
        self._base = BaseLoop(ER.BASE_QD, ER.CONTROL_DT, **base_params(env._sim_env))
        self._construction_state = env.sampling_state
        self._resets = 0

    def _check(self, task: str, t, env) -> None:
        rs = env._sim_env
        if int(env.horizon) != t.horizon:
            raise ValueError(f"{task}: the env's horizon {env.horizon} is not the manifest's "
                             f"{t.horizon}")
        if abs(1.0 / float(rs.control_freq) - ER.CONTROL_DT) > 1e-12:
            raise ValueError(f"{task}: control_freq {rs.control_freq}, the embodiment's "
                             f"control_dt {ER.CONTROL_DT}")
        cams = [c.name for c in self.spec.cameras]
        if list(rs.camera_names) != cams or set(rs.camera_widths) != {self.px} or \
                set(rs.camera_heights) != {self.px} or not all(rs.camera_depths):
            raise ValueError(f"{task}: the env renders {rs.camera_names} at {rs.camera_widths}x"
                             f"{rs.camera_heights} depth {rs.camera_depths}, the embodiment "
                             f"declares {cams} at {self.px} with depth")
        parts = {k: type(v).__name__ for k, v in rs.robots[0].composite_controller
                 .part_controllers.items()}
        want = {"right": "JointPositionController", "right_gripper": "SimpleGripController",
                "torso": "JointPositionController"}
        ctrl = rs.robots[0].composite_controller.part_controllers
        if any(parts.get(k) != v for k, v in want.items()) or "base" not in parts or \
                any(ctrl[k].input_type != "delta" for k in ("right", "torso")):
            raise ValueError(f"{task}: the robot's controllers are {parts}, not AMP's")
        names = tuple(rs.robots[0].robot_joints)
        if names != ER.JOINTS:
            raise ValueError(f"{task}: the arm's joints are {names}, the embodiment's {ER.JOINTS}")

    def reset(self, episode: int) -> None:
        if self.env is None or self.task is None:
            raise RuntimeError("reset before load")
        t = self._tasks[self.task]
        if isinstance(episode, bool) or not isinstance(episode, int) or \
                not 0 <= episode < t.trials:
            raise ValueError(f"{self.task}: episode {episode!r} is out of range, the task has "
                             f"{t.trials} trials")
        self.unit = self._fingerprint = self.instruction = self._obs = None


        if episode == 0:
            self.env.sampling_state = self._construction_state
            _, info = self.env.reset()
            schedule = "first reset after construction (Embodied-AI's evaluator's episode 0)"
        else:
            _, info = self.env.reset(fixed_scene_round=episode)
            schedule = f"fixed_scene_round {episode}"
        self._resets += 1
        self._steps = 0
        self._horizon = int(info["horizon"])
        self._base.reset()
        self._obs = self.rs._get_observations(force_update=True)
        meta = info["ep_meta"]
        self.instruction = str(meta.get("lang", ""))
        if not self.instruction.strip():
            raise ValueError(f"{self.task} episode {episode}: ep_meta has no lang")
        success_note = robocasa_success_notes.note(t.robocasa_task)
        if success_note:
            self.instruction = f"{self.instruction}\n\nSuccess criterion: {success_note}"
        self._task_state = robocasa_success_notes.task_state(self.rs)
        self._fingerprint = info["scene_meta_sha"]
        self._ids = None
        self.last_action = None
        self._baseline = set(self._contacts(rest=True))
        self.unit = {"trial": episode, "seed": t.env_seed, "max_steps": self._horizon,
                     "source": f"robocasa365 {t.robocasa_task_set} {t.robocasa_task}",
                     "instruction_source": "ep_meta['lang']" + (" + success note" if success_note else ""),
                     "success_note": success_note, "reset_index": self._resets - 1,
                     "reset_schedule": schedule}
        self.scene = {"scene_meta_sha": info["scene_meta_sha"],
                      "reset_qpos_sha": info["reset_qpos_sha"],
                      "model_xml_sha256": info["model_xml_sha256"],
                      "layout_id": info.get("layout_id"), "style_id": info.get("style_id"),
                      "object_set_id": info.get("object_set_id"), "env_seed": info.get("env_seed"),
                      "split": t.split, "instruction": self.instruction}
        self.finish_video()
        if self.video_path and robocasa_video.enabled():
            self._video = robocasa_video.Recorder(
                self.video_path, self.rs, self.observe().T_world_base,
                [c.name for c in self.spec.cameras], f"{t.robocasa_task} ep {episode}")
            self._record()

    def _record(self) -> None:
        try:
            ok = bool(self.rs._check_success())
            g = (self.last_action or {}).get("gripper")
            self._video.add(self._obs, f"step {self._steps}/{self._horizon}  gripper "
                            f"{'close' if g == GRIPPER_CLOSE_ACTION else 'open'}"
                            f"  success {ok}"
                            + "".join(f"  {k} {v}" for k, v in self._task_state.items()))
        except Exception as exc:  # noqa: BLE001
            self.log(f"video {self.video_path}: recording stopped: {exc!r}")
            self.finish_video()

    def finish_video(self) -> None:
        """Close the episode's video, if one is being written."""
        rec, self._video = self._video, None
        if rec is not None:
            try:
                rec.close()
                self.log(f"video {rec.path}: {rec.frames} frames")
            except Exception as exc:  # noqa: BLE001
                self.log(f"video {rec.path}: closing failed: {exc!r}")

    def episode_instruction(self) -> str | None:
        """The reset episode's language instruction (ep_meta lang), as RoboCasa gives it."""
        return self.instruction

    def horizon(self) -> int:
        return max(0, self._horizon - self._steps)

    def control_dt(self) -> float:
        if self.env is None:
            return ER.CONTROL_DT
        return 1.0 / float(self.rs.control_freq)

    def _joint_ids(self) -> dict:
        if self._ids is None:
            m = self.rs.sim.model
            qadr = lambda names: np.array([m.get_joint_qpos_addr(n) for n in names])  # noqa: E731
            self._ids = {"arm": qadr(ER.JOINTS), "torso": qadr(ER.TORSO),
                         "base": qadr(ER.BASE_JOINTS), "fingers": qadr(ER.FINGER_JOINTS)}
        return self._ids

    def _controller_yaw(self) -> float:
        """The angle robosuite's base controller rotates its (vx, vy) input by before it drives
        the slides (joint_vel.py set_goal: the base's yaw now less at the controller's reset)."""
        from robosuite.utils import transform_utils as T

        robot = self.rs.robots[0]
        pc = robot.composite_controller.part_controllers[robot.base]
        _, ori = pc.get_base_pose()
        return float(T.mat2euler(ori)[2] - T.mat2euler(pc.init_ori)[2])

    def base_q(self) -> np.ndarray:
        """(x, y, yaw) of the base joints: the base in robot0_base, fixed in the world."""
        return np.array(self.rs.sim.data.qpos[self._joint_ids()["base"]], dtype=np.float64)

    def observe(self) -> Frame:
        rs = self.rs
        sim = rs.sim
        m = sim.model._model
        ids = self._joint_ids()
        qpos = np.array(sim.data.qpos, dtype=np.float64)
        d = self._kin.update(m, qpos)
        body = lambda n: _pose(d.xpos[sim.model.body_name2id(n)],  # noqa: E731
                               d.xmat[sim.model.body_name2id(n)])
        T_wb = body(ER.ROOT)
        inv = np.linalg.inv(T_wb)
        T = inv @ body(ER.EE_LINK)
        fingers = qpos[ids["fingers"]]
        gap = float(fingers[0] - fingers[1])
        grip = float(np.clip(1.0 - gap / (ER.FINGER_OPEN[0] - ER.FINGER_OPEN[1]), 0.0, 1.0))
        cams = {}
        obs = self._obs if self._obs is not None else rs._get_observations(force_update=True)
        from robosuite.utils.camera_utils import get_real_depth_map

        for c in self.spec.cameras:
            rgb = np.asarray(obs[f"{c.name}_image"])[::-1]
            depth = np.asarray(get_real_depth_map(sim, np.asarray(obs[f"{c.name}_depth"])),
                               dtype=np.float32)[::-1]
            cid = sim.model.camera_name2id(c.name)
            f = 0.5 * c.height / np.tan(float(m.cam_fovy[cid]) * np.pi / 360.0)
            K = np.array([[f, 0.0, 0.5 * c.width], [0.0, f, 0.5 * c.height], [0.0, 0.0, 1.0]])
            T_wc = _pose(d.cam_xpos[cid], d.cam_xmat[cid]) @ OPENCV_FROM_MUJOCO
            cams[c.name] = CameraImage(rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
                                       depth=np.ascontiguousarray(depth.reshape(depth.shape[:2])),
                                       K=K, T_root_cam=inv @ T_wc)
        q = np.r_[qpos[ids["arm"]], qpos[ids["torso"]]]
        frame = Frame(q=q, grippers={ER.HAND: grip},
                      ee={ER.HAND: (T[:3, 3].copy(), _mat_quat(T[:3, :3]))}, cameras=cams,
                      T_world_base=T_wb)
        frame.body_contacts = self._contacts() or None
        return frame

    def _robot_bodies(self) -> set[int]:
        m = self.rs.sim.model._model
        root = self.rs.sim.model.body_name2id(ER.ROOT)
        out = set()
        for b in range(m.nbody):
            p = b
            while p not in (0, root):
                p = int(m.body_parentid[p])
            if p == root:
                out.add(b)
        return out

    def _contacts(self, rest: bool = False) -> tuple[str, ...]:
        """"<link> touched <object>" pairs of the robot now: the other body's top-level body named,
        the floor, the rest pairs of the reset and an object between both fingers left out."""
        import mujoco

        m, d = self.rs.sim.model._model, self.rs.sim.data._data
        mine = self._robot_bodies()
        fingers = {self.rs.sim.model.body_name2id(n) for n in
                   ("gripper0_right_leftfinger", "gripper0_right_rightfinger",
                    "gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip")}
        pairs, by_finger = set(), {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for a, b, g in ((b1, b2, c.geom2), (b2, b1, c.geom1)):
                if a not in mine or b in mine:
                    continue
                top = b
                while int(m.body_parentid[top]) != 0:
                    top = int(m.body_parentid[top])
                gname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                tname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, top) or f"body{top}"
                if any(w in gname or w in tname.lower() for w in FLOOR_WORDS):
                    continue
                link = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, a) or f"body{a}"
                pairs.add((link, tname))
                if a in fingers:
                    by_finger.setdefault(tname, set()).add(a)
        held = {o for o, f in by_finger.items() if len(f) >= 2}
        if rest:
            return tuple(sorted(f"{lk}\0{o}" for lk, o in pairs))
        self._baseline &= {f"{lk}\0{o}" for lk, o in pairs}
        return tuple(sorted({f"{lk} touched {o}" for lk, o in pairs
                             if o not in held and f"{lk}\0{o}" not in self._baseline}))

    def idle(self) -> None:
        """The server has nothing in flight: forget the base's commanded pose."""
        self._base.reset()

    def apply(self, action: Sequence[float]) -> None:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (12,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 12 finite numbers ([base dx dy dyaw, torso, arm(7), "
                             f"gripper]), got {a}")
        robot = self.rs.robots[0]
        cc = robot.composite_controller
        lo, hi = self.rs.sim.model.actuator_ctrlrange[
            robot._ref_actuators_indexes_dict[robot.base]].T
        qd = self._base.velocity(self.base_q(), a[0:3])
        v = np.array([*_rot2(-self._controller_yaw()) @ qd[:2], qd[2]])
        g = GRIPPER_CLOSE_ACTION if a[11] >= 0.5 else GRIPPER_OPEN_ACTION
        qpos = self.rs.sim.data.qpos
        ids = self._joint_ids()
        arm = (a[4:11] - qpos[ids["arm"]]) / ER.ARM_DELTA_RANGE
        torso = (a[3:4] - qpos[ids["torso"]]) / ER.TORSO_DELTA_RANGE
        parts = {"right": np.clip(arm, -1.0, 1.0), "right_gripper": [g],
                 robot.base: np.clip(v / np.maximum(hi, 1e-9), -1.0, 1.0), robot.torso: np.clip(torso, -1.0, 1.0),
                 "base_mode": ARM_MODE}
        vec = cc.create_action_vector(parts)
        self.last_action = {"base_joint_velocity": qd.tolist(), "gripper": g}
        self._steps += 1
        self._obs = None
        obs, _, _, _ = env_call(self.rs.step, vec)
        self._obs = obs
        state = robocasa_success_notes.task_state(self.rs)
        if state != self._task_state:
            self.log(f"task state at step {self._steps}: {self._task_state} -> {state}")
            self._task_state = state
        if self._video is not None:
            self._record()

    def success(self) -> tuple[bool, float]:
        ok = bool(self.rs._check_success())
        return ok, 1.0 if ok else 0.0

    def sim_steps(self) -> int:
        """Env steps of the episode, the unit the task's registry horizon counts."""
        return self._steps

    def fingerprint(self) -> str | None:
        """Embodied-AI's scene_meta_sha of the scene the latest reset built."""
        return self._fingerprint

    def provenance(self) -> dict:
        out = {"embodiment": self.spec.name, "embodiment_format": self.spec.format,
               "description_sha256": ER.DESCRIPTION_SHA256, "camera_px": self.px,
               "controller": ER.controller_config(), "base_gain": BASE_GAIN, "base_anchor": self._base.anchor.tolist(), "base_friction_mps": self._base.friction.tolist(),
               "mujoco_gl": os.environ.get("MUJOCO_GL"),
               "egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
               "success": "robocasa _check_success() after every env step (first success ends it)"}
        try:
            root = embodied_ai_root()
            out["embodied_ai_root"] = str(root)
            out["embodied_ai_commit"] = _git_head(root)
            out["embodied_ai_dirty"] = _dirty(root)
        except ValueError as exc:
            out["embodied_ai_error"] = str(exc)
        for mod in ("robocasa", "robosuite"):
            m = sys.modules.get(mod)
            where = Path(m.__file__).resolve().parents[1] if m and m.__file__ else None
            out[f"{mod}_commit"] = _git_head(where)
            out[f"{mod}_version"] = getattr(m, "__version__", None)
        out["mujoco_version"] = getattr(sys.modules.get("mujoco"), "__version__", None)
        if getattr(self, "scene", None):
            out["scene"] = dict(self.scene)
        return out

    def close(self) -> None:
        self.finish_video()
        env, self.env, self.task, self.unit = self.env, None, None, None
        self._fingerprint = self._obs = self._ids = None
        self._construction_state = None
        if env is not None:
            _close(env)


def _dirty(root: Path) -> bool | None:
    """Whether the checkout has uncommitted changes to tracked files; None if git cannot say."""
    try:
        out = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                              "--untracked-files=no"], capture_output=True, text=True, timeout=10,
                             check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def base_params(rs) -> dict:
    """The yaw hinge's anchor in the root (x, y) and each base joint's friction velocity
    (frictionloss over its velocity servo's kv), read from the robot's MjModel."""
    m = rs.sim.model
    robot = rs.robots[0]
    acts = robot._ref_actuators_indexes_dict[robot.base]
    jids = [m.joint_name2id(n) for n in ER.BASE_JOINTS]
    if [m.actuator_trnid[i][0] for i in acts] != jids:
        raise ValueError(f"the base actuators drive {[m.actuator_trnid[i][0] for i in acts]}, "
                         f"not the base joints {jids}")
    mm = m._model
    return {"anchor": tuple(float(v) for v in mm.jnt_pos[jids[2]][:2]),
            "friction": tuple(float(mm.dof_frictionloss[mm.jnt_dofadr[j]] / mm.actuator_gainprm[i][0])
                              for j, i in zip(jids, acts))}


def describe_env(env) -> tuple:
    """(description, meshes) of the robot below its base body, read from the MjModel."""
    from amp.robots.capgym import official_model

    return official_model.export(env._sim_env.sim.model._model, root=ER.ROOT)


def _close(env) -> None:
    try:
        env.close()
    except Exception as exc:  # noqa: BLE001
        _log(f"closing the env failed: {exc!r}")


def make_adapter(*, task_set: str, cameras: str, seed: int | None) -> RobocasaAdapter:
    """The AdapterFactory: every RoboCasa365 task of the manifest; seed is ignored (each task's env
    seed is the manifest's)."""
    if task_set != ER.TASK_SET:
        raise ValueError(f"the RoboCasa365 adapter serves {ER.TASK_SET}, not {task_set!r}")
    return RobocasaAdapter()
