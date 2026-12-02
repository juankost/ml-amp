#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""robocasa365_panda_omron: RoboCasa365's PandaOmron (robocasa 1.0.1, robosuite 1.5.2) as AMP
declares it, on embodiment contract 2: a holonomic base, a one-joint lift torso carrying a 7-joint
Panda and its PandaGripper.

The robot is RoboCasa's own; only its controllers differ from the benchmark's default (an OSC arm,
a delta torso and a velocity base under HYBRID_MOBILE_BASE): AMP sends absolute joint targets, so
the arm and the torso run robosuite's JOINT_POSITION controller (delta input, which the adapter
turns into the absolute target), and the base keeps its JOINT_VELOCITY controller, which the
adapter closes into a pose loop for base_pose_delta (controller_config)."""

from __future__ import annotations

import os

from amp.contracts.embodiment import (
    ActionSegment,
    ArmSpec,
    BaseSpec,
    CameraSpec,
    DriveSpec,
    EmbodimentSpec,
    EndEffectorSpec,
    GripperSpec,
    GroupDriveSpec,
    JointGroupSpec,
    Kinematics,
    Singularity,
    WorkspaceSpec,
)

NAME, TASK_SET = "robocasa365_panda_omron", "capgym_robocasa365"
ARM, HAND, BASE, TORSO_GROUP = "arm", "hand", "base", "torso"


ROOT = "mobilebase0_base"
BASE_JOINTS = ("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side",
               "mobilebase0_joint_mobile_yaw")
TORSO = ("mobilebase0_joint_torso_height",)
TORSO_TIP = "mobilebase0_support"
JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))
ARM_BASE, FLANGE_LINK, EE_LINK = "robot0_link0", "robot0_right_hand", "gripper0_right_eef"


DESCRIPTION_SHA256 = "b70f09556b0d7db72251a107da6602152183880e1dba59b545a347b257a08218"

Q_MIN = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
Q_MAX = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)

Q_HOME = (-0.01612974, -1.03446714, -0.02397936, -2.27550888, 0.03932365, 1.51639493, 0.69615947)
QD_MAX = (2.40, 2.45, 2.85, 3.00, 3.10, 1.50, 1.45)
TORSO_MIN, TORSO_MAX, TORSO_HOME = (0.0,), (0.34,), (0.0,)
TORSO_QD = (0.2,)

BASE_QD = (0.5, 0.5, 1.0)
CONTROL_DT = 0.05


# Measured with tools/robocasa/check_control.py (OpenDrawer, 2026-12-02): the arm's pooled
# first-order fit 0.22 s on 0.1 rad steps and 0.18 s on a 2 s minimum-jerk ramp (joint 6 alone
# 0.36 s), no hold offset over 20 steps; the torso (kp TORSO_KP) 0.076 s on a 5 cm minimum-jerk ramp
# over 1.5 s (0.02 s on a 0.1 m step); the base (the adapter's pose loop) 0.08 s on 1 cm per-step
# deltas, settling within 0.1 mm.
TAU_S, TAU_BAND_S = 0.2, (0.17, 0.24)
HOLD_OFFSET_MAX = (0.0,) * 7
TORSO_TAU_S, TORSO_TAU_BAND_S = 0.075, (0.02, 0.10)
BASE_TAU_S, BASE_TAU_BAND_S = 0.08, (0.05, 0.12)

T_FLANGE_EE = (0.0, 1.0, 0.0, 0.0,
               -1.0, 0.0, 0.0, 0.0,
               0.0, 0.0, 1.0, 0.097,
               0.0, 0.0, 0.0, 1.0)

T_EE_TCP = (1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, -0.0036,
            0.0, 0.0, 0.0, 1.0)
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
FINGER_OPEN, FINGER_CLOSED = (0.04, -0.04), (0.0, 0.0)
# Finger collision geometry past the TCP along +z, open and closed: 12.8 mm both
# (tools/robocasa/measure_tip_reach.py, measured 2026-12-02).
TIP_REACH_M = (0.0128, 0.0128)
CLOSED_EMPTY, HELD_BELOW, MAX_WIDTH_M = 0.985, 0.95, 0.079


CAMERA_PX_ENV = "AMP_ROBOCASA_CAMERA_PX"
CAMERA_PX = 512
CAMERAS = (("robot0_agentview_left", TORSO_TIP, "scene"),
           ("robot0_agentview_right", TORSO_TIP, "scene"),
           ("robot0_eye_in_hand", FLANGE_LINK, "wrist"))


SUPPORT = "none"
WORKSPACE_BOX = (-0.3, 1.2, -0.8, 0.8, 0.0, 2.0)

# The torso's kp is 5x RoboCasa's 2000: under its joint's 1000 N frictionloss, 2000 left a 5 cm
# move over 1.5 s at 2.7 cm when it ended (creeping to 4.9 cm a second later); 10000 tracks it
# with a 2.7 mm peak lag and no residual (check_control.py).
ARM_KP, TORSO_KP = 150, 10000
ARM_DELTA_RANGE, TORSO_DELTA_RANGE = 2.0 * 3.141592653589793, 0.5


def camera_px() -> int:
    """The square render size of every camera: $AMP_ROBOCASA_CAMERA_PX, else CAMERA_PX (the VLA
    benchmark renders 256)."""
    raw = os.environ.get(CAMERA_PX_ENV, "").strip()
    if not raw:
        return CAMERA_PX
    if not raw.isdigit() or not 64 <= int(raw) <= 2048:
        raise ValueError(f"{CAMERA_PX_ENV}={raw!r}: a pixel size in 64..2048")
    return int(raw)


def robocasa365_panda_omron(px: int | None = None) -> EmbodimentSpec:
    """The PandaOmron of RoboCasa365 under AMP's joint-target controllers."""
    px = camera_px() if px is None else int(px)
    arm = ArmSpec(name=ARM, joints=JOINTS, q_min=Q_MIN, q_max=Q_MAX, qd_max=QD_MAX,
                  q_home=Q_HOME, base_link=ARM_BASE, flange_link=FLANGE_LINK,
                  kinematics=Kinematics("chain", DESCRIPTION_SHA256),
                  singularities=(Singularity(1, 0.10, 0.3),))
    gripper = GripperSpec(kind="parallel_jaw", model="linear", stroke_m=0.08,
                          max_width_m=MAX_WIDTH_M, closed_empty=CLOSED_EMPTY,
                          held_below=HELD_BELOW, finger_joints=FINGER_JOINTS,
                          finger_open=FINGER_OPEN, finger_closed=FINGER_CLOSED,
                          tip_reach_m=TIP_REACH_M)
    hand = EndEffectorSpec(name=HAND, arm=ARM, ee_link=EE_LINK, T_flange_ee=T_FLANGE_EE,
                           T_ee_tcp=T_EE_TCP, gripper=gripper, closing_axis="x",
                           approach_axis="z")
    torso = JointGroupSpec(name=TORSO_GROUP, kind="torso", joints=TORSO, q_min=TORSO_MIN,
                           q_max=TORSO_MAX, qd_max=TORSO_QD, q_home=TORSO_HOME, base_link=ROOT,
                           tip_link=TORSO_TIP, carries=(ARM,))
    return EmbodimentSpec(
        name=NAME, arms=(arm,), end_effectors=(hand,),
        cameras=tuple(CameraSpec(n, px, px, mount=mount, depth=True, role=role)
                      for n, mount, role in CAMERAS),
        action=(ActionSegment("base_pose_delta", BASE, 3),
                ActionSegment("joint_pos_abs", TORSO_GROUP, 1),
                ActionSegment("joint_pos_abs", ARM, len(JOINTS)),
                ActionSegment("gripper01", HAND, 1)),
        control_dt=CONTROL_DT,
        drive=DriveSpec(tau_s=TAU_S, tau_band_s=TAU_BAND_S, hold_offset_max=HOLD_OFFSET_MAX,
                        groups=(GroupDriveSpec(TORSO_GROUP, TORSO_TAU_S, TORSO_TAU_BAND_S),
                                GroupDriveSpec(BASE, BASE_TAU_S, BASE_TAU_BAND_S))),
        workspace=WorkspaceSpec(support=SUPPORT, box=WORKSPACE_BOX),
        base=BaseSpec(name=BASE, joints=BASE_JOINTS, qd_max=BASE_QD),
        joint_groups=(torso,))


EMBODIMENTS = {TASK_SET: robocasa365_panda_omron}


def controller_config() -> dict:
    """The composite controller the adapter builds the env with: RoboCasa's default_pandaomron.json
    with the arm and the torso on JOINT_POSITION, the base unchanged.

    Their input is a delta (robosuite: goal = q at the policy step + scaled input), not "absolute":
    robocasa's reset settles the scene under a zero action (kitchen.py:1136), which an absolute
    controller reads as q = 0. The adapter sends (target - q) / ARM_DELTA_RANGE, so the goal is the
    absolute target and a zero action holds, as under RoboCasa's own controllers."""
    arm = {"type": "JOINT_POSITION", "input_type": "delta", "kp": ARM_KP, "damping_ratio": 1,
           "impedance_mode": "fixed", "kp_limits": [0, 300], "damping_ratio_limits": [0, 10],
           "qpos_limits": None, "interpolation": None, "ramp_ratio": 0.2, "input_max": 1,
           "input_min": -1, "output_max": ARM_DELTA_RANGE, "output_min": -ARM_DELTA_RANGE,
           "gripper": {"type": "GRIP"}}
    torso = {"type": "JOINT_POSITION", "input_type": "delta", "kp": TORSO_KP, "damping_ratio": 1,
             "impedance_mode": "fixed", "qpos_limits": None, "interpolation": None,
             "input_max": 1, "input_min": -1, "output_max": TORSO_DELTA_RANGE,
             "output_min": -TORSO_DELTA_RANGE}
    return {"type": "HYBRID_MOBILE_BASE",
            "body_parts": {"arms": {"right": arm}, "torso": torso,
                           "base": {"type": "JOINT_VELOCITY", "interpolation": "null"}}}
