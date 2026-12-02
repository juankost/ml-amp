#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Per-task success criteria for RoboCasa365, appended to the instruction when enabled.

Each note paraphrases the task's own `_check_success()` (cited per entry) so the agent knows what
the benchmark scores, including conditions with no visible feedback. Off by default: set
AMP_ROBOCASA_SUCCESS_NOTES=1. The episode record carries the note, so runs with and without it
stay distinguishable."""

from __future__ import annotations

import os

ENV = "AMP_ROBOCASA_SUCCESS_NOTES"

NOTES: dict[str, str] = {
    # robocasa/environments/kitchen/atomic/kitchen_microwave.py MicrowavePressButton._check_success
    # and robocasa/models/fixtures/microwave.py update_state / gripper_button_far (th=0.15)
    "TurnOnMicrowave": (
        "The microwave switches on the moment any part of the gripper touches its START button "
        "while the door is closed. Nothing visible changes when that happens (no light, no display "
        "change). The task counts as complete only when the microwave is on AND the gripper's "
        "end-effector is more than 15 cm from the START button. Success is checked after every "
        "motion step."
    ),
    "TurnOffMicrowave": (
        "The microwave switches off the moment any part of the gripper touches its STOP button "
        "(or when its door is opened). Nothing visible changes when that happens. The task counts "
        "as complete only when the microwave is off AND the gripper's end-effector is more than "
        "15 cm from the STOP button. Success is checked after every motion step."
    ),
}


def enabled() -> bool:
    return os.environ.get(ENV, "").strip() not in ("", "0", "false", "no")


def note(robocasa_task: str) -> str | None:
    """The task's success note when notes are enabled, else None."""
    return NOTES.get(robocasa_task) if enabled() else None


def task_state(rs) -> dict:
    """Privileged fixture state for our logs and video caption only, never for the agent."""
    out: dict = {}
    mw = getattr(rs, "microwave", None)
    if mw is not None:
        try:
            out["mw_on"] = bool(mw.get_state()["turned_on"])
        except Exception:  # noqa: BLE001
            pass
    return out
