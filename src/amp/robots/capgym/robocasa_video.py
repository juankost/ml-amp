#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Episode videos of RoboCasa365 runs, for people only: the agent never sees them.

With $AMP_ROBOCASA_VIDEO=1 the adapter writes one mp4 per episode (video_<k>.mp4 in the task's
results folder, which AMP copies into the episode's folder). Each frame is one env step, at the
control rate (20 fps, real time): a fixed third-person overview (a free camera placed behind and
to the side of the robot where the episode starts, rendered only for the video) and the agent's
three cameras, under a caption with the step, the horizon, the gripper command and the task's
success. The simulator only steps while the robot moves, so the video holds the executed motion
and none of the model's thinking time."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

VIDEO_ENV = "AMP_ROBOCASA_VIDEO"
TILE = 480
CAPTION = 48
FPS = 20
OVERVIEW = {"azimuth_deg": 35.0, "elevation_deg": -35.0, "distance_m": 2.4, "ahead_m": 0.45,
            "height_m": 0.8}


def enabled() -> bool:
    return os.environ.get(VIDEO_ENV, "").strip() == "1"


class Recorder:
    """Streams the frames of one episode into an H.264 mp4."""

    def __init__(self, path: str, rs, T_world_base: np.ndarray, cameras: Sequence[str],
                 title: str):
        import imageio
        import mujoco

        self.path, self.cameras, self.title = path, tuple(cameras), title
        m = rs.sim.model._model
        self._data = rs.sim.data._data
        self._renderer = mujoco.Renderer(m, TILE, TILE)
        self._opt = rs.sim._render_context_offscreen.vopt
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        T = np.asarray(T_world_base, dtype=np.float64)
        yaw = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
        cam.lookat[:] = T[:3, 3] + T[:3, 0] * OVERVIEW["ahead_m"] + [0.0, 0.0, OVERVIEW["height_m"]]
        cam.distance = OVERVIEW["distance_m"]
        cam.azimuth, cam.elevation = yaw + OVERVIEW["azimuth_deg"], OVERVIEW["elevation_deg"]
        self._cam = cam
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._writer = imageio.get_writer(path, fps=FPS, codec="libx264", quality=7,
                                          macro_block_size=16, ffmpeg_log_level="error")
        self.frames = 0

    def overview(self) -> np.ndarray:
        self._renderer.update_scene(self._data, self._cam, scene_option=self._opt)
        return self._renderer.render().copy()

    def add(self, obs: dict, caption: str) -> None:
        """One frame: obs is robosuite's observation of this step (images bottom-up)."""
        import cv2

        tiles = [self.overview()]
        for c in self.cameras:
            img = np.asarray(obs[f"{c}_image"])[::-1]
            tiles.append(cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA))
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        names = ("overview (video only)", *self.cameras)
        for t, n in zip(tiles, names):
            cv2.putText(t, n, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)
        rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)]
        grid = np.concatenate(rows, 0)
        bar = np.zeros((CAPTION, grid.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, f"{self.title} | {caption}"[:150], (8, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        self._writer.append_data(np.ascontiguousarray(np.concatenate([bar, grid], 0)))
        self.frames += 1

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            self._renderer.close()
