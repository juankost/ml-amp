#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""A watchable "story" mp4 of one AMP RoboCasa episode: the simulator view next to the agent's turns.

The adapter's video_0.mp4 holds only executed motion (the simulator is paused while the model
thinks), so a 15-minute episode is ~10 s of video. This interleaves it with one card per agent turn:
left, the 2x2 simulator view (frozen while the model thinks, playing at real speed while the robot
moves); right, the turn number, wall-clock time, model latency, env step, the end of the model's
thinking, the code it ran, and thumbnails of the images it chose to look at.

  <robocasa365 venv python> tools/robocasa/story_video.py <run folder> [--card-s 2.0]
writes <run folder>/story_<Task>_<k>.mp4 for every episode (H.264, plays in browsers and VS Code)."""

from __future__ import annotations

import argparse
import json
import textwrap
from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 20
PANEL_W = 720
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size: int, mono: bool = False):
    name = "DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


F_HEAD, F_BODY, F_CODE, F_SMALL = font(22), font(16), font(14, mono=True), font(14)


def load_turns(agent_jsonl: Path) -> tuple[list[dict], dict, float]:
    """Per turn: start time, model latency, thinking, text, code, shown images, env step after."""
    rows = [json.loads(line) for line in agent_jsonl.open()]
    t0 = rows[0]["t"]
    turns: dict[int, dict] = {}
    report: dict = {}
    for r in rows:
        k, d = r["kind"], r["data"]
        if k == "agent.turn.begin":
            turns[d["turn"]] = {
                "turn": d["turn"],
                "t": r["t"] - t0,
                "thinking": "",
                "text": "",
                "code": "",
                "tool": "",
                "shown": [],
                "step": None,
                "latency": 0.0,
                "error": False,
            }
        elif k == "agent.llm.response" and d["turn"] in turns:
            tr = turns[d["turn"]]
            for c in d["content"]:
                if c["type"] == "thinking":
                    tr["thinking"] += c.get("thinking") or c.get("text") or ""
                elif c["type"] == "text":
                    tr["text"] += c.get("text", "")
                elif c["type"] == "tool_use":
                    tr["tool"] = c["name"]
                    inp = c.get("input") or {}
                    tr["code"] = inp.get("code") or json.dumps(inp, indent=1)
        elif k == "agent.llm.usage" and d["turn"] in turns:
            turns[d["turn"]]["latency"] = d.get("latency_s") or 0.0
        elif k == "agent.tool.result" and d["turn"] in turns:
            tr = turns[d["turn"]]
            tr["shown"] = [s["path"] for s in d.get("shown") or []]
            tr["step"] = (d.get("obs") or {}).get("step")
            tr["error"] = bool(d.get("is_error"))
        elif k == "agent.report":
            report = d.get("report") or {}
    end_t = rows[-1]["t"] - t0
    return [turns[k] for k in sorted(turns)], report, end_t


def wrap(text: str, width: int, max_lines: int, tail: bool = False) -> list[str]:
    lines: list[str] = []
    for para in text.strip().splitlines():
        lines += textwrap.wrap(para, width) or [""]
    if len(lines) > max_lines:
        lines = (
            (["..."] + lines[-(max_lines - 1) :])
            if tail
            else (lines[: max_lines - 1] + ["..."])
        )
    return lines


def panel(
    h: int,
    header: str,
    sub: str,
    sections: Sequence[tuple[str, list[str], object]],
    thumbs: list[np.ndarray],
    colour=(30, 30, 38),
) -> np.ndarray:
    img = Image.new("RGB", (PANEL_W, h), colour)
    dr = ImageDraw.Draw(img)
    dr.text((16, 12), header, font=F_HEAD, fill=(255, 255, 255))
    dr.text((16, 44), sub, font=F_SMALL, fill=(190, 190, 200))
    y = 74
    thumb_h = 300 if thumbs else 0
    for title, lines, f in sections:
        if not lines:
            continue
        dr.text((16, y), title, font=F_SMALL, fill=(130, 190, 255))
        y += 20
        for ln in lines:
            if y > h - thumb_h - 30:
                break
            dr.text((16, y), ln, font=f, fill=(225, 225, 225))
            y += 18 if f is F_CODE else 20
        y += 10
    if thumbs:
        dr.text(
            (16, h - thumb_h - 22),
            "images the agent looked at this turn",
            font=F_SMALL,
            fill=(130, 190, 255),
        )
        x = 16
        for th in thumbs[:2]:
            t = Image.fromarray(th)
            t.thumbnail((340, 290))
            img.paste(t, (x, h - thumb_h))
            x += t.width + 8
    return np.asarray(img)


def label(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame.copy())
    dr = ImageDraw.Draw(img)
    w = dr.textlength(text, font=F_HEAD)
    dr.rectangle(
        [
            frame.shape[1] - w - 28,
            frame.shape[0] - 44,
            frame.shape[1] - 4,
            frame.shape[0] - 6,
        ],
        fill=(0, 0, 0),
    )
    dr.text(
        (frame.shape[1] - w - 16, frame.shape[0] - 40),
        text,
        font=F_HEAD,
        fill=(255, 210, 80),
    )
    return np.asarray(img)


class Frames:
    """Sequential access to the motion video without holding it in memory (composite tasks run
    thousands of steps): get(k) advances the reader to frame k; k never decreases."""

    def __init__(self, path: Path):
        self.r = imageio.get_reader(str(path))
        self.it = iter(self.r)
        self.k, self.cur = 0, next(self.it)
        self.n = self.r.count_frames()

    def get(self, k: int) -> np.ndarray:
        k = min(k, self.n - 1)
        while self.k < k:
            try:
                self.cur = next(self.it)
            except StopIteration:
                break
            self.k += 1
        return self.cur


def episodes(run: Path) -> list[Path]:
    return sorted(p for p in run.glob("*/agentic/episodes/*") if p.is_dir()
                  and not p.name.startswith("_") and (p / "trace" / "agent.jsonl").is_file())


def unit_of(ep: Path) -> dict:
    """The episode's unit record (agentic/units/<Task>__<k>.json with the episode's id)."""
    for u in (ep.parents[1] / "units").glob("*.json"):
        d = json.loads(u.read_text())
        if d.get("episode_id") and ep.name.endswith(d["episode_id"]):
            return d
    return {}


def make(ep_dir: Path, run: Path, card_s: float, skip_existing: bool = False) -> Path | None:
    unit = unit_of(ep_dir)
    rr = json.loads((ep_dir / "robot_result.json").read_text())
    task_full = unit.get("task") or rr.get("task_name") or ep_dir.name.split("__")[0]
    task = task_full.removeprefix("robocasa365_")
    k = int(unit.get("episode", 0))
    vids = sorted(ep_dir.parents[2].glob(f"robolab_*/{task_full}/video_{k}.mp4"))
    if not vids:
        print(f"{task}: no video, skipped")
        return None
    instruction = rr.get("instruction") or ""
    horizon = (rr.get("horizon") or {}).get("steps_allowed", "?")
    fr = Frames(vids[-1])
    h = fr.cur.shape[0]
    turns, report, end_t = load_turns(ep_dir / "trace" / "agent.jsonl")
    out = run / f"story_{task}_{k}.mp4"
    if skip_existing and out.exists():
        return out
    w = imageio.get_writer(str(out), fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    card_n = max(1, int(round(card_s * FPS)))
    shown_cache: dict[str, np.ndarray] = {}

    def thumbs(paths):
        outl = []
        for p in paths:
            if p not in shown_cache:
                try:
                    shown_cache[p] = np.asarray(Image.open(ep_dir / p).convert("RGB"))
                except OSError:
                    continue
            outl.append(shown_cache[p])
        return outl

    def emit(left: np.ndarray, right: np.ndarray, n: int) -> None:
        both = np.concatenate([left, right], axis=1)
        for _ in range(n):
            w.append_data(both)

    emit(fr.get(0), panel(h, task, "episode start",
                         [("instruction", wrap(instruction, 70, 14), F_BODY)], []), card_n * 2)
    step = 0
    for tr in turns:
        mm, ss = divmod(int(tr["t"]), 60)
        sub = (f"wall +{mm:02d}:{ss:02d}   model {tr['latency']:.1f} s   env step {step}/{horizon}"
               + ("   [error]" if tr["error"] else ""))
        sections = [("model text", wrap(tr["text"], 78, 3), F_BODY),
                    ("thinking (end)", wrap(tr["thinking"], 78, 9, tail=True), F_BODY),
                    (f"{tr['tool'] or 'tool'} call", wrap(tr["code"], 86, 16), F_CODE)]
        emit(label(fr.get(step), "paused: model thinking"),
             panel(h, f"Turn {tr['turn']}", sub, sections, thumbs(tr["shown"])), card_n)
        new = tr["step"] if tr["step"] is not None else step
        if new > step:
            right = panel(h, f"Turn {tr['turn']}: robot moving", sub,
                          [(f"{tr['tool'] or 'tool'} call", wrap(tr["code"], 86, 30), F_CODE)], [],
                          colour=(20, 45, 30))
            for kk in range(step + 1, min(new, fr.n - 1) + 1):
                emit(fr.get(kk), right, 1)
            step = new
    if step < fr.n - 1:  # motion after the agent's last observation (e.g. success fired)
        right = panel(h, "final motion", "", [], [], colour=(20, 45, 30))
        for kk in range(step + 1, fr.n):
            emit(fr.get(kk), right, 1)
    mm, ss = divmod(int(end_t), 60)
    final = [("outcome", [f"benchmark success: {unit.get('success')}",
                          f"agent believed: {report.get('outcome_belief', '?')}",
                          f"turns {len(turns)}   wall {mm:02d}:{ss:02d}   "
                          f"cost ${unit.get('cost_usd') or 0:.3f}",
                          f"env steps {fr.n - 1} of {horizon}"], F_BODY)]
    emit(fr.get(fr.n - 1), panel(h, "Episode over", "", final, []), card_n * 2)
    w.close()
    print(f"wrote {out} ({len(turns)} turns)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--card-s", type=float, default=2.0, help="seconds each turn card is shown")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    for ep in episodes(a.run):
        try:
            make(ep, a.run, a.card_s, a.skip_existing)
        except Exception as exc:  # noqa: BLE001  one bad episode must not stop the rest
            print(f"{ep.name}: story video failed: {exc!r}")


if __name__ == "__main__":
    main()
