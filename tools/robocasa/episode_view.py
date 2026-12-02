#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""A self-contained HTML page per episode of an `amp eval capgym` run folder: the outcome, the
episode's video (video_<k>.mp4, written with $AMP_ROBOCASA_VIDEO=1) and every agent turn in order:
its time, tokens and cost, the model's thinking and text, the code it ran, the kernel's output and
the images it was shown, with the env step and the steps left after each call.

    uv run --frozen python tools/robocasa/episode_view.py <run folder> [...]

Writes <run>/view_<Task>_<k>.html (images under <run>/view_assets/) and prints the paths. Read
from the episode's trace (amp.trace); nothing in the run folder is changed."""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

from amp.trace import reader
from amp.trace.blobs import read_blob

CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:16px;color:#222}
h1{font-size:20px;margin:4px 0} h2{font-size:16px;margin:18px 0 6px}
table.kv td{padding:1px 10px 1px 0;vertical-align:top} table.kv td:first-child{color:#666}
.turn{border:1px solid #ccc;border-radius:6px;margin:14px 0;padding:8px 12px}
.turn>.hd{font-weight:600;color:#333} .meta{color:#777;font-size:12px}
pre{background:#f6f6f6;padding:8px;overflow-x:auto;white-space:pre-wrap;word-break:break-word;
margin:6px 0;font-size:12.5px} pre.code{background:#eef3fb} pre.err{background:#fbeeee}
pre.think{background:#fbf8ec} details>summary{cursor:pointer;color:#555;margin:4px 0}
.imgs img{max-width:380px;margin:4px;border:1px solid #ddd;vertical-align:top}
.ok{color:#08702a;font-weight:600} .bad{color:#a01010;font-weight:600} video{max-width:100%}
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pre(text, cls="", limit=60000) -> str:
    if text is None or text == "":
        return ""
    s = str(text)
    if len(s) > limit:
        s = s[:limit] + f"\n... [{len(s) - limit} more characters cut by the viewer]"
    return f'<pre class="{cls}">{esc(s)}</pre>'


def episodes(run: Path) -> list[Path]:
    return sorted(p for p in run.glob("*/agentic/episodes/*") if p.is_dir()
                  and not p.name.startswith("_") and (p / "trace").is_dir())


def video_of(ep: Path, task: str, k: int) -> Path | None:
    config = ep.parents[2]
    found = sorted(config.glob(f"robolab_*/{task}/video_{k}.mp4"))
    return found[-1] if found else None


class Assets:
    def __init__(self, root: Path, rel_to: Path, trace_dir: Path):
        self.root, self.rel_to, self.tdir = root, rel_to, trace_dir
        self.n = 0

    def image(self, blob: dict) -> str | None:
        ref = (blob or {}).get("ref")
        if not ref:
            return None
        try:
            data = read_blob(self.tdir, ref)
        except (OSError, ValueError):
            return None
        if not blob.get("b64", True):
            import base64

            try:
                data = base64.b64decode(data)
            except ValueError:
                return None
        ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(
            blob.get("mime") or "", "png")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{Path(ref).name.split('.')[0][:16]}.{ext}"
        if not path.exists():
            path.write_bytes(data)
        return os.path.relpath(path, self.rel_to)


def blocks_html(content, assets: Assets) -> str:
    """A tool result's content blocks (text and images) as HTML."""
    out, imgs = [], []
    for b in content if isinstance(content, list) else []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            out.append(pre(b.get("text")))
        elif b.get("type") == "image":
            src = assets.image((b.get("source") or {}).get("data_blob"))
            if src:
                imgs.append(f'<a href="{esc(src)}"><img src="{esc(src)}"></a>')
    if imgs:
        out.append('<div class="imgs">' + "".join(imgs) + "</div>")
    return "".join(out)


def render(ep: Path, run: Path) -> Path:
    t = reader.load(ep)
    first = lambda k: (t.by_kind(k) or [None])[0]  # noqa: E731
    result = {}
    if (ep / "robot_result.json").is_file():
        result = json.loads((ep / "robot_result.json").read_text())
    meta = json.loads((ep / "meta.json").read_text()) if (ep / "meta.json").is_file() else {}
    end = first("eval.episode.end")
    endd = end.data if end else {}
    begin = first("eval.episode.begin")
    t0 = begin.t if begin else (t.events[0].t if t.events else 0.0)
    task = endd.get("task") or (meta.get("claim") or {}).get("task") or ep.name.split("__")[0]
    k = int(endd.get("episode", (meta.get("claim") or {}).get("episode", 0)) or 0)
    out = run / f"view_{task.removeprefix('robocasa365_')}_{k}.html"
    assets = Assets(run / "view_assets" / ep.name, run, t.dir)
    unit = (result.get("capx") or {}).get("unit") or {}
    instr = result.get("instruction") or (meta.get("claim") or {}).get("instruction")
    succ = endd.get("success")
    agent = (begin.data if begin else {}).get("agent")
    rows = [("task", esc(task)), ("instruction", esc(instr)),
            ("success", f'<span class="{"ok" if succ else "bad"}">{esc(succ)}</span>'),
            ("ended", f"{esc(endd.get('end'))} / {esc(endd.get('end_reason'))}; robot side: "
                      f"{esc(result.get('end_reason'))}, ended by {esc(result.get('ended_by'))}"),
            ("env steps", f"{esc(result.get('episode_step'))} of {esc(unit.get('max_steps'))}"),
            ("agent", esc(agent)),
            ("turns / cost", f"{esc(endd.get('turns'))} turns, ${esc(endd.get('cost_usd'))}"),
            ("tokens", esc(json.dumps(endd.get("tokens")))),
            ("wall", esc(json.dumps(endd.get("timings")))),
            ("scene", f"seed {esc(unit.get('seed'))}, {esc(unit.get('reset_schedule'))}, "
                      f"fingerprint {esc(str((result.get('capx') or {}).get('fingerprint'))[:16])}"),
            ("episode dir", esc(ep))]
    h = [f"<!doctype html><meta charset=utf-8><title>{esc(task)} ep {k}</title>",
         f"<style>{CSS}</style><h1>{esc(task)} &middot; episode {k}</h1><table class=kv>"]
    h += [f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows]
    h.append("</table>")
    vid = video_of(ep, task, k)
    if vid is not None:
        rel = esc(os.path.relpath(vid, run))
        h.append(f'<h2>Video (executed motion only, 20 fps)</h2><video controls src="{rel}"></video>'
                 f'<div class=meta><a href="{rel}">{rel}</a></div>')
    else:
        h.append("<h2>Video</h2><p class=meta>no video_{k}.mp4 (run with AMP_ROBOCASA_VIDEO=1)</p>")
    h.append("<h2>Turns</h2>")
    usage = {e.data.get("turn"): e.data for e in t.by_kind("agent.llm.usage")}
    results = {}
    for e in t.by_kind("agent.tool.result"):
        results[e.data.get("id")] = e
    for e in t.by_kind("agent.llm.response"):
        d = e.data
        n = d.get("turn")
        u = usage.get(n) or {}
        h.append(f'<div class=turn><div class=hd>Turn {esc(n)} <span class=meta>'
                 f'+{e.t - t0:.1f} s ({time.strftime("%H:%M:%S", time.localtime(e.t))}) &middot; '
                 f'in {esc(u.get("input_tokens"))} (cached {esc(u.get("cache_read_tokens"))}) '
                 f'out {esc(u.get("output_tokens"))} (thinking {esc(u.get("thinking_tokens"))}) '
                 f'&middot; ${esc(u.get("cost_usd"))} &middot; model {esc(u.get("latency_s"))} s'
                 f'</span></div>')
        for b in d.get("content") or []:
            kind = b.get("type")
            if kind == "thinking":
                h.append(f"<details open><summary>thinking</summary>{pre(b.get('thinking'), 'think')}"
                         "</details>")
            elif kind == "text":
                h.append(pre(b.get("text")))
            elif kind == "tool_use":
                inp = b.get("input") or {}
                if b.get("name") == "python":
                    h.append(f"<div class=meta>python</div>{pre(inp.get('code'), 'code')}")
                else:
                    h.append(f"<div class=meta>{esc(b.get('name'))}</div>"
                             f"{pre(json.dumps(inp, indent=1, ensure_ascii=False), 'code')}")
                r = results.get(b.get("id"))
                if r is not None:
                    rd = r.data
                    o = rd.get("obs") or {}
                    h.append(f'<div class=meta>result after {esc(rd.get("duration_s"))} s &middot; '
                             f'env step {esc(o.get("step"))}, {esc(o.get("steps_left"))} left, '
                             f'mode {esc(o.get("mode"))}</div>')
                    if rd.get("error"):
                        h.append(pre(rd.get("error"), "err"))
                    h.append(blocks_html(rd.get("content"), assets))
        h.append("</div>")
    rep = first("agent.report")
    if rep is not None:
        h.append(f"<h2>Report</h2>{pre(json.dumps(rep.data.get('report'), indent=1, ensure_ascii=False))}")
    out.write_text("".join(h) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    a = ap.parse_args()
    n = 0
    for run in a.runs:
        for ep in episodes(run.resolve()):
            print(render(ep, run.resolve()))
            n += 1
    if not n:
        sys.exit("no finished episode (…/agentic/episodes/<task>__<id>/trace) under " +
                 ", ".join(map(str, a.runs)))


if __name__ == "__main__":
    main()
