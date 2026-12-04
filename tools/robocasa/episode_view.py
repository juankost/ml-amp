#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""A self-contained HTML page per episode of an `amp eval capgym` run folder: the outcome, the
episode's video (video_<k>.mp4, written with $AMP_ROBOCASA_VIDEO=1) and every agent turn in order:
its time, tokens and cost, the model's thinking and text, the code it ran, the kernel's output and
the images it was shown, with the env step and the steps left after each call.

    uv run --frozen python tools/robocasa/episode_view.py <run folder> [...]

Writes <run>/view_<Task>_<k>.html (images under <run>/view_assets/) and prints the paths. When a
failure analysis exists (analysis/<Task>.json in the run folder or its parent), also writes
<run>/report_<Task>_<k>.html: the story video (story_<Task>_<k>.mp4, else the motion video) beside
the analysis, with its turn references linking into the step viewer. Read from the episode's trace
(amp.trace); nothing in the run folder is changed."""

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
.turn{border:1px solid #ccc;border-radius:6px;margin:6px 0;padding:4px 12px}
.turn[open]{padding-bottom:10px} .turn>summary.hd{font-weight:600;color:#333;cursor:pointer}
.turn.moved{border-left:5px solid #3a9d5d} .turn.errt{border-left:5px solid #c33}
.snip{font-weight:400;color:#555} .meta{color:#777;font-size:12px}
.toolbar button{margin-right:6px} .analysis{border:2px solid #c9a227;background:#fffbea;
border-radius:8px;padding:6px 16px;margin:14px 0} .analysis h3{margin:10px 0 4px;font-size:14px}
.analysis table{border-collapse:collapse} .analysis td,.analysis th{border:1px solid #ddd;
padding:3px 8px;vertical-align:top;text-align:left} .cat{display:inline-block;background:#333;
color:#fff;border-radius:4px;padding:1px 8px;font-size:12px;margin-right:4px}
.cat.sec{background:#888}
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


def turn_links(text, view: str = "") -> str:
    """Escape text and turn 'turn 12' / 'turns 3-7' mentions into links to the turn blocks of the
    step viewer <view> (this page when empty)."""
    import re

    def sub(m):
        return f'<a href="{esc(view)}#turn-{m.group(2)}">{m.group(0)}</a>'
    return re.sub(r"\b([Tt]urns?\s+)(\d+)", sub, esc(text))


def analysis_html(path: Path, view: str = "") -> str:
    """The failure analysis written by the analysis agents (analysis/<Task>.json), if any."""
    if not path.is_file():
        return ""
    try:
        a = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return f"<div class=analysis><p>analysis file unreadable: {esc(exc)}</p></div>"
    cats = f'<span class=cat>{esc(a.get("category"))}</span>' + "".join(
        f'<span class="cat sec">{esc(c)}</span>' for c in a.get("secondary_categories") or [])
    h = [f"<div class=analysis id=analysis><h2>Failure analysis</h2><p><b>{esc(a.get('headline'))}</b></p>",
         f"<p>{cats} <span class=meta>confidence {esc(a.get('confidence'))}</span></p>",
         f"<h3>What went wrong</h3><p>{turn_links(a.get('what_went_wrong'), view)}</p>",
         f"<h3>Root cause</h3><p>{turn_links(a.get('root_cause'), view)}</p>"]
    if a.get("fixes"):
        h.append("<h3>How to address it</h3><table><tr><th>Layer</th><th>Proposal</th>"
                 "<th>Expected impact</th><th>Effort</th></tr>")
        h += [f"<tr><td>{esc(f.get('layer'))}</td><td>{turn_links(f.get('proposal'), view)}</td>"
              f"<td>{esc(f.get('expected_impact'))}</td><td>{esc(f.get('effort'))}</td></tr>"
              for f in a["fixes"]]
        h.append("</table>")
    h.append(f"<h3>Would more steps help?</h3><p>{esc(a.get('more_steps_would_help'))}</p>")
    if a.get("timeline"):
        h.append("<details><summary>Timeline</summary><table><tr><th>Turns</th><th>Env steps</th>"
                 "<th>What</th></tr>")
        h += [f"<tr><td>{turn_links('turns ' + str(r.get('turns')), view)}</td>"
              f"<td>{esc(r.get('env_steps'))}</td><td>{turn_links(r.get('what'), view)}</td></tr>"
              for r in a["timeline"]]
        h.append("</table></details>")
    if a.get("evidence"):
        h.append("<details><summary>Evidence</summary><table><tr><th>Turn</th><th>Source</th>"
                 "<th>Detail</th></tr>")
        h += [f'<tr><td><a href="{esc(view)}#turn-{esc(r.get("turn"))}">{esc(r.get("turn"))}</a></td>'
              f"<td>{esc(r.get('source'))}</td><td>{turn_links(r.get('detail'), view)}</td></tr>"
              for r in a["evidence"]]
        h.append("</table></details>")
    h.append(f"<p class=meta>source: {esc(path)}</p></div>")
    return "".join(h)


JS = """<script>
function setAll(open){document.querySelectorAll('details.turn').forEach(d=>d.open=open)}
function openMoves(){document.querySelectorAll('details.turn').forEach(d=>d.open=d.classList.contains('moved'))}
function openHash(){const h=location.hash; if(!h.startsWith('#turn-'))return;
 const d=document.querySelector(h); if(d){d.open=true; d.scrollIntoView();}}
window.addEventListener('hashchange',openHash); window.addEventListener('load',openHash);
</script>"""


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
    short = task.removeprefix("robocasa365_")
    vid = video_of(ep, task, k)
    ana = next((c for c in (run / "analysis" / f"{short}.json",
                            run.parent / "analysis" / f"{short}.json") if c.is_file()), None)
    if ana is not None:
        page = report_page(run, short, k, ana, out.name, vid)
        try:
            headline = json.loads(ana.read_text()).get("headline")
        except ValueError:
            headline = ""
        h.append(f'<div class=analysis><b>Failure analysis:</b> {esc(headline)} '
                 f'<a href="{esc(page.name)}">open video + report</a></div>')
    if vid is not None:
        rel = esc(os.path.relpath(vid, run))
        h.append(f'<h2>Video (executed motion only, 20 fps)</h2><video controls src="{rel}"></video>'
                 f'<div class=meta><a href="{rel}">{rel}</a></div>')
    else:
        h.append("<h2>Video</h2><p class=meta>no video_{k}.mp4 (run with AMP_ROBOCASA_VIDEO=1)</p>")
    h.append("<h2>Turns</h2><div class=toolbar><button onclick=\"setAll(true)\">Expand all</button>"
             "<button onclick=\"setAll(false)\">Collapse all</button>"
             "<button onclick=\"openMoves()\">Expand only turns that moved the robot</button>"
             "<span class=meta> green bar: the turn moved the robot; red bar: the turn raised an error</span></div>")
    usage = {e.data.get("turn"): e.data for e in t.by_kind("agent.llm.usage")}
    results = {}
    for e in t.by_kind("agent.tool.result"):
        results[e.data.get("id")] = e
    prev_step = 0
    for e in t.by_kind("agent.llm.response"):
        d = e.data
        n = d.get("turn")
        u = usage.get(n) or {}
        tus = [b for b in d.get("content") or [] if b.get("type") == "tool_use"]
        rs = [results[b.get("id")].data for b in tus if b.get("id") in results]
        step_after = next((r.get("obs", {}).get("step") for r in rs if (r.get("obs") or {}).get("step")
                           is not None), None)
        moved = step_after is not None and prev_step is not None and step_after > prev_step
        errored = any(r.get("error") or r.get("is_error") for r in rs)
        txt = " ".join((b.get("text") or "") for b in d.get("content") or [] if b.get("type") == "text")
        code = next(((b.get("input") or {}).get("code") or b.get("name") or "" for b in tus), "")
        snip = (txt.strip() or code.strip()).splitlines()[0][:110] if (txt.strip() or code.strip()) else ""
        cls = "turn" + (" moved" if moved else "") + (" errt" if errored else "")
        stepinfo = (f"step {step_after}" + (f" (+{step_after - prev_step})" if moved else "")
                    if step_after is not None else "")
        h.append(f'<details class="{cls}" id="turn-{esc(n)}"><summary class=hd>Turn {esc(n)} '
                 f'<span class=meta>+{e.t - t0:.0f} s &middot; model {esc(u.get("latency_s"))} s '
                 f'&middot; {esc(stepinfo)}{" &middot; ERROR" if errored else ""}</span> '
                 f'<span class=snip>{esc(snip)}</span></summary>'
                 f'<div class=meta>{time.strftime("%H:%M:%S", time.localtime(e.t))} &middot; '
                 f'in {esc(u.get("input_tokens"))} (cached {esc(u.get("cache_read_tokens"))}) '
                 f'out {esc(u.get("output_tokens"))} &middot; ${esc(u.get("cost_usd"))}</div>')
        if step_after is not None:
            prev_step = step_after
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
        h.append("</details>")
    rep = first("agent.report")
    if rep is not None:
        h.append(f"<h2>Report</h2>{pre(json.dumps(rep.data.get('report'), indent=1, ensure_ascii=False))}")
    h.append(JS)
    out.write_text("".join(h) + "\n")
    return out


REPORT_CSS = """
body{max-width:none} .cols{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:18px}
.cols>.left{position:sticky;top:8px;align-self:start} .cols .analysis{margin-top:0}
@media (max-width:1100px){.cols{grid-template-columns:1fr} .cols>.left{position:static}}
"""


def report_page(run: Path, short: str, k: int, ana: Path, view: str, vid: Path | None) -> Path:
    """report_<Task>_<k>.html: the video beside the failure analysis, turn links into <view>."""
    story = run / f"story_{short}_{k}.mp4"
    src = story if story.is_file() else vid
    links = [f'<a href="{esc(view)}">step-by-step viewer</a>']
    if vid is not None:
        links.append(f'<a href="{esc(os.path.relpath(vid, run))}">motion-only video</a>')
    video = (f'<video controls src="{esc(os.path.relpath(src, run))}"></video>' if src is not None
             else "<p class=meta>no video</p>")
    cap = ("story video: turn cards (thinking, code, images shown) between the executed motions"
           if src == story else "executed motion only, 20 fps")
    out = run / f"report_{short}_{k}.html"
    out.write_text(
        f"<!doctype html><meta charset=utf-8><title>{esc(short)} ep {k}: failure analysis</title>"
        f"<style>{CSS}{REPORT_CSS}</style><h1>{esc(short)} &middot; episode {k}</h1>"
        f"<p class=meta>{' &middot; '.join(links)}</p><div class=cols><div class=left>{video}"
        f"<div class=meta>{cap}</div></div><div>{analysis_html(ana, view)}</div></div>\n")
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
