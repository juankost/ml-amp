#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Index of a RoboCasa365 sweep: one row per episode across every run folder under <root>.

  uv run python tools/robocasa/sweep_index.py <root>

Writes <root>/index.html (open it through a local web server rooted at <root>; links are relative)
and <root>/results.md. Rows: task set, task, benchmark success, how the episode ended, env steps
against the horizon, turns, wall time, cost, the agent's own outcome belief, and links to the
episode's step-by-step viewer (view_<Task>_<k>.html) and story video (story_<Task>_<k>.mp4). Tasks
of a run's corpus with no finished episode yet are listed as pending."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path


def runs(root: Path) -> list[tuple[Path, str, str]]:
    """(run folder, task set, settings) from <root>/runs.tsv, in launch order."""
    out = []
    tsv = root / "runs.tsv"
    for line in tsv.read_text().splitlines() if tsv.exists() else []:
        cols = line.split("\t")
        if cols and (root / cols[0]).is_dir():
            out.append(
                (
                    root / cols[0],
                    cols[1].removeprefix("robocasa365-"),
                    " ".join(cols[2:]),
                )
            )
    return out


def report_belief(ep: Path) -> str:
    agent = ep / "trace" / "agent.jsonl"
    belief = ""
    if agent.exists():
        for line in agent.open():
            if '"agent.report"' in line:
                belief = (json.loads(line)["data"].get("report") or {}).get(
                    "outcome_belief", ""
                )
    return belief


def rows_of(run: Path, task_set: str, settings: str) -> list[dict]:
    rows, done = [], set()
    for unit_path in sorted(run.glob("*/agentic/units/*.json")):
        u = json.loads(unit_path.read_text())
        task = u["task"].removeprefix("robocasa365_")
        k = int(u.get("episode", 0))
        eps = [
            p
            for p in (unit_path.parents[1] / "episodes").glob(
                f"*{u.get('episode_id', '?')}"
            )
        ]
        ep = eps[0] if eps else None
        rr = (
            json.loads((ep / "robot_result.json").read_text())
            if ep and (ep / "robot_result.json").exists()
            else {}
        )
        horizon = (rr.get("horizon") or {}).get("steps_allowed")
        view, story = run / f"view_{task}_{k}.html", run / f"story_{task}_{k}.mp4"
        report = run / f"report_{task}_{k}.html"
        rows.append(
            {
                "set": task_set,
                "task": task,
                "episode": k,
                "success": u.get("success"),
                "ended_by": rr.get("ended_by")
                or u.get("end_reason")
                or u.get("status"),
                "steps": rr.get("episode_step"),
                "horizon": horizon,
                "turns": u.get("turns"),
                "wall_min": round((u.get("timings") or {}).get("total_s", 0) / 60, 1),
                "cost": u.get("cost_usd") or 0.0,
                "belief": report_belief(ep) if ep else "",
                "error": u.get("error"),
                "settings": settings,
                "view": view.relative_to(run.parent).as_posix()
                if view.exists()
                else None,
                "story": story.relative_to(run.parent).as_posix()
                if story.exists()
                else None,
                "report": report.relative_to(run.parent).as_posix()
                if report.exists()
                else None,
            }
        )
        ana = run.parent / "analysis" / f"{task}.json"
        if ana.is_file():
            try:
                a = json.loads(ana.read_text())
                rows[-1]["category"], rows[-1]["headline"] = a.get("category"), a.get("headline")
            except ValueError:
                pass
        done.add((task, k))
    summary = run / "summary.json"
    if summary.exists():
        for arm in json.loads(summary.read_text()).get("arms", {}).values():
            for t, st in arm.get("tasks", {}).items():
                task = t.removeprefix("robocasa365_")
                if st.get("missing") and not any(r["task"] == task for r in rows):
                    rows.append(
                        {
                            "set": task_set,
                            "task": task,
                            "episode": 0,
                            "success": None,
                            "ended_by": "pending",
                            "settings": settings,
                        }
                    )
    return rows


def fmt_success(v) -> str:
    return {True: "yes", False: "no"}.get(v, "pending")


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    rows = [r for run, s, st in runs(root) for r in rows_of(run, s, st)]
    sets: dict[str, list[dict]] = {}
    for r in rows:
        sets.setdefault(r["set"], []).append(r)
    md = [
        "| Set | Task | Success | Ended by | Steps / horizon | Turns | Wall (min) | Cost ($) "
        "| Agent believed | Failure category |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    h = [
        "<!doctype html><meta charset=utf-8><title>RoboCasa365 AMP1 sweep</title><style>",
        "body{font:14px system-ui,sans-serif;margin:24px;background:#fafafa}"
        "table{border-collapse:collapse;margin-bottom:28px}td,th{border:1px solid #ccc;"
        "padding:4px 9px;text-align:left}th{background:#eee}.yes{background:#d9f2d9}"
        ".no{background:#f6dada}.pending{background:#eee;color:#777}code{font-size:12px}",
        "</style><h1>AMP1 (DeepSeek V4.1-Flash) on RoboCasa365</h1>",
    ]
    for s, rs in sets.items():
        rs.sort(key=lambda r: r["task"])
        n_ok = sum(1 for r in rs if r["success"] is True)
        n_done = sum(1 for r in rs if r["success"] is not None)
        cost = sum(r.get("cost") or 0 for r in rs)
        h.append(
            f"<h2>{html.escape(s)}: {n_ok}/{n_done} succeeded"
            f" ({len(rs) - n_done} pending), cost ${cost:.2f}</h2>"
            f"<p><code>{html.escape(rs[0]['settings'])}</code></p><table><tr><th>Task</th>"
            "<th>Success</th><th>Ended by</th><th>Steps / horizon</th><th>Turns</th>"
            "<th>Wall (min)</th><th>Cost ($)</th><th>Agent believed</th><th>Step viewer</th>"
            "<th>Story video</th><th>Failure category</th><th>Failure analysis</th></tr>"
        )
        for r in rs:
            ok = fmt_success(r["success"])
            steps = (
                f"{r.get('steps')} / {r.get('horizon')}"
                if r.get("steps") is not None
                else ""
            )
            link = lambda p, t: f'<a href="{html.escape(p)}">{t}</a>' if p else ""  # noqa: E731
            h.append(
                f"<tr class={ok}><td>{html.escape(r['task'])}</td><td>{ok}</td>"
                f"<td>{html.escape(str(r.get('ended_by') or ''))}</td><td>{steps}</td>"
                f"<td>{r.get('turns') or ''}</td><td>{r.get('wall_min') or ''}</td>"
                f"<td>{(r.get('cost') or 0):.3f}</td><td>{html.escape(r.get('belief') or '')}"
                f"</td><td>{link(r.get('view'), 'steps')}</td>"
                f"<td>{link(r.get('story'), 'video')}</td>"
                f"<td>{html.escape(r.get('category') or '')}</td><td>"
                + (link(r["report"], html.escape(r["headline"]))
                   if r.get("headline") and r.get("report") else "")
                + "</td></tr>"
            )
            md.append(
                f"| {s} | {r['task']} | {ok} | {r.get('ended_by') or ''} | {steps} | "
                f"{r.get('turns') or ''} | {r.get('wall_min') or ''} | "
                f"{(r.get('cost') or 0):.3f} | {r.get('belief') or ''} | "
                f"{r.get('category') or ''} |"
            )
        h.append("</table>")
    (root / "index.html").write_text("\n".join(h) + "\n")
    (root / "results.md").write_text("\n".join(md) + "\n")
    print(f"wrote {root / 'index.html'} and results.md ({len(rows)} rows)")


if __name__ == "__main__":
    main()
