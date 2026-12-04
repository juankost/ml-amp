#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Plain-text dump of one AMP episode for failure analysis.

  python3 tools/robocasa/trace_dump.py <episode dir> [--full] [--turns A-B]

Prints the instruction, the outcome (robot_result.json), then per turn: wall time, model latency,
output tokens, env step after the turn, error flag, the model's text, thinking (truncated unless
--full), the code, stdout/stderr (truncated unless --full) and the images shown (paths under the
episode dir, viewable as PNG). Ends with the agent's final report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cut(s: str, n: int, full: bool) -> str:
    s = (s or "").strip()
    return (
        s
        if full or len(s) <= n
        else s[: n // 2] + f"\n  [... {len(s) - n} chars cut ...]\n" + s[-n // 2 :]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", type=Path)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--turns", default="")
    a = ap.parse_args()
    ep = a.episode
    lo, hi = (int(x) for x in a.turns.split("-")) if a.turns else (0, 10**9)
    rr = (
        json.loads((ep / "robot_result.json").read_text())
        if (ep / "robot_result.json").exists()
        else {}
    )
    print("INSTRUCTION:\n" + (rr.get("instruction") or ""))
    print(
        f"\nOUTCOME: success={rr.get('success')} ended_by={rr.get('ended_by')} "
        f"steps={rr.get('episode_step')} horizon={(rr.get('horizon') or {}).get('steps_allowed')}"
    )
    rows = [json.loads(line) for line in (ep / "trace" / "agent.jsonl").open()]
    t0 = rows[0]["t"]
    turns: dict[int, dict] = {}
    report = None
    for r in rows:
        k, d = r["kind"], r["data"]
        t = d.get("turn") if isinstance(d, dict) else None
        if k == "agent.turn.begin":
            turns[t] = {
                "t": r["t"] - t0,
                "text": "",
                "thinking": "",
                "code": "",
                "res": {},
                "use": {},
            }
        elif k == "agent.llm.response" and t in turns:
            for c in d["content"]:
                if c["type"] == "thinking":
                    turns[t]["thinking"] += c.get("thinking") or ""
                elif c["type"] == "text":
                    turns[t]["text"] += c.get("text") or ""
                elif c["type"] == "tool_use":
                    inp = c.get("input") or {}
                    turns[t]["code"] = f"[{c['name']}] " + (
                        inp.get("code") or json.dumps(inp)
                    )
        elif k == "agent.llm.usage" and t in turns:
            turns[t]["use"] = d
        elif k == "agent.tool.result" and t in turns:
            turns[t]["res"] = d
        elif k == "agent.report":
            report = d.get("report")
    lim = 10**9 if a.full else 1
    for n in sorted(turns):
        if not lo <= n <= hi:
            continue
        tr, res, use = turns[n], turns[n]["res"], turns[n]["use"]
        step = (res.get("obs") or {}).get("step")
        print(
            f"\n===== TURN {n}  wall +{tr['t']:.0f}s  model {use.get('latency_s', 0):.1f}s  "
            f"out {use.get('output_tokens')}  env_step_after {step}"
            + ("  ERROR" if res.get("is_error") else "")
            + " ====="
        )
        if tr["text"].strip():
            print("TEXT: " + cut(tr["text"], 1500 * lim, a.full))
        if tr["thinking"].strip():
            print("THINKING: " + cut(tr["thinking"], 2500 * lim, a.full))
        print("CODE: " + cut(tr["code"], 3000 * lim, a.full))
        out = (res.get("stdout") or "") + (
            "\nSTDERR: " + res["stderr"] if res.get("stderr") else ""
        )
        if res.get("error"):
            out += f"\nERROR: {res['error']}"
        print("OUTPUT: " + cut(out, 2000 * lim, a.full))
        if res.get("shown"):
            print("IMAGES: " + ", ".join(s["path"] for s in res["shown"]))
    print(
        "\nFINAL REPORT:\n" + json.dumps(report, indent=1)[: 10**9 if a.full else 6000]
    )


if __name__ == "__main__":
    main()
