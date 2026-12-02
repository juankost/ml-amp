#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""A scripted stand-in for an OpenAI-compatible chat server, so the whole AMP stack (gateway, robot
server, agent loop, bubblewrap kernel, simulator) runs with no model and no paid API.

Each completion is streamed as the openai-chat client expects. What it answers depends only on the
tool calls already in the conversation: first one `python` call running --program, then
`finish_episode`, then `submit_report`. Every request is logged (size, the last tool result's head)
to --log.

    python tools/robocasa/fake_openai.py --port 18471 --program prog.py --log fake.jsonl
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPORT = {"outcome_belief": "unsure",
          "interpretation": "Scripted integration run: no model; a fixed program ran.",
          "plan": "Run the fixed program, finish, report.",
          "steps": [{"what": "ran the scripted program", "why": "integration test",
                     "result": "see the python tool result"}],
          "key_images": [], "diagnosis": "scripted run, no diagnosis", "lessons": "none"}


def used(messages: list) -> list[str]:
    """The tool names the assistant has called so far, in order."""
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                out.append((tc.get("function") or {}).get("name"))
    return out


def last_tool_text(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") == "tool":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return str(c)
    return ""


def answer(messages: list, program: str) -> tuple[str, dict]:
    calls = used(messages)
    if "python" not in calls:
        return "python", {"code": program, "timeout_s": 3000}
    if "finish_episode" not in calls and "submit_report" not in calls:
        return "finish_episode", {"reason": "scripted program done"}
    return "submit_report", REPORT


class Handler(BaseHTTPRequestHandler):
    program = ""
    log_path: Path | None = None
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        msgs = body.get("messages") or []
        name, args = answer(msgs, self.program)
        with self.lock, open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "path": self.path, "model": body.get("model"),
                                "n_messages": len(msgs), "bytes": n, "answer": name,
                                "keys": sorted(body),
                                "last_tool_result": last_tool_text(msgs)[:6000]}) + "\n")
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        base = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                "model": body.get("model")}
        send({**base, "choices": [{"index": 0, "delta": {
            "role": "assistant", "reasoning_content": f"Scripted: calling {name}."}}]})
        send({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}}]})
        send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        send({**base, "choices": [], "usage": {"prompt_tokens": n // 4, "completion_tokens": 50,
                                                "total_tokens": n // 4 + 50}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--program", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    a = ap.parse_args()
    Handler.program = a.program.read_text()
    Handler.log_path = a.log
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
