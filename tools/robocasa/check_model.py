#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Check 6, offline: what `amp eval capgym --model deepseek-v4.1-flash` would send, from the models
file in $AMP_MODELS_FILE: the resolved server, the client AMP builds and the first request body
(model, max_tokens, reasoning_effort, chat_template_kwargs, tools), built and printed, never sent.

    AMP_MODELS_FILE=models.yaml uv run --frozen python tools/robocasa/check_model.py [--model K]
"""

from __future__ import annotations

import argparse
import json

from amp.agents import modelconfig
from amp.agents.factory import build_llm
from amp.agents.models import get_model
from amp.contracts.model import AgentProfile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    a = ap.parse_args()
    spec = get_model(a.model)
    r = modelconfig.resolve(spec)
    llm = build_llm(AgentProfile(model=spec))
    tool = {"name": "python", "description": "run code",
            "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}}}
    body = llm.build(system=[{"type": "text", "text": "system"}],
                     messages=[{"role": "user", "content": "hello"}], tools=[tool])
    out = {"model_key": spec.key, "model_id": spec.model_id, "resolved": r.describe(),
           "price_per_mtok": r.price_per_mtok, "url": llm.url.geturl(),
           "reasoning": llm.thinking, "client_max_tokens": llm.max_tokens,
           "body": {k: v for k, v in body.items() if k not in ("messages", "tools")},
           "body_tools": [t["function"]["name"] for t in body.get("tools", [])]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
