#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Shared setup of the RoboCasa365 integration checks: they run in the RoboCasa365 venv with AMP's
src on PYTHONPATH (tools/robocasa/run.sh sets it all)."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

OUT_ENV = "AMP_ROBOCASA_CHECK_OUT"


def out_dir(name: str) -> Path:
    """Where a check writes: $AMP_ROBOCASA_CHECK_OUT/<name>, made."""
    root = os.environ.get(OUT_ENV)
    if not root:
        sys.exit(f"set ${OUT_ENV} to the folder the checks write to")
    p = Path(root) / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def rss_gib() -> float:
    """Peak RSS of this process so far, GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {path}", flush=True)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
