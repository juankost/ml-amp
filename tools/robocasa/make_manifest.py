#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Write the robocasa365 section of the capgym manifest from the installed robocasa's registry.

Per task of each set: its index in the set, env seed (seed + index % seed_shard: Embodied-AI's
pi0.5 eval seeds env i of a 6-task shard with 100 + i, and runs atomic_seen as three shards in
registry order), registry horizon, and episode 0's instruction (ep_meta lang), read by building the
task with the adapter itself and resetting it as its episode 0.

    tools/robocasa/run.sh make_manifest.py [--sets atomic_seen,...] [--manifest PATH]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from _common import Timer, out_dir, rss_gib, write

from amp.benchmarks import capgym
from amp.robots.capgym import embodiment_robocasa as ER
from amp.robots.capgym import official_robocasa as O

SEED, SHARD, SPLIT, TRIALS = 100, 6, "pretrain", 50
SEED_NOTE = ("env seed = 100 + index % 6: Embodied-AI's pi05_eval_robocasa365 (seed 100) runs "
             "a set as 6-task shards in registry order, env i of a shard seeded 100 + i "
             "(docs/en/robocasa365_pi05.md); episode 0 is the first reset after construction, "
             "episode k > 0 the reset at fixed_scene_round k")
TRIALS_NOTE = "RoboCasa365's protocol scores 50 episodes per task"


def head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(capgym.ROBOCASA_SETS))
    ap.add_argument("--manifest", type=Path, default=capgym.DEFAULT_MANIFEST)
    a = ap.parse_args()
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
    import robocasa
    import robosuite

    G = O.gym_env_module()
    doc = json.loads(a.manifest.read_text())
    old = (doc.get("robocasa365") or {}).get("tasks", {})
    tasks, report = dict(old), {}
    for ts in a.sets.split(","):
        for i, name in enumerate(TASK_SET_REGISTRY[ts]):
            unit = capgym.ROBOCASA_PREFIX + name
            t = capgym.RobocasaTask(
                name=unit, task_set=ER.TASK_SET, robocasa_task=name, robocasa_task_set=ts,
                index=i, split=SPLIT, env_seed=SEED + i % SHARD,
                horizon=G.get_task_horizon(name), control_freq=20, trials=TRIALS,
                instruction="?", instruction_source=capgym.ROBOCASA_INSTRUCTION_SOURCE)
            ad = O.RobocasaAdapter(tasks={unit: t})
            try:
                with Timer() as tb:
                    ad.load(unit)
                with Timer() as tr:
                    ad.reset(0)
                instruction = ad.instruction
                report[unit] = {"ok": True, "build_s": tb.s, "reset_s": tr.s,
                                "instruction": instruction, "rss_gib": rss_gib()}
            except Exception as exc:  # noqa: BLE001
                report[unit] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
                print(f"{unit}: FAILED {report[unit]['error']}", flush=True)
                continue
            finally:
                ad.close()
            tasks[unit] = {"task_set": ER.TASK_SET, "robocasa_task": name,
                           "robocasa_task_set": ts, "index": i, "env_seed": t.env_seed,
                           "horizon": t.horizon, "trials": TRIALS, "instruction": instruction,
                           "instruction_source": capgym.ROBOCASA_INSTRUCTION_SOURCE}
            print(f"{unit}: seed {t.env_seed} horizon {t.horizon} {instruction!r} "
                  f"(build {tb.s:.1f}s reset {tr.s:.1f}s)", flush=True)
    rc_root = Path(robocasa.__file__).resolve().parents[1]
    rs_root = Path(robosuite.__file__).resolve().parents[1]
    doc["robocasa365"] = {"robocasa_commit": head(rc_root), "robosuite_commit": head(rs_root),
                          "embodied_ai_commit": head(O.embodied_ai_root()), "split": SPLIT,
                          "seed": SEED, "seed_shard": SHARD, "control_freq": 20,
                          "seed_note": SEED_NOTE, "trials_note": TRIALS_NOTE,
                          "tasks": dict(sorted(tasks.items()))}
    a.manifest.write_text(json.dumps(doc, indent=1) + "\n")
    capgym.parse(doc, str(a.manifest))
    print(f"wrote {a.manifest} ({len(tasks)} robocasa365 tasks)")
    write(out_dir("manifest") / "make_manifest.json", report)


if __name__ == "__main__":
    main()
