#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Check 1: the adapter loads every task of a set, resets episode 0 and renders every camera with
depth; and AMP's construction (joint controller, depth on) builds the same scene as Embodied-AI's
own (scene_meta_sha of both, for the first --same tasks).

    tools/robocasa/run.sh check_smoke.py [--set atomic_seen] [--same 3]
"""

from __future__ import annotations

import argparse

import numpy as np
from _common import Timer, out_dir, rss_gib, write

from amp.benchmarks import capgym
from amp.robots.capgym import official_robocasa as O
from amp.robots.capgym.client import pack_frame, rig


def contact_sheet(frames: dict, path) -> None:
    """One PNG per task: each camera's rgb over its depth, small."""
    from PIL import Image

    tiles = []
    for name, f in frames.items():
        row = []
        for c in f.cameras.values():
            rgb = Image.fromarray(c.rgb).resize((192, 192))
            d = np.nan_to_num(c.depth, nan=0.0)
            d8 = (255 * np.clip(d / 3.0, 0, 1)).astype(np.uint8)
            row += [rgb, Image.fromarray(d8).convert("RGB").resize((192, 192))]
        tiles.append((name, row))
    w = 192 * max(len(r) for _, r in tiles)
    sheet = Image.new("RGB", (w, 192 * len(tiles)))
    for i, (_, row) in enumerate(tiles):
        for j, im in enumerate(row):
            sheet.paste(im, (192 * j, 192 * i))
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="atomic_seen")
    ap.add_argument("--same", type=int, default=3,
                    help="compare AMP's and Embodied-AI's own construction on the first N tasks")
    a = ap.parse_args()
    out = out_dir("smoke")
    tasks = {n: t for n, t in capgym.robocasa_tasks().items() if t.robocasa_task_set == a.set}
    tasks = dict(sorted(tasks.items(), key=lambda kv: kv[1].index))
    G = O.gym_env_module()
    report, frames = {}, {}
    for name, t in tasks.items():
        ad = O.RobocasaAdapter(tasks={name: t})
        r: dict = {"robocasa_task": t.robocasa_task, "env_seed": t.env_seed}
        try:
            with Timer() as tb:
                ad.load(name)
            with Timer() as tr:
                ad.reset(0)
            with Timer() as to:
                f = ad.observe()
            header, _, _ = pack_frame(f, episode=0, step=0, control_dt=ad.control_dt(),
                                      max_steps=ad.horizon(), instruction=ad.instruction,
                                      task=name, cameras=rig("droid", ad.spec), dof=ad.spec.dof,
                                      spec=ad.spec)
            cams = {}
            for cn, c in f.cameras.items():
                d = c.depth
                cams[cn] = {"rgb": list(c.rgb.shape), "depth": list(d.shape),
                            "depth_valid": float(np.mean(np.isfinite(d) & (d > 0))),
                            "depth_min_m": float(np.nanmin(d)),
                            "depth_median_m": float(np.nanmedian(d)),
                            "rgb_mean": float(c.rgb.mean()), "fx": float(c.K[0, 0])}
            r.update(ok=True, build_s=tb.s, reset_s=tr.s, observe_s=to.s,
                     instruction=ad.instruction, manifest_instruction=t.instruction,
                     instruction_matches=ad.instruction == t.instruction, horizon=ad.horizon(),
                     q=f.q.round(4).tolist(), gripper=f.grippers, cameras=cams,
                     contacts=list(f.body_contacts or ()), scene=dict(ad.scene),
                     packed_keys=sorted(header), rss_gib=rss_gib())
            frames[name] = f
            print(f"{name}: ok {ad.instruction!r} build {tb.s:.1f}s reset {tr.s:.1f}s observe "
                  f"{to.s * 1e3:.0f}ms depth-valid "
                  f"{min(c['depth_valid'] for c in cams.values()):.3f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            r.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:600])
            print(f"{name}: FAILED {r['error']}", flush=True)
        finally:
            ad.close()
        if r.get("ok") and t.index < a.same:
            env = G.RoboCasa365TaskEnv(t.robocasa_task, split=t.split, seed=t.env_seed)
            try:
                _, info = env.reset()
                r["embodied_ai_default_scene_meta_sha"] = info["scene_meta_sha"]
                r["same_scene_as_default_construction"] = (
                    info["scene_meta_sha"] == r["scene"]["scene_meta_sha"])
                print(f"  same scene as Embodied-AI's own construction: "
                      f"{r['same_scene_as_default_construction']}", flush=True)
            finally:
                env.close()
        report[name] = r
    if frames:
        contact_sheet(frames, out / f"{a.set}_cameras.png")
    ok = sum(r.get("ok", False) for r in report.values())
    summary = {"set": a.set, "tasks": len(report), "ok": ok,
               "instruction_matches": sum(r.get("instruction_matches", False)
                                          for r in report.values()),
               "same_scene_checked": sum("same_scene_as_default_construction" in r
                                         for r in report.values()),
               "same_scene": sum(r.get("same_scene_as_default_construction", False)
                                 for r in report.values()),
               "peak_rss_gib": rss_gib()}
    print(summary)
    write(out / f"{a.set}.json", {"summary": summary, "tasks": report})


if __name__ == "__main__":
    main()
