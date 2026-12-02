"""Key a clip onto a fresh rig and save the .blend (run inside Blender 5.x). Single source of the importer.

Usage (inside Blender, normally through ``render_qa.blender_run``)::

    blender -b --factory-startup -P apply_clip.py -- <rig.json> <clip.npz> <out.blend>
        [--scene-fps F] [--frame-start N] [--stride K] [--name NAME] [--work DIR] [--bin EXE]

The clip is a ``physanim-clip`` rev 1 or rev 2 ``.npz`` (its ``.json`` sidecar is read when present). The
numbers come from ``mjbx-blender plan``; this script writes them, in the fixed order, reads every curve back
and lets ``mjbx-blender verify-apply`` compare. Any gate that is not PASS/WARN/INFO/SKIP stops the script
(non-zero exit) before the .blend is saved. The dense transfer gates DT01-DT03 are measured on every run
(``transfer.py``) and their numeric values are printed and written to ``<work>/transfer_gates.json``. The key table JSON input of the old ``apply_clip.py`` is gone.
"""
import json
import os
import sys
import time

import numpy as np

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mjbx_blender import bridge, fcurves, transfer  # noqa: E402
from mjbx_blender.rig import build_rig  # noqa: E402


def _load_plan(work):
    with open(os.path.join(work, "plan.json"), encoding="utf-8") as f:
        head = json.load(f)
    with np.load(os.path.join(work, "plan.npz"), allow_pickle=False) as z:
        return head, z["frames"], z["values"]


def apply_clip(rig_json, clip_npz, out_blend, *, bin_path=None, scene_fps=None, frame_start=0, stride=1,
               name=None, work=None, materials="rgba"):
    """Plan with Rust, key the clip, verify the write with Rust, save. Returns a dict of facts.

    ``out_blend=None`` keys the clip into the current (fresh) scene and does not save: the caller goes on in the
    same Blender process (motion-archive ``export``: one process builds, keys, reads back and measures; it needs
    ``work``). ``materials`` goes to the rig builder (``"none"`` = texture-free rig).

    A run that fails leaves no output that looks current: an ``out_blend`` of an earlier run is renamed to
    ``<out_blend>.stale`` (``bridge.mark_stale``).
    """
    try:
        return _apply_clip(rig_json, clip_npz, out_blend, bin_path=bin_path, scene_fps=scene_fps,
                           frame_start=frame_start, stride=stride, name=name, work=work, materials=materials)
    except BaseException:
        if out_blend:
            bridge.mark_stale([out_blend])
        raise


def _apply_clip(rig_json, clip_npz, out_blend, *, bin_path=None, scene_fps=None, frame_start=0, stride=1,
                name=None, work=None, materials="rgba"):
    exe = bridge.find_bin(bin_path)
    if work is None and out_blend is None:
        raise ValueError("apply_clip: give work= when out_blend is None")
    work = work or (out_blend + ".mjbx")
    os.makedirs(work, exist_ok=True)
    args = ["plan", "--rig", rig_json, "--clip", clip_npz, "--out-dir", work, "--frame-start", frame_start,
            "--stride", stride, "--overwrite", "--report", os.path.join(work, "plan_gates.json")]
    if scene_fps is not None:
        args += ["--scene-fps", scene_fps]
    if name:
        args += ["--name", name]
    bridge.run(exe, args)
    head, frames, values = _load_plan(work)
    with open(rig_json, encoding="utf-8") as f:
        rig_text = f.read()
    desc = json.loads(rig_text)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, info = build_rig(desc, materials=materials)
    tables = fcurves.enum_tables()
    act, slot, bag = fcurves.new_action_for(arm, head["name"])
    n = len(frames)
    arrays = {}
    t0 = time.perf_counter()
    for c in head["curves"]:
        fc, rb = fcurves.write_curve(bag, c["path"], c["index"], frames, values[:, c["column"]], tables=tables,
                                     interpolation=c["interpolation"])
        arrays[f"c{c['column']}_co"] = rb["co"]
        arrays[f"c{c['column']}_interp"] = rb["interp"]
    write_s = time.perf_counter() - t0
    sc = bpy.context.scene
    s = head["scene"]
    sc.render.fps = s["fps"]
    sc.render.fps_base = s["fps_base"]
    sc.frame_start = s["frame_start"]
    sc.frame_end = s["frame_end"]
    for m in head["markers"]:
        sc.timeline_markers.new(m["name"], frame=m["frame"])
    arm["clip_name"] = head["name"]
    arm["mjbx_rig"] = rig_text
    arm["mjbx_props"] = json.dumps(head["props"], sort_keys=True)

    rb_dir = os.path.join(work, "readback")
    os.makedirs(rb_dir, exist_ok=True)
    readback = {
        "schema": "mjbx-blender-readback/1", "blender": bpy.app.version_string,
        "enum_tables": {k: [[i, v] for i, v in t] for k, t in tables.items()},
        "scene": {"fps": int(sc.render.fps), "fps_base": float(sc.render.fps_base),
                  "frame_start": int(sc.frame_start), "frame_end": int(sc.frame_end)},
        "curves": [{"path": fc.data_path, "index": int(fc.array_index), "n_keys": len(fc.keyframe_points)}
                   for fc in bag.fcurves],
        "markers": [{"name": m.name, "frame": int(m.frame)} for m in sc.timeline_markers],
        "write_seconds": write_s, "write_order": list(fcurves.WRITE_ORDER),
    }
    with open(os.path.join(rb_dir, "readback.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(readback, f, sort_keys=True)
    np.savez(os.path.join(rb_dir, "readback.npz"), **arrays)
    rc, doc = bridge.run(exe, ["verify-apply", "--plan-dir", work, "--readback-dir", rb_dir, "--out",
                               os.path.join(work, "verify_apply.json"), "--overwrite"])
    # the dense transfer measurement of every run (DT01-DT03): Blender at every clip tick against FK of the clip.
    # A FAIL, an unmeasured gate or a missing number stops the script before the .blend is saved.
    t0 = time.perf_counter()
    tdoc = transfer.measure_apply(exe, work, sc, desc, clip_npz, head)
    transfer_s = time.perf_counter() - t0
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    return {"keys": n, "curves": len(head["curves"]), "write_seconds": write_s, "rig": info, "gates": doc,
            "transfer": tdoc, "transfer_seconds": transfer_s, "report": head["report"], "work": work,
            "armature": arm, "head": head}


def main(argv=None):
    pos, opt, _ = bridge.split_options(bridge.script_args(argv or sys.argv),
                                       {"scene-fps", "frame-start", "stride", "name", "work", "bin"})
    if len(pos) != 3:
        raise SystemExit("usage: apply_clip.py -- <rig.json> <clip.npz> <out.blend> [options]")
    r = apply_clip(pos[0], pos[1], pos[2], bin_path=opt.get("bin"), scene_fps=opt.get("scene-fps"),
                   frame_start=int(opt.get("frame-start", 0)), stride=int(opt.get("stride", 1)),
                   name=opt.get("name"), work=opt.get("work"))
    print("applied", r["report"].get("clip_frames"), "clip frames,", r["keys"], "keys,", r["curves"], "curves,",
          json.dumps({"write_s": round(r["write_seconds"], 4), "transfer_s": round(r["transfer_seconds"], 4)}))
    print("transfer", bridge.format_transfer_summary(r["transfer"]))


if __name__ == "__main__":
    main()
