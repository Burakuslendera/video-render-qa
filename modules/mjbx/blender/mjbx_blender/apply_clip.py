# SPDX-License-Identifier: GPL-3.0-or-later
"""Key a clip onto a fresh rig and save the .blend (run inside Blender 5.x). Single source of the importer.

Usage (inside Blender, normally through ``render_qa.blender_run``)::

    blender -b --factory-startup --python-exit-code 1 -P apply_clip.py -- <rig.json> <clip.npz> <out.blend>
        [--scene-fps F] [--frame-start N] [--stride K] [--name NAME] [--work DIR] [--bin EXE]
        [--mode dense|adaptive] [--eps-mm E] [--no-dense-fallback] [--allow-unknown-contacts]
        [--motion-blur off | --motion-blur on --motion-blur-shutter S --motion-blur-position START|CENTER|END]

The clip is a ``physanim-clip`` rev 1 or rev 2 ``.npz`` (its ``.json`` sidecar is read when present). The
numbers come from ``mjbx-blender plan``; this script writes them, in the fixed order, reads every curve back
and lets ``mjbx-blender verify-apply`` compare. Any gate that is not PASS/WARN/INFO/SKIP stops the script
(non-zero exit: ``main()`` ends the process with code 1 itself) before the .blend is saved. The dense transfer gates DT01-DT03 are measured on every run
(``transfer.py``) and their numeric values are printed and written to ``<work>/transfer_gates.json``. The key table JSON input of the old ``apply_clip.py`` is gone.
"""
import json
import os
import sys
import time

import numpy as np

import bpy

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import bridge, fcurves, transfer
    from .rig import build_rig
else:  # run as a script: blender -P apply_clip.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mjbx_blender import bridge, fcurves, transfer  # noqa: E402
    from mjbx_blender.rig import build_rig  # noqa: E402


ADAPTIVE_SCHEMA = "mjbx-blender-plan/2"
#: check points inside every tick interval when the scene has motion blur (the reducer's ``subticks``)
BLUR_SUBSAMPLES = 4


def _load_plan(work):
    """``(head, arrays)``. A dense plan (``mjbx-blender-plan/1``) has ``frames`` and ``values`` shared by all curves; an
    adaptive plan (``/2``) has ``c<i>_frames``, ``c<i>_values``, ``c<i>_hl`` and ``c<i>_hr`` per curve."""
    with open(os.path.join(work, "plan.json"), encoding="utf-8") as f:
        head = json.load(f)
    with np.load(os.path.join(work, "plan.npz"), allow_pickle=False) as z:
        return head, {k: z[k] for k in z.files}


def apply_clip(rig_json, clip_npz, out_blend, *, bin_path=None, scene_fps=None, frame_start=0, stride=1,
               name=None, work=None, materials="rgba", mode="dense", eps_mm=None, dense_fallback=True,
               allow_unknown_contacts=False, motion_blur=None, joint_range="clamp"):
    """Plan with Rust, key the clip, verify the write with Rust, save. Returns a dict of facts.

    ``mode="adaptive"`` keys a few Bezier keys per channel instead of one key per tick (opt-in; ``eps_mm`` is the
    world tolerance, at most 1). The adaptive gates ``AT01`` (every render frame), ``AT02`` (pinned ticks) and
    ``MB01`` (shutter samples when the scene has motion blur) replace ``DT01``-``DT03``: no WARN band, a measurement
    that is missing is an error. When the reduction does not converge the dense plan is written instead and the
    result says so (``mode_effective``, ``fallback_to_dense``); ``dense_fallback=False`` raises instead.
    ``motion_blur`` (adaptive mode only, required there) is the caller's statement about the *render* scene:
    ``"off"`` or ``{"use": True, "shutter": S, "position": "CENTER"}``. This script keys into a factory scene whose
    blur flags say nothing about the scene that will be rendered, so they are not read. With blur on, the reducer also
    bounds the error between ticks (``--blur-subsamples``) and ``MB01`` measures a sample every half tick.
    ``allow_unknown_contacts`` accepts a clip imported without its events: ``AT02`` is then ``WARN`` and says the
    hits are NOT pinned.
    ``joint_range="keep"`` (dense mode only) keys the recorded hinge values as they are instead of limiting them to the
    MuJoCo range (``mjbx-blender plan --joint-range keep``; gate ``IP03`` then counts them as kept, not clamped, and the
    transfer truth is the unclamped recording). The default ``"clamp"`` is what the import always did.
    ``out_blend=None`` keys the clip into the current (fresh) scene and does not save: the caller goes on in the
    same Blender process (motion-archive ``export``: one process builds, keys, reads back and measures; it needs
    ``work``). ``materials`` goes to the rig builder (``"none"`` = texture-free rig).

    A run that fails leaves no output that looks current: an ``out_blend`` of an earlier run is renamed to
    ``<out_blend>.stale`` (``bridge.mark_stale``).
    """
    try:
        return _apply_clip(rig_json, clip_npz, out_blend, bin_path=bin_path, scene_fps=scene_fps,
                           frame_start=frame_start, stride=stride, name=name, work=work, materials=materials,
                           mode=mode, eps_mm=eps_mm, dense_fallback=dense_fallback,
                           allow_unknown_contacts=allow_unknown_contacts, motion_blur=motion_blur,
                           joint_range=joint_range)
    except BaseException:
        if out_blend:
            bridge.mark_stale([out_blend])
        raise


def _apply_clip(rig_json, clip_npz, out_blend, *, bin_path=None, scene_fps=None, frame_start=0, stride=1,
                name=None, work=None, materials="rgba", mode="dense", eps_mm=None, dense_fallback=True,
                allow_unknown_contacts=False, motion_blur=None, joint_range="clamp"):
    if mode not in ("dense", "adaptive"):
        raise ValueError(f"apply_clip: mode {mode!r} is not dense or adaptive")
    if mode == "dense" and (eps_mm is not None or not dense_fallback or allow_unknown_contacts
                            or motion_blur is not None):
        raise ValueError("apply_clip: eps_mm, dense_fallback, allow_unknown_contacts and motion_blur need "
                         "mode='adaptive'")
    if joint_range not in ("clamp", "keep"):
        raise ValueError(f"apply_clip: joint_range {joint_range!r} is not clamp or keep")
    if joint_range == "keep" and mode != "dense":
        raise ValueError("apply_clip: joint_range='keep' needs mode='dense'")
    mb_spec = transfer.parse_motion_blur(motion_blur) if mode == "adaptive" else None
    exe = bridge.find_bin(bin_path)
    if work is None and out_blend is None:
        raise ValueError("apply_clip: give work= when out_blend is None")
    work = work or (out_blend + ".mjbx")
    os.makedirs(work, exist_ok=True)
    args = ["plan", "--rig", rig_json, "--clip", clip_npz, "--out-dir", work, "--frame-start", frame_start,
            "--stride", stride, "--overwrite", "--report", os.path.join(work, "plan_gates.json")]
    if joint_range == "keep":      # the default is not spelled out: a default run's command stays what it was
        args += ["--joint-range", "keep"]
    if scene_fps is not None:
        args += ["--scene-fps", scene_fps]
    if name:
        args += ["--name", name]
    if mode == "adaptive":
        args += ["--mode", "adaptive"]
        if eps_mm is not None:
            args += ["--eps-mm", eps_mm]
        if not dense_fallback:
            args += ["--no-dense-fallback"]
        # the error between ticks is bounded whatever the blur statement says: a .blend reduced without it would
        # silently exceed the bound if it is rendered with blur later (+4 keys on P2, +2 on P3 measured)
        args += ["--blur-subsamples", BLUR_SUBSAMPLES, "--blur-declared", "on" if mb_spec["use"] else "off"]
    bridge.run(exe, args)
    head, plan_arrays = _load_plan(work)
    adaptive = head["schema"] == ADAPTIVE_SCHEMA
    fallback = mode == "adaptive" and not adaptive
    with open(rig_json, encoding="utf-8") as f:
        rig_text = f.read()
    desc = json.loads(rig_text)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, info = build_rig(desc, materials=materials)
    tables = fcurves.enum_tables()
    act, slot, bag = fcurves.new_action_for(arm, head["name"])
    arrays = {}
    t0 = time.perf_counter()
    if adaptive:
        n = 0
        for c in head["curves"]:
            i = c["column"]
            fc, rb = fcurves.write_curve(bag, c["path"], c["index"], plan_arrays[f"c{i}_frames"],
                                         plan_arrays[f"c{i}_values"], tables=tables, interpolation=c["interpolation"],
                                         handle_type=c["handle_type"], handle_left=plan_arrays[f"c{i}_hl"],
                                         handle_right=plan_arrays[f"c{i}_hr"])
            n += len(plan_arrays[f"c{i}_frames"])
            for key in ("co", "interp", "hl", "hr", "hlt", "hrt"):
                arrays[f"c{i}_{key}"] = rb[key]
    else:
        frames, values = plan_arrays["frames"], plan_arrays["values"]
        n = len(frames)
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
    if head["props"].get("joint_range") == "keep":
        # the rig's range limit would clamp the pose again at evaluation: it stays on the bone (its range is what the
        # scene probe and gate X06 read) but no longer acts, so the keyed pose is the recording
        for pb in arm.pose.bones:
            for con in pb.constraints:
                if con.type == "LIMIT_ROTATION" and con.name == "mujoco_range":
                    con.influence = 0.0
    if adaptive:
        # what the plan assumed about blur: a render with blur can refuse a plan that did not (MB01)
        rep = head["report"]
        arm["mjbx_blur"] = json.dumps({"declared": rep.get("blur_declared"),
                                       "subticks": rep["reduction"]["subticks"]}, sort_keys=True)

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
    if adaptive:
        tdoc = transfer.measure_apply_adaptive(exe, work, sc, desc, clip_npz, head, work, motion_blur=mb_spec,
                                               allow_unknown_contacts=allow_unknown_contacts)
    else:
        tdoc = transfer.measure_apply(exe, work, sc, desc, clip_npz, head)
    transfer_s = time.perf_counter() - t0
    if out_blend:
        bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    return {"keys": n, "curves": len(head["curves"]), "write_seconds": write_s, "rig": info, "gates": doc,
            "transfer": tdoc, "transfer_seconds": transfer_s, "report": head["report"], "work": work,
            "armature": arm, "head": head, "mode_effective": "adaptive" if adaptive else "dense",
            "fallback_to_dense": fallback, "backend": bridge.backend_record(exe)}


def _cli_motion_blur(opt):
    """``--motion-blur off|on`` (+ ``--motion-blur-shutter``, ``--motion-blur-position``) as ``apply_clip`` takes it."""
    state = opt.get("motion-blur")
    if state is None:
        return None
    if state == "off":
        return "off"
    if state != "on":
        raise SystemExit(f"--motion-blur {state!r}: expected on or off")
    return {"use": True, "shutter": float(opt["motion-blur-shutter"]) if "motion-blur-shutter" in opt else None,
            "position": opt.get("motion-blur-position")}


@bridge.exit_nonzero_on_error
def main(argv=None):
    pos, opt, flg = bridge.split_options(bridge.script_args(argv or sys.argv),
                                       {"scene-fps", "frame-start", "stride", "name", "work", "bin", "mode", "eps-mm", "motion-blur",
                                        "motion-blur-shutter", "motion-blur-position", "joint-range"},
                                       {"no-dense-fallback", "allow-unknown-contacts"})
    if len(pos) != 3:
        raise SystemExit("usage: apply_clip.py -- <rig.json> <clip.npz> <out.blend> [options]")
    r = apply_clip(pos[0], pos[1], pos[2], bin_path=opt.get("bin"), scene_fps=opt.get("scene-fps"),
                   frame_start=int(opt.get("frame-start", 0)), stride=int(opt.get("stride", 1)),
                   name=opt.get("name"), work=opt.get("work"), mode=opt.get("mode", "dense"),
                   eps_mm=float(opt["eps-mm"]) if "eps-mm" in opt else None,
                   dense_fallback="no-dense-fallback" not in flg,
                   allow_unknown_contacts="allow-unknown-contacts" in flg, motion_blur=_cli_motion_blur(opt),
                   joint_range=opt.get("joint-range", "clamp"))
    print("applied", r["report"].get("clip_frames"), "clip frames,", r["keys"], "keys,", r["curves"], "curves,",
          json.dumps({"write_s": round(r["write_seconds"], 4), "transfer_s": round(r["transfer_seconds"], 4)}))
    if r["mode_effective"] == "adaptive":
        print("transfer", bridge.format_adaptive_summary(r["transfer"]))
    else:
        print("transfer", bridge.format_transfer_summary(r["transfer"]))
    if r["fallback_to_dense"]:
        print("adaptive reduction did not converge: the dense plan was keyed instead (RD01 WARN in plan_gates.json)")


if __name__ == "__main__":
    main()
