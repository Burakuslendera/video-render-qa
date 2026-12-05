# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare adaptive key reduction (R11) with Blender's own Graph Editor Decimate on one clip (package D7).

    blender -b --factory-startup --python-exit-code 1 -P decimate_bench.py -- <rig.json> <clip.npz> <work_dir> <out.json>
        [--ratios 0.1,0.2] [--margins 0.0001,0.0005] [--eps-mm 1.0] [--pin-tick N] [--allow-unknown-contacts]

Steps, all in one Blender process: key the dense clip once (one key per tick, saved to ``dense.blend``); key the clip
adaptively at ``eps-mm`` (the reference row); then for every trial reopen ``dense.blend``, select every key and run
``bpy.ops.graph.decimate`` in ``RATIO`` mode (keep that fraction of keys) or ``ERROR`` mode (error margin in curve
units: metres for locations, radians for rotations, as the operator defines it). Every row is measured the same way,
against forward kinematics of the clip: the largest world error over all ticks, over the render frames, and at the
pinned tick (the contact), with the key count and the operator time. Nothing here is a gate; it is a measurement.
The Graph Editor needs a window and an area: the headless factory file has both, the Dope Sheet area is switched.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import bpy  # noqa: E402

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import apply_clip as ac
    from . import bridge, transfer
else:  # run as a script: blender -P decimate_bench.py
    sys.path.insert(0, os.path.dirname(HERE))
    from mjbx_blender import apply_clip as ac  # noqa: E402
    from mjbx_blender import bridge, transfer  # noqa: E402


def _graph_override():
    """``(window, area, region)`` of a Graph Editor, switching an existing area when needed."""
    wm = bpy.context.window_manager
    if not wm.windows:
        raise RuntimeError("decimate bench: Blender has no window to host a Graph Editor")
    win = wm.windows[0]
    area = next((a for a in win.screen.areas if a.type == "GRAPH_EDITOR"), None)
    if area is None:
        area = next(a for a in win.screen.areas if a.type in ("DOPESHEET_EDITOR", "VIEW_3D", "OUTLINER"))
        area.type = "GRAPH_EDITOR"
    region = next(r for r in area.regions if r.type == "WINDOW")
    space = area.spaces.active
    space.dopesheet.show_only_selected = False
    space.dopesheet.show_hidden = True
    return win, area, region


def _select_all_keys(arm):
    n = 0
    for fc in transfer._fcurve_lookup(arm).values():
        fc.select = True
        for kp in fc.keyframe_points:
            kp.select_control_point = kp.select_left_handle = kp.select_right_handle = True
            n += 1
    return n


def count_keys(arm):
    return sum(len(fc.keyframe_points) for fc in transfer._fcurve_lookup(arm).values())


def decimate(arm, mode, value):
    """Run the operator on every key of ``arm``; returns ``(seconds, operator_result)``."""
    win, area, region = _graph_override()
    _select_all_keys(arm)
    props = set(bpy.ops.graph.decimate.get_rna_type().properties.keys())
    kw = {"mode": mode}
    if mode == "RATIO":
        kw["factor" if "factor" in props else "remove_ratio"] = value
    else:
        kw["remove_error_margin"] = value
    t0 = time.perf_counter()
    with bpy.context.temp_override(window=win, area=area, region=region):
        res = bpy.ops.graph.decimate(**kw)
    return time.perf_counter() - t0, sorted(res)


def measure(arm, scene, desc, clip_npz, start, pin_ticks):
    """Largest world error (mm) over every tick, over the render frames and at the pinned ticks."""
    with np.load(clip_npz, allow_pickle=False) as z:
        clip_fps = float(z["fps"])
        root_pos, root_quat, hinge = transfer.qpos_from_clip(z, desc, clamp=True)
    scene_fps = scene.render.fps / scene.render.fps_base
    n = len(root_pos)
    objs = transfer.blender_objects(scene, desc)
    names = [k for k, _ in objs]
    frames = start + np.arange(n) * (scene_fps / clip_fps)
    got = transfer.sample_world(scene, frames, objs)
    truth = transfer.fk_truth(desc, root_pos, root_quat, hinge, names)
    err = np.linalg.norm(got - truth, axis=2) * 1000.0
    per_tick = err.max(axis=1)
    st = transfer.ticks_per_frame(clip_fps, scene_fps)
    out = {"max_all_mm": float(per_tick.max()), "mean_all_mm": float(err.mean())}
    out["max_render_mm"] = float(per_tick[::st].max()) if st else None
    out["max_pinned_mm"] = float(per_tick[list(pin_ticks)].max()) if pin_ticks else None
    out["ticks_over_1mm"] = int((per_tick > 1.0).sum())
    return out


@bridge.exit_nonzero_on_error
def main(argv):
    pos = [a for a in argv if not a.startswith("--")][:4]
    opt = {}
    rest = [a for a in argv]
    while rest:
        a = rest.pop(0)
        if a.startswith("--") and a not in ("--allow-unknown-contacts",):
            key = a[2:]
            opt[key] = rest.pop(0)
        elif a == "--allow-unknown-contacts":
            opt["allow-unknown-contacts"] = "1"
    rig, clip, work, out = pos[0], pos[1], pos[2], pos[3]
    os.makedirs(work, exist_ok=True)
    with open(rig, encoding="utf-8") as f:
        desc = json.load(f)
    ratios = [float(x) for x in opt.get("ratios", "").split(",") if x]
    margins = [float(x) for x in opt.get("margins", "").split(",") if x]
    eps = float(opt.get("eps-mm", 1.0))
    pins = [int(x) for x in opt.get("pin-tick", "").split(",") if x]
    allow = "allow-unknown-contacts" in opt
    rows = []
    # reference: adaptive R11
    t0 = time.perf_counter()
    r = ac.apply_clip(rig, clip, None, work=os.path.join(work, "r11"), scene_fps=30, mode="adaptive", eps_mm=eps,
                      allow_unknown_contacts=allow, motion_blur="off")
    r11_s = time.perf_counter() - t0
    sc = bpy.context.scene
    arm = r["armature"]
    start = r["head"]["scene"]["frame_start"]
    rows.append({"method": f"R11 eps={eps}", "keys": count_keys(arm), "operator_seconds": None,
                 "plan_and_key_seconds": r11_s, **measure(arm, sc, desc, clip, start, pins)})
    # dense once
    dense_blend = os.path.join(work, "dense.blend")
    rd = ac.apply_clip(rig, clip, dense_blend, work=os.path.join(work, "dense"), scene_fps=30, mode="dense")
    dense_keys = count_keys(rd["armature"])
    rows.append({"method": "dense", "keys": dense_keys, "operator_seconds": None, **measure(rd["armature"], bpy.context.scene, desc, clip, start, pins)})
    r11_keys = rows[0]["keys"]
    trials = [("RATIO", x) for x in ratios] + [("ERROR", x) for x in margins]
    for mode, val in trials:
        bpy.ops.wm.open_mainfile(filepath=dense_blend)
        sc = bpy.context.scene
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        before = count_keys(arm)
        secs, res = decimate(arm, mode, val)
        rows.append({"method": f"Decimate {mode} {val:g}", "keys": count_keys(arm), "keys_before": before,
                     "operator_seconds": secs, "operator_result": res, **measure(arm, sc, desc, clip, start, pins)})
    res = {"blender": bpy.app.version_string, "clip": os.path.basename(clip), "dense_keys": dense_keys,
           "r11_keys": r11_keys, "rows": rows}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    for row in rows:
        print("ROW", row["method"], row["keys"], f"all={row['max_all_mm']:.3f}", f"render={row['max_render_mm']}",
              f"pin={row['max_pinned_mm']}", f"t={row['operator_seconds']}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
