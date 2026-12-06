# SPDX-License-Identifier: GPL-3.0-or-later
"""One Blender process for ``motion-archive export --blender`` (run inside Blender 5.x).

Usage (normally through ``render_qa.blender_run`` with the GPU lock, if one is configured, held by the caller)::

    blender -b --factory-startup --python-exit-code 1 -P archive_export.py -- <request.json> <measurements.json>

For every character of the request, in this one process: start from an empty file, build the texture-free rig
(``rig.build(..., materials="none")``), key the clip (``apply_clip.apply_clip``, the single source of the importer),
read the animation back with ``export_clip.export_clip`` (the single source of the exporter) and measure what
Blender actually holds: F-curve values, ``matrix_basis``, the pose after the range constraints, bones, markers, scene
rate, ID block counts. The numbers go to ``measurements.json``; this script never decides pass or fail (the caller's
gates do), and it never writes the final ``.blend`` anywhere but the path of the request (the caller moves it).

``faults`` in the request exist only for the acceptance mutants and need ``MOTION_ARCHIVE_EXPORT_FAULTS=1`` in the
environment; without it a request that has faults stops the script.
"""
import json
import math
import os
import sys

import numpy as np

import bpy

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import apply_clip as _apply, bridge, export_clip as _export, transfer
else:  # run as a script: blender -P archive_export.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mjbx_blender import apply_clip as _apply, bridge, export_clip as _export, transfer  # noqa: E402

FAULT_ENV = "MOTION_ARCHIVE_EXPORT_FAULTS"
EPS32 = float(np.finfo(np.float32).eps)


def id_counts():
    """Number of data blocks of every ID type of ``bpy.data``."""
    out = {}
    for p in bpy.types.BlendData.bl_rna.properties:
        if p.type != "COLLECTION":
            continue
        try:
            out[p.identifier] = len(getattr(bpy.data, p.identifier))
        except Exception:                                    # a property that is not an ID collection
            continue
    return out


def _bone_of(path):
    a = path.index('["') + 2
    return path[a:path.index('"]', a)], path[path.index("].") + 2:]


def _ulps(err, ref):
    """``err`` in units of the float32 spacing at ``ref`` (never below the spacing at 1e-30)."""
    sp = np.spacing(np.abs(np.asarray(ref, np.float32))).astype(np.float64)
    return np.abs(err) / np.maximum(sp, float(np.spacing(np.float32(1e-30))))


def measure_pose(arm, head, frames, values):
    """What the keyed rig holds at the planned frames, against the planned values (the intent).

    ``fcurve``: ``fcurve.evaluate`` of every key curve. ``basis``: the ``matrix_basis`` of every pose bone
    (channels, before constraints). ``post``: the hinge angle of the evaluated pose after the Limit Rotation
    constraints. Errors are reported absolute and in float32 ulps of the planned value (at least of 1.0 for the pose
    matrices, whose entries are products of float32 numbers)."""
    sc = bpy.context.scene
    n = len(frames)
    look = transfer._fcurve_lookup(arm)
    cols = {}
    fc_abs = fc_ulp = 0.0
    worst = None
    key_counts = []
    for c in head["curves"]:
        fc = look[(c["path"], int(c["index"]))]
        key_counts.append(len(fc.keyframe_points))
        got = np.array([fc.evaluate(float(f)) for f in frames], np.float64)
        exp = np.asarray(values[:, c["column"]], np.float64)
        err = got - exp
        ul = _ulps(err, np.float32(exp))
        a, u = float(np.abs(err).max()), float(ul.max())
        if u > fc_ulp or worst is None:
            worst = {"path": c["path"], "index": int(c["index"]), "abs": a}
        fc_abs, fc_ulp = max(fc_abs, a), max(fc_ulp, u)
        cols[(c["path"], int(c["index"]))] = c["column"]
    bones = {}
    for c in head["curves"]:
        bones.setdefault(_bone_of(c["path"])[0], {})[(_bone_of(c["path"])[1], int(c["index"]))] = c["column"]
    hinge_cols = {b: cs[("rotation_euler", 0)] for b, cs in bones.items() if ("rotation_euler", 0) in cs}
    root_loc = {i: cs[("location", i)] for b, cs in bones.items() if b == "root" for (k, i) in cs if k == "location"}
    root_quat = {i: cs[("rotation_quaternion", i)] for b, cs in bones.items() if b == "root"
                 for (k, i) in cs if k == "rotation_quaternion"}
    basis_err, post_err, clamp_err = [], [], []
    worst_post = None
    saved = (sc.frame_current, sc.frame_subframe)
    try:
        for k, f in enumerate(frames):
            fi = math.floor(f)
            sc.frame_set(fi, subframe=float(f - fi))
            dg = bpy.context.evaluated_depsgraph_get()
            ev = arm.evaluated_get(dg)
            for name, col in hinge_cols.items():
                want = float(values[k, col])
                pb0 = arm.pose.bones[name]
                mb = pb0.matrix_basis
                basis_err.append(abs(math.atan2(mb[2][1], mb[1][1]) - want))
                pb = ev.pose.bones[name]
                rest = pb.bone.parent.matrix_local.inverted() @ pb.bone.matrix_local if pb.bone.parent else pb.bone.matrix_local
                par = pb.parent.matrix if pb.parent else None
                loc = (par.inverted() @ pb.matrix) if par is not None else pb.matrix
                d = rest.inverted() @ loc
                got = math.atan2(d[2][1], d[1][1])
                e = abs(got - want)
                post_err.append(e)
                clamp_err.append(abs(got - math.atan2(mb[2][1], mb[1][1])))
                if worst_post is None or e > worst_post["abs"]:
                    worst_post = {"bone": name, "frame_index": k, "abs": e, "want": want, "got": got}
            if root_loc or root_quat:
                mb = arm.pose.bones["root"].matrix_basis
                for i, col in root_loc.items():
                    basis_err.append(abs(float(mb[i][3]) - float(values[k, col])))
                if len(root_quat) == 4:
                    want = np.array([float(values[k, root_quat[i]]) for i in range(4)])
                    want = want / np.linalg.norm(want)
                    q = mb.to_quaternion()
                    got = np.array([q.w, q.x, q.y, q.z])
                    if float(np.dot(got, want)) < 0:
                        got = -got
                    basis_err.extend(float(abs(got[i] - want[i])) for i in range(4))
    finally:
        sc.frame_set(saved[0], subframe=saved[1])
    scale = lambda e: float(np.max(np.asarray(e) / EPS32)) if len(e) else 0.0
    return {"frames": n, "fcurve": {"max_abs": fc_abs, "max_ulp": fc_ulp, "worst": worst, "curves": len(head["curves"])},
            "key_counts": {"min": min(key_counts), "max": max(key_counts)} if key_counts else {"min": 0, "max": 0},
            "basis": {"max_abs": float(max(basis_err)) if basis_err else 0.0, "max_eps32": scale(basis_err)},
            "post": {"max_abs": float(max(post_err)) if post_err else 0.0, "max_eps32": scale(post_err),
                     "worst": worst_post, "hinges": len(hinge_cols)},
            "clamp": {"max_abs": float(max(clamp_err)) if clamp_err else 0.0, "max_eps32": scale(clamp_err)}}


def apply_pre_faults(arm, faults, ci):
    """Faults that change the keys themselves (before measurement and read-back)."""
    f = faults.get("noise")
    if f and int(f.get("char", 0)) == ci:
        rng = np.random.default_rng(int(f.get("seed", 1)))
        for fc in transfer._fcurve_lookup(arm).values():
            if fc.data_path.endswith("rotation_euler"):
                for kp in fc.keyframe_points:
                    kp.co[1] = kp.co[1] + float(f["amplitude"]) * float(rng.choice([-1.0, 1.0]))
                fc.update()
    f = faults.get("narrow")            # a Limit Rotation constraint narrowed after keying (keys stay in range)
    if f and int(f.get("char", 0)) == ci:
        for c in arm.pose.bones[f["bone"]].constraints:
            if c.type == "LIMIT_ROTATION":
                c.max_x = float(f["max_x"])
    f = faults.get("push")
    if f and int(f.get("char", 0)) == ci:
        for fc in transfer._fcurve_lookup(arm).values():
            if fc.data_path == f'pose.bones["{f["bone"]}"].rotation_euler':
                fc.keyframe_points[int(f.get("key", 1))].co[1] += float(f["delta"])
                fc.update()
    f = faults.get("drop_key")
    if f and int(f.get("char", 0)) == ci:
        for fc in transfer._fcurve_lookup(arm).values():
            if fc.data_path == f'pose.bones["{f["bone"]}"].rotation_euler':
                fc.keyframe_points.remove(fc.keyframe_points[int(f.get("key", 1))])
                fc.update()


def apply_post_faults(arm, faults, ci):
    """Faults of the scene around the keys (after the read-back, before the final snapshot)."""
    sc = bpy.context.scene
    if int(faults.get("char", 0)) != ci:
        return
    if "fps_base" in faults:
        sc.render.fps_base = float(faults["fps_base"])
    if "fps" in faults:
        sc.render.fps = int(faults["fps"])
    if "frame_end_delta" in faults:
        sc.frame_end = sc.frame_end + int(faults["frame_end_delta"])
    if faults.get("extra_id") == "light":
        bpy.data.lights.new("fault_light", "POINT")
    if faults.get("extra_id") == "world":
        bpy.data.worlds.new("fault_world")
    if faults.get("drop_bone"):
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm.data.edit_bones
        eb.remove(eb[faults["drop_bone"]])
        bpy.ops.object.mode_set(mode="OBJECT")
    if faults.get("extra_bone"):
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        b = arm.data.edit_bones.new(faults["extra_bone"])
        b.head, b.tail = (0, 0, 0), (0, 0.05, 0)
        bpy.ops.object.mode_set(mode="OBJECT")
    if faults.get("drop_marker") and len(sc.timeline_markers):
        sc.timeline_markers.remove(sc.timeline_markers[0])


def snapshot():
    sc = bpy.context.scene
    arms = []
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            arms.append({"object": o.name, "label": str(o.get("clip_label", o.get("clip_name", ""))),
                         "bones": sorted(b.name for b in o.data.bones)})
    return {"scene": {"fps": int(sc.render.fps), "fps_base": float(sc.render.fps_base),
                      "frame_start": int(sc.frame_start), "frame_end": int(sc.frame_end)},
            "markers": [{"name": m.name, "frame": int(m.frame)} for m in sc.timeline_markers],
            "ids": id_counts(), "armatures": arms,
            "objects": sorted(o.name for o in bpy.data.objects), "has_ball": "ball" in bpy.data.objects}


def assemble(chars, out_blend, fps_info, before_save=None):
    """A take: one empty file, every character's rig (already keyed, measured and saved on its own) in its own
    collection with its own name prefix, plus the empty object ``ball`` (the ball track is not carried here)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for ch in chars:
        with bpy.data.libraries.load(ch["blend"], link=False) as (src, dst):
            dst.objects = list(src.objects)
        col = bpy.data.collections.new(ch["label"])
        sc.collection.children.link(col)
        for o in dst.objects:
            o.name = f'{ch["label"]}.{o.name}'
            if o.type == "ARMATURE":
                o.data.name = f'{ch["label"]}.{o.data.name}'
                o["clip_label"] = ch["label"]
                if o.animation_data and o.animation_data.action:
                    o.animation_data.action.name = f'{ch["label"]}.{o.animation_data.action.name}'
            elif o.data is not None and hasattr(o.data, "name"):
                o.data.name = f'{ch["label"]}.{o.data.name}'
            col.objects.link(o)
    for lib in list(bpy.data.libraries):                # appended, not linked: nothing may point at the temp files
        bpy.data.libraries.remove(lib)
    ball = bpy.data.objects.new("ball", None)
    ball.empty_display_type = "SPHERE"
    ball.empty_display_size = 0.05
    sc.collection.objects.link(ball)
    sc.render.fps = fps_info["fps"]
    sc.render.fps_base = fps_info["fps_base"]
    sc.frame_start = 0
    sc.frame_end = max(c["frame_end"] for c in chars)
    for ch in chars:
        for m in ch["markers"]:
            sc.timeline_markers.new(f'{ch["label"]}:{m["name"]}', frame=m["frame"])
    if before_save is not None:
        before_save()
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)


def run(req):
    faults = req.get("faults") or {}
    if faults and os.environ.get(FAULT_ENV) != "1":
        raise SystemExit(f"archive_export: faults need {FAULT_ENV}=1")
    exe = bridge.find_bin(req.get("bin"))
    fps = req["fps"]
    fps_s = f'{fps["num"]}/{fps["den"]}'
    out = {"schema": "motion-archive-blender-measurements/1", "blender": bpy.app.version_string,
           "pid": os.getpid(), "characters": [], "take": bool(req.get("take"))}
    chars = []
    for ci, ch in enumerate(req["characters"]):
        r = _apply.apply_clip(ch["rig"], ch["clip"], None, bin_path=exe, scene_fps=fps_s, frame_start=0, stride=1,
                              name=ch["label"], work=ch["work"], materials=req.get("materials", "none"))
        arm = r["armature"]
        arm["clip_label"] = ch["label"]
        head = r["head"]
        with np.load(os.path.join(ch["work"], "plan.npz"), allow_pickle=False) as z:
            frames, values = z["frames"].copy(), z["values"].copy()
        apply_pre_faults(arm, faults, ci)
        pose = measure_pose(arm, head, frames, values)
        e = _export.export_clip(ch["export_dir"], ch["label"], site=ch.get("site"), density=1, bin_path=exe,
                                work=ch["export_work"])
        apply_post_faults(arm, faults.get("post") or {}, ci)
        snap = snapshot()
        item = {"label": ch["label"], "plan": {"frames": int(len(frames)), "curves": int(len(head["curves"])),
                                               "fps": head["scene"]},
                "pose": pose, "export": {"samples": int(e["samples"]), "clip": os.path.basename(e["out"]),
                                         "finish": [{"id": g["id"], "status": g["status"]} for g in e["gates"].get("gates", [])],
                                         "transfer": [{"id": g["id"], "status": g["status"]}
                                                      for g in e["transfer"].get("gates", [])]},
                "snapshot": snap}
        out["characters"].append(item)
        if req.get("take"):
            blend = os.path.join(ch["work"], "character.blend")
            bpy.ops.wm.save_as_mainfile(filepath=blend)
            chars.append({"label": ch["label"], "blend": blend, "markers": snap["markers"],
                          "frame_end": snap["scene"]["frame_end"], "arm": arm.name, "head": head,
                          "frames": frames, "values": values})
        elif ci == len(req["characters"]) - 1:
            bpy.ops.wm.save_as_mainfile(filepath=req["out_blend"])
            out["final"] = snapshot()
    if req.get("take"):
        s0 = out["characters"][0]["snapshot"]["scene"]
        measured = []

        def measure_assembled():
            """The file that is delivered is measured again, in this process, just before it is saved."""
            if "fps_base" in (faults.get("assembled") or {}):
                bpy.context.scene.render.fps_base = float(faults["assembled"]["fps_base"])
            if (faults.get("assembled") or {}).get("clear_anim"):
                for o in bpy.data.objects:
                    if o.type == "ARMATURE":
                        o.animation_data_clear()
            for ch in chars:
                a = bpy.data.objects[f'{ch["label"]}.{ch["arm"]}']
                try:
                    measured.append({"label": ch["label"], "pose": measure_pose(a, ch["head"], ch["frames"], ch["values"])})
                except Exception as e:                    # e.g. no action left: reported, never a pass
                    measured.append({"label": ch["label"], "error": f"{type(e).__name__}: {str(e)[:160]}"})

        assemble(chars, req["out_blend"], s0, measure_assembled)
        out["final"] = snapshot()
        out["final"]["characters"] = measured
    out["wrote"] = req["out_blend"]
    return out


@bridge.exit_nonzero_on_error
def main(argv=None):
    a = bridge.script_args(argv or sys.argv)
    if len(a) != 2:
        raise SystemExit("usage: archive_export.py -- <request.json> <measurements.json>")
    with open(a[0], encoding="utf-8") as f:
        req = json.load(f)
    out = run(req)
    tmp = a[1] + ".partial"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, sort_keys=True)
    os.replace(tmp, a[1])
    print("archive_export done", len(out["characters"]), "character(s)")


if __name__ == "__main__":
    main()
