# SPDX-License-Identifier: GPL-3.0-or-later
"""Export the animation on a rig to a ``physanim-clip`` rev 2 ``<name>.npz`` + ``<name>.json`` (inside Blender 5.x).
Single source of the exporter ("bake").

Usage::

    blender -b --python-exit-code 1 <clip.blend> -P export_clip.py -- <out_dir> [clip_name] [--site NAME]
        [--density K] [--work DIR] [--bin EXE]

or through ``render_qa.blender_run`` (``blender-run``), which passes ``-b --factory-startup -noaudio
--python-exit-code 1``. A plain ``blender -b ... -P`` exits 0 when a script raises; ``main()`` ends the process with
exit code 1 on any failure itself, so the exit code alone tells a FAIL, but keep the flag on every command line.

``--density K`` samples K times per scene frame (K = 20 on a 30 fps scene is 600 Hz); the default is 1, one
sample per frame. The frames to sample come from ``mjbx-blender export-plan``; each sample is a
``frame_set(frame, subframe=...)`` (``nla.bake`` has no sub-frames and is not used). The glue only reads the pose;
``mjbx-blender finish`` makes the clip (staged, and moved to ``out_dir`` only after the dense transfer gates
DT01-DT03 of this run passed, against the clip and against the keyed source pose): root continuity, ``+ qpos0``, range clamp, time axis, foot flags, contact
frame, markers, and the physanim arrays ``qpos``, ``site_world`` and ``joint_names``.
"""
import json
import math
import os
import sys
import time

import numpy as np

import bpy

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import bridge, transfer
else:  # run as a script: blender -P export_clip.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mjbx_blender import bridge, transfer  # noqa: E402


def _find_rig(sc):
    for o in sc.objects:
        if o.type == "ARMATURE" and "mjbx_rig" in o:
            return o
    raise RuntimeError("export_clip: no armature with an mjbx_rig property (was this file made by apply_clip?)")


def export_clip(out_dir, name=None, *, site=None, density=1, bin_path=None, work=None):
    """Sample the scene range and write the clip. Returns the parsed ``finish`` gate document.

    A run that fails leaves no output that looks current: a clip of an earlier run in ``out_dir`` is renamed to
    ``<name>.npz.stale`` / ``<name>.json.stale`` (``bridge.mark_stale``).
    """
    name = name or _rig_prop_name()
    try:
        return _export_clip(out_dir, name, site=site, density=density, bin_path=bin_path, work=work)
    except BaseException:
        bridge.mark_stale([os.path.join(out_dir, name + ext) for ext in (".npz", ".json")])
        raise


def _rig_prop_name():
    props = json.loads(_find_rig(bpy.context.scene)["mjbx_props"])
    return props.get("clip_name") or "clip"


def _export_clip(out_dir, name, *, site=None, density=1, bin_path=None, work=None):
    exe = bridge.find_bin(bin_path)
    sc = bpy.context.scene
    arm = _find_rig(sc)
    props = json.loads(arm["mjbx_props"])
    if props.get("joint_range", "clamp") != "clamp":
        # finish clamps the exported clip to the ranges while a keep scene holds the recorded values, so the transfer
        # gates would fail after the whole pose had been read; refuse before any work (follow-up: finish keeps them)
        raise bridge.UnsupportedSceneError(
            f"export_clip: the scene was keyed with joint_range {props['joint_range']!r}; finish does not support "
            "it yet (it clamps hinge values to their range). Export from a scene applied with the default clamp.")
    site = site or props.get("site")
    site_obj = next((o for o in sc.objects if site and o.get("mujoco_site") == site), None)
    if site and site_obj is None:
        raise RuntimeError(f"export_clip: no empty with mujoco_site = {site!r} on the rig")
    os.makedirs(out_dir, exist_ok=True)
    work = work or os.path.join(out_dir, name + ".mjbx")
    os.makedirs(work, exist_ok=True)
    rig_json = os.path.join(work, "rig.json")
    with open(rig_json, "w", encoding="utf-8", newline="\n") as f:
        f.write(arm["mjbx_rig"])
    scene = {"fps": int(sc.render.fps), "fps_base": float(sc.render.fps_base),
             "frame_start": int(sc.frame_start), "frame_end": int(sc.frame_end)}
    scene_json = os.path.join(work, "scene.json")
    with open(scene_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f)
    samples_json = os.path.join(work, "samples.json")
    bridge.run(exe, ["export-plan", "--scene", scene_json, "--density", density, "--rig", rig_json,
                     "--out", samples_json, "--overwrite"])
    with open(samples_json, encoding="utf-8") as f:
        samples = json.load(f)
    frames = np.asarray(samples["frames"], np.float64)
    joint_order = samples["joint_order"]
    n = len(frames)
    root_pos = np.empty((n, 3))
    root_quat = np.empty((n, 4))
    hinge = np.empty((n, len(joint_order)))
    site_world = np.empty((n, 3)) if site_obj is not None else None
    desc = json.loads(arm["mjbx_rig"])
    t_objs = transfer.blender_objects(sc, desc)
    t_pos = np.empty((n, len(t_objs), 3))
    bones = arm.pose.bones
    pb_root = bones["root"]
    pb_h = [bones[j] for j in joint_order]
    saved = (sc.frame_current, sc.frame_subframe)
    try:
        for i in range(n):
            fi = math.floor(frames[i])
            sc.frame_set(fi, subframe=float(frames[i] - fi))
            root_pos[i] = pb_root.location
            root_quat[i] = pb_root.rotation_quaternion
            for k, pb in enumerate(pb_h):
                hinge[i, k] = pb.rotation_euler.x
            if site_world is not None:
                site_world[i] = site_obj.matrix_world.translation
            t_pos[i] = transfer.read_world(t_objs)
    finally:
        sc.frame_set(saved[0], subframe=saved[1])
    raw = {"schema": "mjbx-blender-raw/1", "blender": bpy.app.version_string, "scene": scene, "density": int(density),
           "rig_source": str(arm.get("mujoco_source", "")), "props": props,
           "markers": [{"name": m.name, "frame": int(m.frame)} for m in sc.timeline_markers],
           "joint_order": joint_order, "site": site if site_obj is not None else None}
    with open(os.path.join(work, "raw.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(raw, f, sort_keys=True)
    arrays = dict(frames=frames, root_pos=root_pos, root_quat=root_quat, hinge=hinge)
    if site_world is not None:
        arrays["site_world"] = site_world
    np.savez(os.path.join(work, "raw.npz"), **arrays)
    # finish writes into a staging folder and only when its gates allow it; the clip moves to out_dir after the
    # dense transfer measurement (DT01-DT03) of this run has passed
    stage = os.path.join(work, "staged")
    os.makedirs(stage, exist_ok=True)
    staged_npz = os.path.join(stage, name + ".npz")
    rc, doc = bridge.run(exe, ["finish", "--rig", rig_json, "--raw-dir", work, "--out", staged_npz, "--name", name,
                               "--report", os.path.join(work, "finish_gates.json"), "--overwrite"])
    # the truth of the export is the keyed action evaluated at the planned frames (fcurve.evaluate), not the pose
    # read back at the same frame_set as the world positions
    t0 = time.perf_counter()
    source_pose = transfer.fcurve_pose(arm, desc, frames, joint_order)     # raises when an expected channel has no curve
    pose_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    tdoc, sdoc = transfer.measure_export(exe, work, [k for k, _ in t_objs], t_pos, desc, staged_npz, density,
                                         source_pose)
    transfer_s = time.perf_counter() - t0
    out_npz = os.path.join(out_dir, name + ".npz")
    for ext in (".npz", ".json"):
        os.replace(os.path.join(stage, name + ext), os.path.join(out_dir, name + ext))
    return {"name": name, "samples": n, "gates": doc, "transfer": tdoc, "transfer_source": sdoc, "out": out_npz,
            "source_pose_seconds": pose_s,
            "source_pose_channels": {"expected": len(transfer.expected_channels(joint_order)), "missing": 0},
            "transfer_seconds": transfer_s, "backend": bridge.backend_record(exe)}


@bridge.exit_nonzero_on_error
def main(argv=None):
    pos, opt, _ = bridge.split_options(bridge.script_args(argv or sys.argv), {"site", "density", "work", "bin"})
    if not 1 <= len(pos) <= 2:
        raise SystemExit("usage: export_clip.py -- <out_dir> [clip_name] [--site NAME] [--density K]")
    r = export_clip(pos[0], pos[1] if len(pos) > 1 else None, site=opt.get("site"),
                    density=int(opt.get("density", 1)), bin_path=opt.get("bin"), work=opt.get("work"))
    print("exported", r["name"], r["samples"], "frames",
          json.dumps({"source_pose_s": round(r["source_pose_seconds"], 4), "transfer_s": round(r["transfer_seconds"], 4)}))
    print("transfer", bridge.format_transfer_summary(r["transfer"]))
    print("transfer-source", bridge.format_transfer_summary(r["transfer_source"]))


if __name__ == "__main__":
    main()
