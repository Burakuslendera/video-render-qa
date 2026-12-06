# SPDX-License-Identifier: GPL-3.0-or-later
"""One Blender process for ``motion-archive preview`` (run inside Blender 5.x).

Usage (normally through ``render_qa.blender_run``; a GPU lock is taken by the caller only when one is configured)::

    blender -b --factory-startup -P render_preview.py -- <request.json> <measurements.json>

For every candidate of the request, in this one process and in the order given: the SAME export path as
``archive_export.py`` (empty file, texture-free rig, ``apply_clip.apply_clip``, the pose measurements, the read-back
through ``export_clip.export_clip``, the scene snapshot), then a Workbench render of the keyed rig:
no materials, one flat colour per object (``object.color``), one fixed camera shared by all candidates, and the root
of the first frame moved to the origin (display offset only; the data is not touched). The snapshot that feeds the
export gates is taken BEFORE the camera, the floor and the world are added, so those display objects never count
against the ID whitelist.

The numbers go to ``measurements.json``; this script never decides pass or fail. There is no second exporter here:
a candidate that the export path cannot key is reported as such and is not rendered.
"""
import json
import math
import os
import sys
import time

import numpy as np

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mjbx_blender import apply_clip as _apply, bridge, export_clip as _export  # noqa: E402
from mjbx_blender.archive_export import measure_pose, snapshot  # noqa: E402

BODY_RGBA = (0.80, 0.82, 0.88, 1.0)
FLOOR_RGBA = (0.30, 0.32, 0.36, 1.0)
BACKGROUND = (0.10, 0.11, 0.13)


def _setup_render(cell):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = int(cell[0]), int(cell[1])
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_shadows = False
    sh.show_cavity = False
    sh.show_object_outline = True
    sc.render.film_transparent = False
    return sc


def _add_display_objects(sc, camera):
    """Camera, floor and world: display only, added after the export snapshot."""
    cam_data = bpy.data.cameras.new("preview_cam")
    cam_data.lens = float(camera["lens"])
    cam = bpy.data.objects.new("preview_cam", cam_data)
    cam.location = tuple(float(x) for x in camera["location"])
    cam.rotation_euler = tuple(float(x) for x in camera["rotation_euler"])
    sc.collection.objects.link(cam)
    sc.camera = cam
    me = bpy.data.meshes.new("preview_floor")
    s = 25.0
    me.from_pydata([(-s, -s, 0.0), (s, -s, 0.0), (s, s, 0.0), (-s, s, 0.0)], [], [(0, 1, 2, 3)])
    fl = bpy.data.objects.new("preview_floor", me)
    fl.location = (0.0, 0.0, -0.002)
    fl.color = FLOOR_RGBA
    sc.collection.objects.link(fl)
    w = bpy.data.worlds.new("preview_world")
    w.color = BACKGROUND
    sc.world = w


def _render_frames(sc, arm, frames, frames_dir, offset):
    os.makedirs(frames_dir, exist_ok=True)
    arm.location = (-float(offset[0]), -float(offset[1]), 0.0)          # display offset only
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name != "preview_floor":
            o.color = BODY_RGBA
    files = []
    t0 = time.perf_counter()
    for k, f in enumerate(frames):
        fi = math.floor(f)
        sc.frame_set(fi, subframe=float(f - fi))
        path = os.path.join(frames_dir, f"{k + 1:05d}.png")
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append(os.path.basename(path))
    return {"frames": len(files), "seconds": time.perf_counter() - t0, "first": files[0] if files else None,
            "last": files[-1] if files else None}


def run(req):
    exe = bridge.find_bin(req.get("bin"))
    fps = req["fps"]
    fps_s = f'{fps["num"]}/{fps["den"]}'
    t_all = time.perf_counter()
    out = {"schema": "motion-archive-preview-measurements/1", "blender": bpy.app.version_string,
           "pid": os.getpid(), "characters": []}
    for ch in req["characters"]:
        r = _apply.apply_clip(ch["rig"], ch["clip"], None, bin_path=exe, scene_fps=fps_s, frame_start=0, stride=1,
                              name=ch["label"], work=ch["work"], materials="none")
        arm = r["armature"]
        arm["clip_label"] = ch["label"]
        head = r["head"]
        with np.load(os.path.join(ch["work"], "plan.npz"), allow_pickle=False) as z:
            frames, values = z["frames"].copy(), z["values"].copy()
        pose = measure_pose(arm, head, frames, values)
        e = _export.export_clip(ch["export_dir"], ch["label"], site=ch.get("site"), density=1, bin_path=exe,
                                work=ch["export_work"])
        snap = snapshot()
        item = {"label": ch["label"], "plan": {"frames": int(len(frames)), "curves": int(len(head["curves"])),
                                               "fps": head["scene"]},
                "pose": pose, "export": {"samples": int(e["samples"]), "clip": os.path.basename(e["out"]),
                                         "finish": [{"id": g["id"], "status": g["status"]} for g in e["gates"].get("gates", [])],
                                         "transfer": [{"id": g["id"], "status": g["status"]}
                                                      for g in e["transfer"].get("gates", [])]},
                "snapshot": snap, "final": snap}
        sc = _setup_render(req["cell"])
        _add_display_objects(sc, req["camera"])
        item["render"] = _render_frames(sc, arm, frames, ch["frames_dir"], ch["offset"])
        out["characters"].append(item)
    out["render_s"] = time.perf_counter() - t_all
    return out


def main(argv=None):
    a = bridge.script_args(argv or sys.argv)
    if len(a) != 2:
        raise SystemExit("usage: render_preview.py -- <request.json> <measurements.json>")
    with open(a[0], encoding="utf-8") as f:
        req = json.load(f)
    out = run(req)
    tmp = a[1] + ".partial"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, sort_keys=True)
    os.replace(tmp, a[1])
    print("render_preview done", len(out["characters"]), "candidate(s)")


if __name__ == "__main__":
    main()
