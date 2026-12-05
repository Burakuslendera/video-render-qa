# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a preview ``.glb`` with Blender's own glTF importer and compare the leaf positions with forward kinematics
(run inside Blender 5.x; package D7, gate ``GT04``).

Usage::

    blender -b --factory-startup --python-exit-code 1 -P gltf_import_check.py -- <preview.glb> <expected.npz> <out-dir> --bin EXE

``expected.npz`` (``names``, ``pos`` (samples, objects, 3) in metres, ``frames``, ``fps`` (the plan's scene rate)) is
written by ``mjbx-blender export-gltf --expected-out``; the importer's scene runs at that rate (a file without ``fps``
is refused: a guessed rate would shift every sample). Blender's importer converts Y up to Z up; the world position of every leaf empty is
read with ``frame_set`` at every sample frame. The two position tables go to ``mjbx-blender check-gltf-import``, which
owns the ``GT04`` rule (at most 1e-5 m, an object the importer did not make is NOTM); nothing is compared here.
"""
import json
import os
import sys

import numpy as np

import bpy

if __package__:  # imported: as the installed extension (bl_ext.<repo>.mjbx) or as the mjbx_blender package
    from . import bridge
else:  # run as a script: blender -P gltf_import_check.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mjbx_blender import bridge  # noqa: E402


def measure(glb, expected_npz):
    """``(names, blender_pos, truth_pos, missing)``: Blender's imported leaf positions at the sample frames."""
    with np.load(expected_npz, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        truth = np.asarray(z["pos"], float)
        frames = np.asarray(z["frames"], float)
        if "fps" not in z.files:
            raise ValueError(f"{expected_npz} has no 'fps': export it again with this version of mjbx-blender")
        fps = float(z["fps"][0])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"the expected file's scene rate {fps!r} is not usable")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = int(round(fps))
    sc.render.fps_base = round(fps) / fps
    bpy.ops.import_scene.gltf(filepath=glb)
    by_key = {}
    for o in bpy.data.objects:
        key = o.get("mjbx_key")
        if key is not None:
            by_key[str(key)] = o
    missing = [n for n in names if n not in by_key]
    found = [n for n in names if n in by_key]
    t0 = float(frames[0])
    # the importer places the first sample at frame 0 of its own time axis; the scene starts there
    blender = np.empty((len(frames), len(found), 3))
    for i, f in enumerate(frames):
        sc.frame_set(int(round(f - t0)))
        for k, n in enumerate(found):
            blender[i, k] = by_key[n].matrix_world.translation[:]
    idx = [names.index(n) for n in found]
    return found, blender, truth[:, idx, :], missing


@bridge.exit_nonzero_on_error
def main(argv=None):
    pos, opt, _ = bridge.split_options(bridge.script_args(argv or sys.argv), {"bin"})
    if len(pos) != 3:
        raise SystemExit("usage: gltf_import_check.py -- <preview.glb> <expected.npz> <out-dir> --bin <mjbx-blender>")
    exe = bridge.find_bin(opt.get("bin"))
    glb, expected, work = pos[0], pos[1], pos[2]
    os.makedirs(work, exist_ok=True)
    found, b, t, missing = measure(glb, expected)
    with np.load(expected, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        truth = np.asarray(z["pos"], float)
    full = np.full(truth.shape, np.nan)
    for k, n in enumerate(found):
        full[:, names.index(n), :] = b[:, k, :]
    width = max(1, max(len(n) for n in names))
    arr = np.asarray(names, dtype=f"<U{width}")
    b_npz, t_npz = os.path.join(work, "gltf_blender.npz"), os.path.join(work, "gltf_truth.npz")
    np.savez(b_npz, names=arr, pos=full)
    np.savez(t_npz, names=arr, pos=truth)
    rc, doc = bridge.run(exe, ["check-gltf-import", "--blender", b_npz, "--truth", t_npz, "--out",
                               os.path.join(work, "gltf_import_gates.json"), "--overwrite"], ok_codes=(0, 1))
    g = doc["gates"][0]
    print("gltf-import", g["id"], g["status"], g.get("value"), json.dumps(g.get("detail", {}), sort_keys=True))
    if g["status"] != "PASS":
        raise SystemExit(f"glTF import check: {g['id']} is {g['status']}")


if __name__ == "__main__":
    main()
