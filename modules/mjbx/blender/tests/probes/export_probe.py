"""Inside Blender: run ``export_clip`` on purpose in a damaged state.

blender -b <file.blend> -P export_probe.py -- <bridge_dir> <out_dir> <mode> [density]

Modes:
* ``mistimed``: the exporter reads every pose and every world position at ``frame_set(frame)`` with the sub-frame
  dropped (the failure a Blender API change or a regression would make); the run must stop before ``out_dir`` gets a
  clip.
* ``delete-geom``: one geom object of the rig is deleted from the scene first.
"""
import sys
import types

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender import export_clip as ec  # noqa: E402

mode, density = a[2], int(a[3]) if len(a) > 3 else 1
if mode == "mistimed":
    class _Scene:
        def __init__(self, s):
            self._s = s

        def __getattr__(self, name):
            return getattr(self._s, name)

        def frame_set(self, frame, subframe=0.0):
            self._s.frame_set(frame)

    ec.bpy = types.SimpleNamespace(context=types.SimpleNamespace(scene=_Scene(bpy.context.scene)), app=bpy.app)
elif mode == "delete-geom":
    victim = next(o for o in bpy.context.scene.objects if "mujoco_geom" in o)
    print("deleted", victim["mujoco_geom"])
    bpy.data.objects.remove(victim, do_unlink=True)
else:
    raise SystemExit(f"unknown mode {mode!r}")
ec.export_clip(a[1], "probe", density=density)
print("export_probe finished without an error")
