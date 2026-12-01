"""Inside Blender: edit the applied scene on purpose, then dump scene_to_dict() as JSON.

blender -b <file.blend> -P scene_probe_edit.py -- <bridge_dir> <out.json> <mode>

Modes: ``mute`` mutes every LIMIT_ROTATION of the ``shoulder`` bone; ``span`` narrows the stored foot span to
[13, 21) while the stance runs keep covering the whole range;
``unknown`` marks the foot flags as never measured while the stance runs stay.
"""
import json
import sys

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender.scene_probe import scene_to_dict  # noqa: E402

arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "mjbx_rig" in o)
if a[2] == "mute":
    for c in arm.pose.bones["shoulder"].constraints:
        if c.type == "LIMIT_ROTATION":
            c.mute = True
elif a[2] == "span":
    p = json.loads(arm["mjbx_props"])
    lo, hi = float(bpy.context.scene.frame_start), float(bpy.context.scene.frame_end) + 1.0
    p["foot_runs_left"] = [[lo, hi]]
    p["foot_runs_right"] = [[lo, hi]]
    p["foot_span"] = [13.0, 21.0]
    arm["mjbx_props"] = json.dumps(p)
elif a[2] == "unknown":
    p = json.loads(arm["mjbx_props"])
    p["foot_flags_known"] = False          # the stance runs stay, but the source says they were never measured
    arm["mjbx_props"] = json.dumps(p)
else:
    raise SystemExit(f"unknown mode {a[2]!r}")
json.dump(scene_to_dict(), open(a[1], "w", encoding="utf-8"))
print("scene_probe_edit ok")
