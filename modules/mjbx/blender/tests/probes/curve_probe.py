"""Inside Blender: damage the keyed action of the rig on purpose and save the file (a rig whose channel lost its curve).

blender -b <file.blend> -P curve_probe.py -- <bridge_dir> <out.blend> <mode>

Modes:
* ``drop-hinge``: the F-curve of the Euler x of the first hinge bone is removed from the action.
* ``drop-root-x``: the F-curve of ``root.location[0]`` is removed.
* ``empty-hinge``: every key of the F-curve of the first hinge is removed; the curve itself stays.
* ``single-quote-root-x``: the ``root.location[0]`` curve is re-created with a single-quoted data path (the same
  RNA target, a different text): it is not a missing channel.
* ``drop-hinge-y``: the (never read) F-curve ``rotation_euler[1]`` of the first hinge is removed; there is none
  on a rig made by ``apply_clip``, so this only proves the probe changes nothing it should not.
"""
import sys

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender import export_clip as ec  # noqa: E402

out, mode = a[1], a[2]
arm = ec._find_rig(bpy.context.scene)
hinge = next(b.name for b in arm.pose.bones if b.name != "root")
ad = arm.animation_data
bag = next(s.channelbag(ad.action_slot) for ly in ad.action.layers for s in ly.strips if s.type == "KEYFRAME")
want = {"drop-hinge": (f'pose.bones["{hinge}"].rotation_euler', 0), "empty-hinge": (f'pose.bones["{hinge}"].rotation_euler', 0),
        "drop-root-x": ('pose.bones["root"].location', 0), "single-quote-root-x": ('pose.bones["root"].location', 0), "drop-hinge-y": (f'pose.bones["{hinge}"].rotation_euler', 1)}[mode]
fc = next((f for f in bag.fcurves if (f.data_path, f.array_index) == want), None)
if mode == "drop-hinge-y":
    assert fc is None
elif mode == "empty-hinge":
    while len(fc.keyframe_points):
        fc.keyframe_points.remove(fc.keyframe_points[0])
elif mode == "single-quote-root-x":
    vals = [(kp.co[0], kp.co[1]) for kp in fc.keyframe_points]
    bag.fcurves.remove(fc)
    nf = bag.fcurves.new("pose.bones['root'].location", index=0)
    nf.keyframe_points.add(len(vals))
    for kp, (x, y) in zip(nf.keyframe_points, vals):
        kp.co = (x, y)
        kp.interpolation = "LINEAR"
    nf.update()
else:
    bag.fcurves.remove(fc)
print("curve_probe", mode, hinge, want)
bpy.ops.wm.save_as_mainfile(filepath=out)
