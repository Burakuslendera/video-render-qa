"""Inside Blender: on a rig whose ``root.location[0]`` curve has a single-quoted data path, does the pose move?

blender -b <file.blend> -P quote_probe.py -- <result.json>

Writes ``{"curve_at_10": ..., "pose_x": {"1": ..., "10": ...}, "pose_z": {...}}``: the curve's own value at frame 10 and the
pose bone's location x and z after ``frame_set`` (z has a normal curve, so it shows the evaluation works at all).
"""
import json
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
ad = arm.animation_data
bag = next(s.channelbag(ad.action_slot) for ly in ad.action.layers for s in ly.strips if s.type == "KEYFRAME")
curve = next(f for f in bag.fcurves if f.data_path == "pose.bones['root'].location" and f.array_index == 0)
res = {"curve_at_10": curve.evaluate(10.0), "pose_x": {}, "pose_z": {}}
for f in (1, 10, 20):
    bpy.context.scene.frame_set(f)
    loc = arm.pose.bones["root"].location
    res["pose_x"][str(f)], res["pose_z"][str(f)] = float(loc[0]), float(loc[2])
with open(out, "w", encoding="utf-8") as fh:
    json.dump(res, fh)
