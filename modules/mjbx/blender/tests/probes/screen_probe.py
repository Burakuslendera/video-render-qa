"""Inside Blender: the hinge angle as the viewport shows it (constraint applied) and as stored.

blender -b <rig.blend> -P screen_probe.py -- <joint> <frames.json> <out.json>
"""
import json
import sys

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
joint = a[0]
frames = json.load(open(a[1], encoding="utf-8"))
sc = bpy.context.scene
arm = next(o for o in sc.objects if o.type == "ARMATURE")
out = []
for f in frames:
    sc.frame_set(int(f))
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    pb = ev.pose.bones[joint]
    # constraint-applied pose, expressed in the bone's own local space (the parent poses drop out)
    rel = ev.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space="LOCAL")
    out.append({"frame": f, "stored": arm.pose.bones[joint].rotation_euler.x, "screen": rel.to_euler("XYZ").x})
json.dump(out, open(a[2], "w", encoding="utf-8"))
print("screen_probe", len(out))
