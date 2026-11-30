"""Regression experiment (package D5; kept from the F3 research, run by test_regress.py; it measures Blender itself and
so deliberately does not use the bridge writer).
D5: armature traps (Blender 5.3.0): rotation_mode vs keyed path, connected-bone location, Limit Rotation vs wrapped hinge, parent-bone object offset."""
import bpy, math, json, numpy as np
from mathutils import Vector, Quaternion, Matrix
res = {}
sc = bpy.context.scene
LIN = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items['LINEAR'].value
arm_d = bpy.data.armatures.new("A"); arm = bpy.data.objects.new("A", arm_d); sc.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_d.edit_bones
r = eb.new("r"); r.head = (0,0,0); r.tail = (0,0.2,0)
c = eb.new("c"); c.head = (0,0.2,0); c.tail = (0,0.4,0); c.parent = r; c.use_connect = True
h = eb.new("h"); h.head = (1,0,0); h.tail = (1,0.2,0); h.parent = r; h.use_connect = False
bpy.ops.object.mode_set(mode='POSE')
pb = arm.pose.bones
def key(bone, prop, idx, fr, vals, act=[None]):
    if act[0] is None:
        a = bpy.data.actions.new("act"); s = a.slots.new(id_type='OBJECT', name="A")
        act[0] = (a, a.layers.new("L").strips.new(type='KEYFRAME').channelbag(s, ensure=True), s)
        arm.animation_data_create(); arm.animation_data.action = a; arm.animation_data.action_slot = s
    fc = act[0][1].fcurves.new(f'pose.bones["{bone}"].{prop}', index=idx)
    n = len(fr); fc.keyframe_points.add(n); co = np.empty(2*n, np.float32); co[0::2] = fr; co[1::2] = vals
    fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", [LIN]*n); fc.update()
# 1) r in XYZ mode but quaternion keyed
pb["r"].rotation_mode = 'XYZ'
key("r", "rotation_quaternion", 0, [1,2], [1, math.cos(math.radians(45))]); key("r", "rotation_quaternion", 3, [1,2], [0, math.sin(math.radians(45))])
# 2) connected child 'c': location keyed
key("c", "location", 0, [1,2], [0, 0.5])
# 3) hinge h: rotation_euler.x keyed to 3.5 rad with Limit Rotation [-2.0, 2.0] (local)
pb["h"].rotation_mode = 'XYZ'
key("h", "rotation_euler", 0, [1,2], [0, 3.5])
lim = pb["h"].constraints.new('LIMIT_ROTATION'); lim.use_limit_x = True; lim.min_x = -2.0; lim.max_x = 2.0; lim.owner_space = 'LOCAL'
sc.frame_set(2)
dg = bpy.context.evaluated_depsgraph_get(); ae = arm.evaluated_get(dg)
r_q = ae.pose.bones["r"].matrix.to_quaternion()
res["1_rot_mode_XYZ_with_quaternion_keys: root pose rotation (deg about Z)"] = round(math.degrees(2*math.atan2(r_q.z, r_q.w)), 3)
res["1b_stored_pose_quaternion(still written)"] = [round(x,3) for x in pb["r"].rotation_quaternion]
cl = ae.pose.bones["c"].matrix.translation - ae.pose.bones["r"].matrix.translation
res["2_connected_bone_location_key_0.5_effect: child head offset from parent (m)"] = [round(x,3) for x in cl]
hq = ae.pose.bones["h"].matrix.to_euler('XYZ')
res["3_limit_rotation: keyed 3.5 rad, limit +-2.0 -> evaluated X (rad)"] = round(hq.x, 4)
res["3b_stored_rotation_euler.x(not clamped)"] = round(pb["h"].rotation_euler.x, 4)
# 4) limit and wrapped value: keyed 2*pi-0.3 (=-0.3 mod 2pi) vs limit
pb["h"].rotation_euler.x = 0.0
a = arm.animation_data.action
# direct pose set (no anim) to test constraint conversion at wrapped values
arm.animation_data.action = None
out = {}
for v in (-3.0, 3.0, 3.14, 3.2, 6.0, -0.3):
    pb["h"].rotation_euler.x = v
    lim.min_x = -3.5; lim.max_x = 3.5
    bpy.context.view_layer.update()
    e = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones["h"].matrix.to_euler('XYZ')
    out[str(v)] = round(e.x, 4)
res["4_limit(+-3.5 rad)_keyed_hinge_value->evaluated X (matrix->euler wraps at pi)"] = out
print("RESULT_JSON", json.dumps(res))
import sys
open(sys.argv[sys.argv.index("--") + 1], "w").write(json.dumps(res, indent=1))
