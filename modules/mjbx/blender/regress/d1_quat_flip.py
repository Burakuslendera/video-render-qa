"""Regression experiment (package D5; kept from the F3 research, run by test_regress.py; it measures Blender itself and
so deliberately does not use the bridge writer).
D1: quaternion F-curves are interpolated per component; no normalization, no sign fix (Blender 5.3.0).
Run: blender -b --factory-startup -P d1_quat_flip.py"""
import bpy, math, json, numpy as np
from mathutils import Quaternion

def mk(name):
    ob = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(ob)
    ob.rotation_mode = 'QUATERNION'
    return ob

def key_quats(ob, frames, quats, interp='LINEAR'):
    act = bpy.data.actions.new(ob.name+"_act")
    slot = act.slots.new(id_type='OBJECT', name=ob.name)
    layer = act.layers.new("L"); strip = layer.strips.new(type='KEYFRAME')
    cb = strip.channelbag(slot, ensure=True)
    lin = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[interp].value
    for k in range(4):
        fc = cb.fcurves.new("rotation_quaternion", index=k)
        n = len(frames); fc.keyframe_points.add(n)
        co = np.empty(2*n, np.float32); co[0::2] = frames; co[1::2] = [q[k] for q in quats]
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [lin]*n)
        fc.update()
    ob.animation_data_create(); ob.animation_data.action = act; ob.animation_data.action_slot = slot

def eval_at(ob, f):
    sc = bpy.context.scene
    fi = int(math.floor(f)); sc.frame_set(fi, subframe=f-fi)
    ob_e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return ob_e.matrix_world.to_quaternion(), Quaternion(ob_e.rotation_quaternion)

def ang(a, b):
    d = abs(a.dot(b)); return 2*math.acos(min(1.0, d))

res = {}
axis = (0, 0, 1)
# case A: 20 deg rotation per frame, sign-continuous vs sign-flipped on second key
q0 = Quaternion(axis, 0.0); q1 = Quaternion(axis, math.radians(20))
for label, k1 in (("continuous", q1), ("flipped_sign", Quaternion([-c for c in q1]))):
    ob = mk("A_"+label); key_quats(ob, [1, 2], [q0, k1])
    rows = []
    for f in (1.0, 1.25, 1.5, 1.75, 2.0):
        qm, qraw = eval_at(ob, f)
        true = q0.slerp(q1, f-1)
        rows.append(dict(frame=f, raw=[round(x, 4) for x in qraw], err_deg=round(math.degrees(ang(qm, true)), 3)))
    res["A_"+label] = rows
# case B: exact antipodal flip, midpoint -> zero vector -> normalize_qt fallback
ob = mk("B_zero"); key_quats(ob, [1, 2], [Quaternion((1,0,0,0)), Quaternion((-1,0,0,0))])
qm, qraw = eval_at(ob, 1.5)
res["B_antipodal_mid"] = dict(raw=[round(x, 6) for x in qraw], used=[round(x, 4) for x in qm],
    rot_angle_deg=round(math.degrees(2*math.acos(min(1,abs(qm.w)))), 2), axis=[round(x,3) for x in qm.axis])
# case C: big rotation per frame: component lerp+normalize (NLERP) vs slerp, 150 deg step, sign-continuous
q0 = Quaternion((0,0,1), 0.0); q1 = Quaternion((0,0,1), math.radians(150))
ob = mk("C_nlerp"); key_quats(ob, [1, 2], [q0, q1])
worst = 0; rows = []
for i in range(0, 21):
    f = 1 + i/20; qm, _ = eval_at(ob, f)
    e = math.degrees(ang(qm, q0.slerp(q1, f-1))); worst = max(worst, e); rows.append((round(f,2), round(e,3)))
res["C_nlerp_150deg_step"] = dict(max_err_deg=round(worst, 3), samples=rows[::4])
# case D: 600 Hz keys on a 30fps scene (frame = i/20), flip every 17th key, vs continuous
n = 200; fr = 1 + np.arange(n)/20.0
th = np.sin(np.arange(n)/40.0*math.tau)*math.radians(120)
qs = [Quaternion((0.3,0.5,0.8), t) for t in th]
qf = [Quaternion([-c for c in q]) if (i % 17 == 8) else q for i, q in enumerate(qs)]
ob1 = mk("D_cont"); key_quats(ob1, fr, qs); ob2 = mk("D_flip"); key_quats(ob2, fr, qf)
bad = 0; worst = 0
for i in range(0, n-1):
    f = fr[i] + 0.025
    a, _ = eval_at(ob1, f); b, _ = eval_at(ob2, f)
    e = math.degrees(ang(a, b)); worst = max(worst, e)
    if e > 1.0: bad += 1
res["D_600Hz_flip_every17"] = dict(samples_checked=n-1, samples_wrong_gt_1deg=bad, max_err_deg=round(worst, 2))
print("RESULT_JSON", json.dumps(res))
import sys
open(sys.argv[sys.argv.index("--") + 1], "w").write(json.dumps(res, indent=1))
