"""Regression experiment (package D5; kept from the F3 research, run by test_regress.py; it measures Blender itself and
so deliberately does not use the bridge writer).
D3: scene time mapping (fps, frame_map), subframe precision with 600 Hz keys, Euler wrap, handle shape without update (Blender 5.3.0)."""
import bpy, math, json, numpy as np
from mathutils import Euler, Quaternion
res = {}
sc = bpy.context.scene
LIN = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items['LINEAR'].value

def mk(name, path, idx, frames, vals, ipo=LIN, update=True):
    ob = bpy.data.objects.new(name, None); sc.collection.objects.link(ob)
    act = bpy.data.actions.new(name); slot = act.slots.new(id_type='OBJECT', name=name)
    cb = act.layers.new("L").strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    fc = cb.fcurves.new(path, index=idx); n = len(frames); fc.keyframe_points.add(n)
    co = np.empty(2*n, np.float32); co[0::2] = frames; co[1::2] = vals
    fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", [ipo]*n)
    if update: fc.update()
    ob.animation_data_create(); ob.animation_data.action = act; ob.animation_data.action_slot = slot
    return ob, fc

def loc_x(ob, f):
    fi = int(math.floor(f)); sc.frame_set(fi, subframe=f-fi)
    return ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).location.x

# A. fps does not enter evaluation; frame_map does (ctime = (cfra+subframe)*framelen)
ob, fc = mk("t", "location", 0, [0, 100], [0, 100])
out = {}
for fps, base in ((30, 1.0), (24, 1.0), (60, 1.0), (30, 1.001)):
    sc.render.fps = fps; sc.render.fps_base = base
    out[f"fps={fps},base={base}"] = [round(loc_x(ob, f),3) for f in (10, 10.5)]
sc.render.fps = 30; sc.render.fps_base = 1.0
sc.render.frame_map_old = 1; sc.render.frame_map_new = 2
out["frame_map old=1 new=2 (scene frame 10, 10.5)"] = [round(loc_x(ob, f),3) for f in (10, 10.5)]
sc.render.frame_map_old = 2; sc.render.frame_map_new = 1
out["frame_map old=2 new=1 (scene frame 10, 10.5)"] = [round(loc_x(ob, f),3) for f in (10, 10.5)]
sc.render.frame_map_old = 1; sc.render.frame_map_new = 1
res["A_time_mapping_(curve value = action frame)"] = out

# B. 600 Hz keys on a 30 fps scene: key i at frame i/20 (+1 offset), value = sin; precision of evaluation at 600 Hz instants and mid-instants
N = 600*9+1; i = np.arange(N); fr = 1.0 + i/20.0; vals = np.sin(2*np.pi*0.7*i/600.0)
ob, fc = mk("hz600", "location", 0, fr, vals)
worst_on = 0; worst_mid = 0; worst_lin = 0
rng = np.random.default_rng(1)
for k in rng.integers(0, N-2, 300):
    t_on = 1.0 + k/20.0
    worst_on = max(worst_on, abs(loc_x(ob, t_on) - vals[k]))
    mid = (vals[k] + vals[k+1]) / 2
    worst_mid = max(worst_mid, abs(loc_x(ob, t_on + 0.025) - mid))
res["B_600Hz_keys_on_30fps_scene"] = dict(keys=N, max_abs_err_on_key_frames=float(worst_on), max_abs_err_midpoint_vs_lerp=float(worst_mid),
    note="frame float32 at t=9 s (frame 271): spacing 0.05 frame, float32 eps at 271 is 3e-5")
# float32 key-time resolution
f = np.float32(1.0 + 600*9/20.0); res["B_float32_frame_eps_at_end"] = float(np.spacing(f))

# C. Euler wrap: -179 deg -> +179 deg keyed as Euler Z, evaluated mid
ob, fc = mk("eul", "rotation_euler", 2, [1, 2], [math.radians(-179), math.radians(179)])
fi = 1; sc.frame_set(1, subframe=0.5)
e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).rotation_euler
res["C_euler_wrap_mid_deg"] = round(math.degrees(e.z), 2)
# gimbal: Euler XYZ with Y=90 deg: two different (x,z) give same rotation
a = Euler((math.radians(10), math.radians(90), math.radians(20)), 'XYZ').to_quaternion()
b = Euler((math.radians(30), math.radians(90), math.radians(40)), 'XYZ').to_quaternion()
res["C_gimbal_xyz_y90_same_rotation_diff_xz"] = dict(angle_deg=round(math.degrees(a.rotation_difference(b).angle),3),
    note="(x=10,z=20) and (x=30,z=40) are the same orientation: euler->euler interpolation is path-ambiguous near y=90")

# D. handle shape: bezier, foreach_set only vs update
bez = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items['BEZIER'].value
steps = [0,0,0,1,1,1,0,0]
o1, f1 = mk("bz_upd", "location", 0, list(range(8)), steps, ipo=bez, update=True)
o2, f2 = mk("bz_noupd", "location", 0, list(range(8)), steps, ipo=bez, update=False)
res["D_bezier_mid_values_frame2.5/3.5/5.5_update_vs_no_update"] = dict(
    update=[round(f1.evaluate(x),4) for x in (2.5,3.5,5.5)], no_update=[round(f2.evaluate(x),4) for x in (2.5,3.5,5.5)],
    handles_noupdate_k3=[tuple(f2.keyframe_points[3].handle_left), tuple(f2.keyframe_points[3].handle_right)])
f1.auto_smoothing = 'CONT_ACCEL'; res["D_auto_smoothing_readback"] = f1.auto_smoothing
print("RESULT_JSON", json.dumps(res))
import sys
open(sys.argv[sys.argv.index("--") + 1], "w").write(json.dumps(res, indent=1))
