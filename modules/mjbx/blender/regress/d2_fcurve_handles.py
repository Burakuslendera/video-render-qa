"""Regression experiment (package D5; kept from the F3 research, run by test_regress.py; it measures Blender itself and
so deliberately does not use the bridge writer).
D2: handles, auto-clamped overshoot, foreach_set + update(), sort, extrapolation (Blender 5.3.0)."""
import bpy, math, json, numpy as np

def mkcurve(name="o", path="location", idx=0):
    ob = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(ob)
    act = bpy.data.actions.new(name); slot = act.slots.new(id_type='OBJECT', name=name)
    cb = act.layers.new("L").strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    fc = cb.fcurves.new(path, index=idx)
    ob.animation_data_create(); ob.animation_data.action = act; ob.animation_data.action_slot = slot
    return ob, fc

def ev(fc, f): return fc.evaluate(f)

res = {}
steps = np.array([0,0,0,1,1,1,0,0], float)  # step-like data, keys on frames 0..7
fr = np.arange(len(steps), dtype=np.float32)
dense = np.linspace(0, 7, 701)
def run(label, handle=None, smoothing=None, ipo='BEZIER', do_update=True, set_handle_after=None):
    ob, fc = mkcurve(label)
    n = len(fr); fc.keyframe_points.add(n)
    co = np.empty(2*n, np.float32); co[0::2] = fr; co[1::2] = steps
    fc.keyframe_points.foreach_set("co", co)
    ipo_v = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[ipo].value
    fc.keyframe_points.foreach_set("interpolation", [ipo_v]*n)
    if handle:
        e = bpy.types.Keyframe.bl_rna.properties["handle_left_type"].enum_items[handle].value
        fc.keyframe_points.foreach_set("handle_left_type", [e]*n); fc.keyframe_points.foreach_set("handle_right_type", [e]*n)
    if smoothing: fc.auto_smoothing = smoothing
    if do_update: fc.update()
    v = np.array([ev(fc, f) for f in dense])
    kp = fc.keyframe_points
    return dict(min=round(float(v.min()),4), max=round(float(v.max()),4),
                handles_k3=[tuple(round(x,3) for x in kp[3].handle_left), tuple(round(x,3) for x in kp[3].handle_right)],
                at_keys=[round(ev(fc, float(f)),4) for f in range(8)])

res["bezier_default_AUTO_ANIM(auto-clamped)+update"] = run("a")
res["bezier_AUTO(no clamp)+update"] = run("b", handle='AUTO')
res["bezier_AUTO_ANIM+smoothing_CONT_ACCEL"] = run("c", smoothing='CONT_ACCEL')
res["bezier_AUTO_ANIM, NO update()"] = run("d", do_update=False)
res["LINEAR (no update needed)"] = run("e", ipo='LINEAR', do_update=False)
# bezier requested but handles never computed: show raw handle coordinates of key 3 and eval
# unsorted foreach_set without update
ob, fc = mkcurve("u"); n = 4; fc.keyframe_points.add(n)
co = np.array([3,30, 1,10, 2,20, 0,0], np.float32)
fc.keyframe_points.foreach_set("co", co)
lin = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items['LINEAR'].value
fc.keyframe_points.foreach_set("interpolation", [lin]*n)
before = [round(ev(fc, f),3) for f in (0.5,1.5,2.5)]
fc.update()
after = [round(ev(fc, f),3) for f in (0.5,1.5,2.5)]
res["unsorted_keys_LINEAR"] = dict(eval_before_update=before, eval_after_update=after, expected=[5.0,15.0,25.0])
# extrapolation
ob, fc = mkcurve("x"); fc.keyframe_points.add(2)
fc.keyframe_points.foreach_set("co", np.array([0,0,1,10], np.float32)); fc.keyframe_points.foreach_set("interpolation", [lin]*2)
fc.update()
ex = {}
for mode in ('CONSTANT','LINEAR'):
    fc.extrapolation = mode; ex[mode] = [round(ev(fc,f),3) for f in (-1, 2, 5)]
res["extrapolation_LINEAR_keys(-1,2,5)"] = ex
# bezier + LINEAR extrapolation
ob, fc = mkcurve("x2"); fc.keyframe_points.add(3)
fc.keyframe_points.foreach_set("co", np.array([0,0,1,10,2,10.5], np.float32)); fc.update()
fc.extrapolation='LINEAR'; res["extrapolation_LINEAR_bezier_keys0,1,2_eval(-1,3)"] = [round(ev(fc,f),3) for f in (-1,3)]
# synthetic 'arc' error: sin motion keyed at 30 fps, eval at midpoints
t = np.arange(0, 60); true = lambda f: 0.5*np.sin(2*math.pi*f/12.0)
def arc(label, **kw):
    ob, fc = mkcurve(label); n = len(t); fc.keyframe_points.add(n)
    co = np.empty(2*n, np.float32); co[0::2] = t; co[1::2] = true(t)
    fc.keyframe_points.foreach_set("co", co)
    ipo = kw.get('ipo','BEZIER'); iv = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[ipo].value
    fc.keyframe_points.foreach_set("interpolation", [iv]*n)
    if kw.get('handle'):
        e = bpy.types.Keyframe.bl_rna.properties["handle_left_type"].enum_items[kw['handle']].value
        fc.keyframe_points.foreach_set("handle_left_type", [e]*n); fc.keyframe_points.foreach_set("handle_right_type", [e]*n)
    if kw.get('smoothing'): fc.auto_smoothing = kw['smoothing']
    fc.update()
    ff = np.arange(2, 57, 0.05); err = np.array([ev(fc, f) for f in ff]) - true(ff)
    return round(float(np.abs(err).max())*1000, 3)
res["sin_period12frames_max_abs_err_mm(amp 0.5 m)"] = dict(
    LINEAR=arc("s1", ipo='LINEAR'), BEZIER_autoclamped=arc("s2"), BEZIER_AUTO=arc("s3", handle='AUTO'),
    BEZIER_AUTO_CONT_ACCEL=arc("s4", handle='AUTO', smoothing='CONT_ACCEL'))
print("RESULT_JSON", json.dumps(res))
import sys
open(sys.argv[sys.argv.index("--") + 1], "w").write(json.dumps(res, indent=1))
