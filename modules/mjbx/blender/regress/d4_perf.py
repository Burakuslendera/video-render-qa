"""Regression experiment (package D5; kept from the F3 research, run by test_regress.py; it measures Blender itself and
so deliberately does not use the bridge writer).
D4: key-writing performance, one F-curve, n keys (Blender 5.3.0). Times in seconds."""
import bpy, time, json, numpy as np
res = {}
def newcurve(name):
    ob = bpy.data.objects.new(name, None); bpy.context.scene.collection.objects.link(ob)
    act = bpy.data.actions.new(name); slot = act.slots.new(id_type='OBJECT', name=name)
    cb = act.layers.new("L").strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    fc = cb.fcurves.new("location", index=0); ob.animation_data_create()
    ob.animation_data.action = act; ob.animation_data.action_slot = slot
    return ob, fc
LIN = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items['LINEAR'].value
for n in (1000, 3000, 9000):
    r = {}
    v = np.sin(np.arange(n)/50.0)
    ob, fc = newcurve(f"fs{n}"); t0 = time.perf_counter()
    fc.keyframe_points.add(n); co = np.empty(2*n, np.float32); co[0::2] = np.arange(n); co[1::2] = v
    fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", [LIN]*n); fc.update()
    r["add+foreach_set+update"] = round(time.perf_counter()-t0, 4)
    ob, fc = newcurve(f"fi{n}"); t0 = time.perf_counter()
    for i in range(n): fc.keyframe_points.insert(float(i), float(v[i]), options={'FAST'})
    r["keyframe_points.insert(FAST)+final update"] = None
    fc.update(); r["keyframe_points.insert(FAST)+final update"] = round(time.perf_counter()-t0, 4)
    if n <= 3000:
        ob, fc = newcurve(f"fn{n}"); t0 = time.perf_counter()
        for i in range(n): fc.keyframe_points.insert(float(i), float(v[i]))
        r["keyframe_points.insert (handles recalc each key)"] = round(time.perf_counter()-t0, 4)
        ob = bpy.data.objects.new(f"kk{n}", None); bpy.context.scene.collection.objects.link(ob)
        t0 = time.perf_counter()
        for i in range(n):
            ob.location.x = float(v[i]); ob.keyframe_insert("location", index=0, frame=float(i))
        r["obj.keyframe_insert"] = round(time.perf_counter()-t0, 4)
    res[str(n)] = r
print("RESULT_JSON", json.dumps(res))
import sys
open(sys.argv[sys.argv.index("--") + 1], "w").write(json.dumps(res, indent=1))
