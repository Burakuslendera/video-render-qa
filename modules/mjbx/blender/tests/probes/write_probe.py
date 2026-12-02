"""Inside Blender: the keyframe writer on its own (sorting, handle write order, speed).

blender -b --factory-startup -P write_probe.py -- <bridge_dir> <out.json>
"""
import json
import sys
import time

import numpy as np

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender import fcurves  # noqa: E402

tables = fcurves.enum_tables()
res = {}


def bag_for(name):
    ob = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(ob)
    return ob, fcurves.new_action_for(ob, name)[2]


# R3: unsorted input. update() sorts; evaluating the curve gives the right values.
ob, bag = bag_for("unsorted")
fc, rb = fcurves.write_curve(bag, "location", 0, [3, 1, 2, 0], [30, 10, 20, 0], tables=tables)
res["unsorted_eval_0.5_1.5_2.5"] = [fc.evaluate(x) for x in (0.5, 1.5, 2.5)]
res["unsorted_readback_frames"] = rb["co"][:, 0].tolist()

# M3: what update() does to handles, by handle type
n = 8
frames = np.arange(n, dtype=np.float32)
vals = np.array([0, 0, 0, 1, 1, 1, 0, 0], np.float32)
hl = np.stack([frames - 0.31, vals + 0.17], 1)
hr = np.stack([frames + 0.29, vals - 0.13], 1)
m3 = {}
for ht in ("FREE", "ALIGNED", "AUTO", "AUTO_CLAMPED"):
    ob, bag = bag_for("m3_" + ht)
    fc, rb = fcurves.write_curve(bag, "location", 0, frames, vals, tables=tables, interpolation="BEZIER",
                                 handle_type=ht, handle_left=hl, handle_right=hr)
    d = max(float(np.abs(rb["hl"] - hl).max()), float(np.abs(rb["hr"] - hr).max()))
    m3[ht] = {"max_handle_delta": d,
              "handle_type_values_readback": sorted({int(v) for v in rb["hlt"]} | {int(v) for v in rb["hrt"]}),
              "co_max_delta": float(np.abs(rb["co"][:, 1] - vals).max())}
res["m3_handle_delta_after_update"] = m3

# R3: write speed, 245 curves x 5401 keys
ob, bag = bag_for("perf")
fr = np.float32(1) + np.arange(5401, dtype=np.float32) / np.float32(20)
t0 = time.perf_counter()
for c in range(245):
    fcurves.write_curve(bag, f'pose.bones["b{c}"].rotation_euler', 0, fr, np.sin(np.arange(5401) * 0.01 + c), tables=tables)
res["write_245_curves_x_5401_keys_seconds"] = time.perf_counter() - t0
json.dump(res, open(a[1], "w", encoding="utf-8"))
print("write_probe done")
