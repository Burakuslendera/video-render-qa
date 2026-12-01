"""Inside Blender: world positions of the mannequin geoms and the site empties at the given (sub)frames.

blender -b <rig.blend> -P world_probe.py -- <samples.json> <out.npz>
samples.json: {"frames": [float, ...]}; out.npz: names (k,), pos (n, k, 3).
"""
import json
import math
import sys

import numpy as np

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
frames = json.load(open(a[0], encoding="utf-8"))["frames"]
sc = bpy.context.scene
objs = sorted((o for o in sc.objects if "mujoco_geom" in o or "mujoco_site" in o), key=lambda o: o.name)
pos = np.empty((len(frames), len(objs), 3))
for i, f in enumerate(frames):
    fi = math.floor(f)
    sc.frame_set(fi, subframe=f - fi)
    for k, o in enumerate(objs):
        pos[i, k] = o.matrix_world.translation
np.savez(a[1], names=np.array([o.name for o in objs]), pos=pos)
print("world_probe", len(frames), "frames", len(objs), "objects")
