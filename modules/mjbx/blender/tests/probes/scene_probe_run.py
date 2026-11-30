"""Inside Blender: dump scene_to_dict() as JSON.

blender -b <file.blend> -P scene_probe_run.py -- <bridge_dir> <out.json>
"""
import json
import sys

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender.scene_probe import scene_to_dict  # noqa: E402

d = scene_to_dict()
json.dump(d, open(a[1], "w", encoding="utf-8"))
print("scene_probe_run ok")
