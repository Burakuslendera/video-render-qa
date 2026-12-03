"""Inside Blender: the channel count of a good rig. blender -b <file.blend> -P channels_probe.py -- <bridge_dir> <out_dir> <out.json>"""
import json
import sys

import bpy

a = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, a[0])
from mjbx_blender import export_clip as ec, transfer  # noqa: E402

r = ec.export_clip(a[1], "probe", density=4)
arm = ec._find_rig(bpy.context.scene)
desc = json.loads(arm["mjbx_rig"])
hinges = [j["name"] for j in desc["joints"] if j["type"] == "hinge"]
miss = transfer.missing_channels(arm, hinges)
json.dump({"hinges": len(hinges), "missing": len(miss), "expected": r["source_pose_channels"]["expected"],
           "result_missing": r["source_pose_channels"]["missing"]}, open(a[2], "w"))
