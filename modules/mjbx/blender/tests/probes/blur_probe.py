"""Inside Blender: key a clip in adaptive mode, switch motion blur on in the scene, run the adaptive transfer check.

    blender -b --factory-startup -P blur_probe.py -- <bridge_dir> <rig.json> <clip.npz> <work_dir> <out.json> <case>
        [--shutter S] [--position START|CENTER|END] [--eps-mm E]

``case`` is ``ok`` (blur on, everything measured), ``off`` (blur off), ``no_samples`` (blur on, the shutter measurement
returns nothing), ``unreadable`` (the caller gives no blur state) or ``bad_shutter`` (shutter 0). The result file holds
``raised`` (the error text, or null) and the gates of ``adaptive_gates.json``.
"""
import json
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:]
bridge_dir, rig, clip, work, out, case = argv[:6]
opt = {}
rest = argv[6:]
while rest:
    key = rest.pop(0).lstrip("-")
    opt[key] = rest.pop(0)
sys.path.insert(0, bridge_dir)
import bpy  # noqa: E402
from mjbx_blender import apply_clip as ac, bridge, transfer  # noqa: E402

res = {"case": case, "raised": None, "gates": None}
try:
    shutter = float(opt.get("shutter", 0.5))
    position = opt.get("position", "CENTER")
    if case == "off":
        spec = "off"
    elif case == "unreadable":
        spec = None                      # the caller did not say: the run must stop, not read the factory scene
    elif case == "bad_shutter":
        spec = {"use": True, "shutter": 0.0, "position": position}
    else:
        spec = {"use": True, "shutter": shutter, "position": position}
    if case == "no_samples":
        transfer.measure_shutter = lambda *a, **k: None
    ac.apply_clip(rig, clip, None, work=work, scene_fps=30, mode="adaptive", eps_mm=float(opt.get("eps-mm", 1.0)),
                  allow_unknown_contacts=True, motion_blur=spec)
except BaseException as e:  # noqa: BLE001 - the probe reports every failure
    res["raised"] = f"{type(e).__name__}: {e}"[:1500]
gp = os.path.join(work, "adaptive_gates.json")
if os.path.exists(gp):
    with open(gp, encoding="utf-8") as f:
        d = json.load(f)
    res["gates"] = {g["id"]: {"status": g["status"], "value": g.get("value"), "detail": g.get("detail")} for g in d["gates"]}
with open(out, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
