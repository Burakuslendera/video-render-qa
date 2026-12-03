"""Inside Blender: key a clip in adaptive mode, switch motion blur on in the scene, run the adaptive transfer check.

    blender -b --factory-startup -P blur_probe.py -- <bridge_dir> <rig.json> <clip.npz> <work_dir> <out.json> <case>
        [--shutter S] [--position START|CENTER|END] [--eps-mm E]

``case`` is ``ok`` (blur on, everything measured), ``off`` (blur off), ``no_samples`` (blur on, the shutter measurement
returns nothing), ``unreadable`` (the scene state cannot be read) or ``bad_shutter`` (shutter 0). The result file holds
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
    r = ac.apply_clip(rig, clip, None, work=work, scene_fps=30, mode="adaptive", eps_mm=float(opt.get("eps-mm", 1.0)),
                      allow_unknown_contacts=True)
    sc = bpy.context.scene
    on = case != "off"
    sc.render.use_motion_blur = on
    if case == "bad_shutter":
        sc.render.motion_blur_shutter = 0.0
    else:
        sc.render.motion_blur_shutter = float(opt.get("shutter", 0.5))
    sc.render.motion_blur_position = opt.get("position", "CENTER")
    if case == "unreadable":
        transfer.motion_blur_state = lambda scene, steps=transfer.MB_MEASURE_STEPS: {
            "use_motion_blur": None, "shutter": None, "position": None, "steps": steps, "engine": None}
    if case == "no_samples":
        transfer.measure_shutter = lambda *a, **k: None
    exe = bridge.find_bin(None)
    import numpy as np
    desc = json.load(open(rig, encoding="utf-8"))
    transfer.measure_apply_adaptive(exe, work, sc, desc, clip, r["head"], work, allow_unknown_contacts=True)
except BaseException as e:  # noqa: BLE001 - the probe reports every failure
    res["raised"] = f"{type(e).__name__}: {e}"[:1500]
gp = os.path.join(work, "adaptive_gates.json")
if os.path.exists(gp):
    with open(gp, encoding="utf-8") as f:
        d = json.load(f)
    res["gates"] = {g["id"]: {"status": g["status"], "value": g.get("value"), "detail": g.get("detail")} for g in d["gates"]}
with open(out, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
