"""Round trip through ``import bpy`` (the PyPI module) and the wheel, with no Blender executable (package D6).

    python -I bpy_roundtrip.py <glue-parent-dir> <rig.json> <clip.npz> <work-dir> <result.json>

The glue (``mjbx_blender``) is on the path from ``<glue-parent-dir>``; the numeric half is the installed wheel
``mjbx._native``. Same proofs as ext_roundtrip.py: native backend, no subprocess, the module is a file of the
interpreter's own site-packages.
"""
import json
import os
import subprocess
import sys

glue, rig, clip, work, result_json = sys.argv[1:6]
assert "MJBX_BLENDER_BIN" not in os.environ and "MJBX_BACKEND" not in os.environ
sys.path.insert(0, glue)

import bpy  # noqa: E402


def _forbidden(*a, **k):
    raise AssertionError("a subprocess was started: the run went through the executable, not the native module")


subprocess.run = subprocess.Popen = subprocess.call = subprocess.check_output = _forbidden

from mjbx_blender import apply_clip, bridge, export_clip  # noqa: E402

native = bridge.native_module()
site = os.path.normcase(os.path.realpath(os.path.join(sys.prefix, "Lib" if os.name == "nt" else "lib")))
nf = os.path.normcase(os.path.realpath(native.__file__))
assert nf.startswith(site) and "site-packages" in nf, ("mjbx._native is not the installed wheel", native.__file__)
assert bridge.backend_name(bridge.find_bin(None)) == "native"
os.makedirs(work, exist_ok=True)
blend = os.path.join(work, "probe.blend")
a = apply_clip.apply_clip(rig, clip, blend, bin_path=None, frame_start=2)
bpy.ops.wm.open_mainfile(filepath=blend)
e1 = export_clip.export_clip(os.path.join(work, "out"), "probe", density=1, bin_path=None)
e = export_clip.export_clip(os.path.join(work, "out4"), "probe", density=4, bin_path=None)


def gates(doc):
    return {g["id"]: [g["status"], g.get("value")] for g in doc["gates"]}


for r_ in (a, e1, e):
    assert r_["backend"] == {"backend": "native", "native_version": native.__version__, "native_file": native.__file__}, r_["backend"]

out = {"bpy": bpy.app.version_string, "python": sys.version.split()[0], "backend": a["backend"]["backend"], "frame_start": 2, "density": 4,
       "native_version": native.__version__, "native_file_kind": os.path.basename(nf),
       "apply_transfer": gates(a["transfer"]), "export_transfer": gates(e["transfer"]), "export1_transfer": gates(e1["transfer"]),
       "export_transfer_source": gates(e["transfer_source"]), "export_samples": e["samples"], "apply_keys": a["keys"], "clip": e["out"]}
with open(result_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print("bpy_roundtrip OK", json.dumps({"native": nf}))
