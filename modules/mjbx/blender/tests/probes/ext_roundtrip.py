"""Round trip through the INSTALLED extension ``bl_ext.<repo>.mjbx`` inside a normally started Blender (package D6).

    blender -b -P ext_roundtrip.py -- <rig.json> <clip.npz> <work-dir> <result.json> <resources> <repo> [--frame-start N] [--density K]

No ``--factory-startup``: the extension is enabled from the user preferences of ``$BLENDER_USER_RESOURCES``. Nothing
here puts the repository on ``sys.path``; the checks below prove the code that ran is the installed one:

* the extension package and ``mjbx._native`` are files under ``<resources>``;
* no module of the repository checkout (``mjbx_blender``) is imported;
* the backend is ``native``; ``subprocess`` is made to raise, so a run through the executable cannot happen;
* ``MJBX_BLENDER_BIN`` is not set (a named executable is an explicit, different choice: this probe measures the
  default, which is the module; what happens when the module is broken is measured by ext_broken_native.py);
* the results of ``apply_clip`` and ``export_clip`` record ``backend == native`` and the version of the module.
"""
import importlib
import json
import os
import subprocess
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
rig, clip, work, result_json, resources, repo = args[:6]
opts = dict(zip(args[6::2], args[7::2]))
frame_start, density = int(opts.get("--frame-start", 2)), int(opts.get("--density", 4))

assert "MJBX_BLENDER_BIN" not in os.environ, "MJBX_BLENDER_BIN is set: this probe measures the default backend (the module)"
assert "MJBX_BACKEND" not in os.environ


def _forbidden(*a, **k):
    raise AssertionError("a subprocess was started: the run went through the executable, not the native module")


subprocess.run = subprocess.Popen = subprocess.call = subprocess.check_output = _forbidden

pkg = f"bl_ext.{repo}.mjbx"
ext = importlib.import_module(pkg)
res = os.path.normcase(os.path.realpath(resources))


def under(p):
    return os.path.normcase(os.path.realpath(p)).startswith(res + os.sep)


assert under(ext.__file__), ("the extension package is not the installed one", ext.__file__, resources)
bridge = importlib.import_module(pkg + ".bridge")
apply_clip = importlib.import_module(pkg + ".apply_clip")
export_clip = importlib.import_module(pkg + ".export_clip")
for m in (bridge, apply_clip, export_clip):
    assert under(m.__file__), (m.__name__, m.__file__)
assert "mjbx_blender" not in sys.modules, "the repository checkout was imported"

native = bridge.native_module()
assert under(native.__file__), ("mjbx._native is not the installed one", native.__file__)
assert ext.native_version() == native.__version__ == bridge.EXPECTED_NATIVE_VERSION
exe = bridge.find_bin(None)
assert bridge.backend_name(exe) == "native", exe

os.makedirs(work, exist_ok=True)
blend = os.path.join(work, "probe.blend")
a = apply_clip.apply_clip(rig, clip, blend, bin_path=None, frame_start=frame_start)
bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False)
e1 = export_clip.export_clip(os.path.join(work, "out"), "probe", density=1, bin_path=None)
e = export_clip.export_clip(os.path.join(work, "out4"), "probe", density=density, bin_path=None)


def gates(doc):
    return {g["id"]: [g["status"], g.get("value")] for g in doc["gates"]}


for r_ in (a, e1, e):
    assert r_["backend"] == {"backend": "native", "native_version": native.__version__, "native_file": native.__file__}, r_["backend"]

out = {"blender": bpy.app.version_string, "extension_file": ext.__file__, "native_file": native.__file__,
       "native_version": native.__version__, "backend": bridge.backend_name(exe), "frame_start": frame_start,
       "density": density, "apply_transfer": gates(a["transfer"]), "export_transfer": gates(e["transfer"]), "export1_transfer": gates(e1["transfer"]),
       "export_transfer_source": gates(e["transfer_source"]), "apply_keys": a["keys"], "export_samples": e["samples"],
       "clip": e["out"], "result_backends": [a["backend"], e1["backend"], e["backend"]]}
with open(result_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print("ext_roundtrip OK", json.dumps({"backend": out["backend"], "native": out["native_file"]}))
