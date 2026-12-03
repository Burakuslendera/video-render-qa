"""The installed extension whose compiled module is broken or gone (package D6, audit round 1).

    blender -b -P ext_broken_native.py -- <rig.json> <clip.npz> <work-dir> <result.json> <resources> <repo> <exe> <kind>

``<kind>`` is ``corrupt`` (the compiled file inside the wheel of the install is overwritten with garbage of the same length) or ``delete`` (it is not in the wheel). The test that
launches this probe has already damaged the module in ``<resources>`` (a copy of the profile of the other tests) and
starts Blender with ``MJBX_BLENDER_BIN`` and ``MJBX_BACKEND`` unset. ``<exe>`` is a working ``mjbx-blender``; it is
passed as an argument and put in the environment only where a scenario says so. Nothing here asserts that the
variable is unset at start: the point is what the bridge does with each environment.

Scenario A (no executable named): ``native_module``, ``find_bin`` and ``apply_clip`` raise ``BridgeError``, and no
subprocess is started (the process functions raise ``AssertionError`` here, which is not a ``BridgeError``).
Scenario B (``MJBX_BLENDER_BIN`` names the executable): the executable is the explicit choice of the user, it runs,
and the result of ``apply_clip`` records ``backend == cli`` with the path and the sha256 of the file that ran.
Scenario C (``MJBX_BACKEND=native`` and the executable named): ``BridgeError``, the named executable is ignored.
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys

import bpy  # noqa: F401  (apply_clip needs it)

args = sys.argv[sys.argv.index("--") + 1:]
rig, clip, work, result_json, resources, repo, exe, kind = args[:8]
assert kind in ("corrupt", "delete"), kind
for var in ("MJBX_BLENDER_BIN", "MJBX_BACKEND"):
    os.environ.pop(var, None)

pkg = f"bl_ext.{repo}.mjbx"
ext = importlib.import_module(pkg)
res = os.path.normcase(os.path.realpath(resources))
assert os.path.normcase(os.path.realpath(ext.__file__)).startswith(res + os.sep), ext.__file__
bridge = importlib.import_module(pkg + ".bridge")
apply_clip = importlib.import_module(pkg + ".apply_clip")
assert "mjbx_blender" not in sys.modules, "the repository checkout was imported"

real = (subprocess.run, subprocess.Popen, subprocess.call, subprocess.check_output)


def _forbidden(*a, **k):
    raise AssertionError("a subprocess was started")


def forbid():
    subprocess.run = subprocess.Popen = subprocess.call = subprocess.check_output = _forbidden


def allow():
    subprocess.run, subprocess.Popen, subprocess.call, subprocess.check_output = real


out = {"kind": kind}
os.makedirs(work, exist_ok=True)

# A: nothing named
forbid()
try:
    try:
        bridge.native_module()
    except bridge.BridgeError as e:
        out["native_module_error"] = str(e)[:300]
    else:
        raise AssertionError("native_module() worked although the module is " + kind)
    try:
        bridge.find_bin(None)
    except bridge.BridgeError as e:
        out["find_bin_error"] = str(e)[:300]
    else:
        raise AssertionError("find_bin(None) returned a backend although the module is " + kind)
    try:
        apply_clip.apply_clip(rig, clip, os.path.join(work, "a.blend"), bin_path=None, frame_start=2)
    except bridge.BridgeError as e:
        out["apply_clip_error"] = str(e)[:300]
    else:
        raise AssertionError("apply_clip ran although the module is " + kind)
    assert not os.path.exists(os.path.join(work, "a.blend"))
    try:
        ext.register()
    except bridge.BridgeError:
        out["register_error"] = True
    else:
        raise AssertionError("register() accepted a broken module")
finally:
    allow()

# C: strict native, executable named
os.environ["MJBX_BLENDER_BIN"] = exe
os.environ["MJBX_BACKEND"] = "native"
try:
    bridge.find_bin(None)
except bridge.BridgeError as e:
    out["strict_native_error"] = str(e)[:300]
else:
    raise AssertionError("MJBX_BACKEND=native returned a backend although the module is " + kind)
del os.environ["MJBX_BACKEND"]

# B: the executable is named: the explicit choice runs, and the result says so
sha = hashlib.sha256(open(exe, "rb").read()).hexdigest()
chosen = bridge.find_bin(None)
assert bridge.backend_name(chosen) == "cli" and str(chosen) == exe
a = apply_clip.apply_clip(rig, clip, os.path.join(work, "b.blend"), bin_path=None, frame_start=2)
rec = a["backend"]
assert rec["backend"] == "cli" and rec["exe"] == exe and rec["exe_sha256"] == sha, rec
out["named_exe_record"] = rec

with open(result_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print("ext_broken_native OK", json.dumps({"kind": kind}))
