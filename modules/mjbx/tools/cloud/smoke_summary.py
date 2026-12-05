"""Smoke summary: compare the d1/d2/d3/d5 regress outputs with the recorded 5.3.0 results (the rule of
blender/tests/test_regress.py, ATOL 2e-3) and collect the gate documents of the apply/export runs.

usage: blender -b --factory-startup --python-exit-code 1 -P smoke_summary.py -- <blender_dir> <out_dir>
(<blender_dir> is modules/mjbx/blender; smoke.sh calls this.)
Prints one JSON document and writes <out_dir>/summary.json. Exit code 1 if any check is not as expected.
"""
import json
import math
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
H, OUT = argv[0], argv[1]  # H: modules/mjbx/blender
ATOL = 2e-3


def leaves(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(x, f"{path}/{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from leaves(x, f"{path}[{i}]")
    else:
        yield path, v


def compare(got, want):
    g, w = dict(leaves(got)), dict(leaves(want))
    bad = []
    if set(g) != set(w):
        bad.append(["keys", sorted(set(g) ^ set(w))[:10]])
    n = 0
    for k in sorted(set(g) & set(w)):
        a, b = g[k], w[k]
        n += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if not (math.isclose(a, b, abs_tol=ATOL) or (math.isnan(a) and math.isnan(b))):
                bad.append([k, a, b])
        elif a != b:
            bad.append([k, a, b])
    return {"compared": n, "total": len(w), "mismatches": bad}


def load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        return {"_error": f"{type(e).__name__}: {e}"}


def gates(p):
    d = load(p)
    if "_error" in d:
        return d
    return {g["id"]: {"status": g.get("status"), "value": g.get("value")} for g in d.get("gates", [])}


ok = True
import bpy  # noqa: E402  (this script runs inside Blender)

res = {"blender_version": bpy.app.version_string, "regress": {}, "gates": {}}
for name in ("d1_quat_flip", "d2_fcurve_handles", "d3_time_euler", "d5_armature"):
    got = load(os.path.join(OUT, name + ".json"))
    if "_error" in got:
        res["regress"][name] = got
        ok = False
        continue
    r = compare(got, load(os.path.join(H, "regress", "expected", name + ".json")))
    res["regress"][name] = r
    ok &= r["total"] > 0 and r["compared"] == r["total"] and not r["mismatches"]

GOOD = {"PASS", "WARN", "INFO", "SKIP"}
for label, path in (("dense_plan", "dense.blend.mjbx/plan_gates.json"),
                    ("dense_verify_apply", "dense.blend.mjbx/verify_apply.json"),
                    ("dense_transfer", "dense.blend.mjbx/transfer_gates.json"),
                    ("adaptive_verify_apply", "ad.blend.mjbx/verify_apply.json"),
                    ("adaptive_gates", "ad.blend.mjbx/adaptive_gates.json"),
                    ("export_finish", "export/probe.mjbx/finish_gates.json"),
                    ("export_transfer", "export/probe.mjbx/transfer_gates.json")):
    g = gates(os.path.join(OUT, path))
    res["gates"][label] = g
    if "_error" in g or not g or any(v["status"] not in GOOD for v in g.values()):
        ok = False
at = res["gates"].get("adaptive_gates", {}).get("AT01", {})
if not (at.get("status") == "PASS" and at.get("value") is not None and at["value"] <= 1.0):
    ok = False
dt = res["gates"].get("dense_transfer", {}).get("DT01", {})
if not (dt.get("status") == "PASS" and dt.get("value") is not None and dt["value"] <= 1.0):
    ok = False
res["verdict"] = "PASS" if ok else "FAIL"
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(res, f, indent=1, sort_keys=True)
print("SUMMARY " + json.dumps(res, sort_keys=True))
sys.exit(0 if ok else 1)
