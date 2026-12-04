#!/bin/sh
# Smoke check of the mjbx Blender glue in script mode (no extension install) in the Blender named by $BLENDER.
# Runs the d1/d2/d3/d5 regress scripts, apply (dense and adaptive), export, then smoke_summary.py.
# It was written for a rented Linux GPU box (Blender 5.2.4 LTS) and also runs locally.
#
# usage: BLENDER=<blender> MJBX_BIN=<built mjbx-blender> sh smoke.sh <fixture_dir> [out_dir]
#   <fixture_dir> holds rig.json and in/probe.npz (make them with gen_fixture.py in this folder).
#   <out_dir> must not exist or must be empty (default ./smoke_out): a used directory is refused, because the summary
#   reads the files the steps wrote and stale files from an earlier run could otherwise turn a failed run into PASS.
# Exit code: 0 only if every step exited 0 and the summary verdict is PASS; otherwise 1 (a FAIL line is printed).
# 2 is a usage or setup error. Nothing here uses a network or a credential.
set -u
T=$(cd "$(dirname "$0")" && pwd)
M=$(cd "$T/../../blender" && pwd)
FX=${1:?usage: smoke.sh <fixture_dir> [out_dir]}
OUT=${2:-./smoke_out}
B=${BLENDER:-blender}
BIN=${MJBX_BIN:?set MJBX_BIN to the built mjbx-blender executable}
if [ -e "$OUT" ] && { [ ! -d "$OUT" ] || [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; }; then
  echo "FAIL smoke: out dir '$OUT' exists and is not empty; use a fresh directory"; exit 2
fi
[ -f "$FX/rig.json" ] && [ -f "$FX/in/probe.npz" ] || { echo "FAIL smoke: fixture dir '$FX' lacks rig.json or in/probe.npz"; exit 2; }
[ -x "$BIN" ] || { echo "FAIL smoke: MJBX_BIN '$BIN' is not an executable file"; exit 2; }
mkdir -p "$OUT" || { echo "FAIL smoke: cannot create '$OUT'"; exit 2; }
FL="-b --factory-startup -noaudio --python-exit-code 1"
FAILS=""
t() { date +%s.%N 2>/dev/null || date +%s; }
bad() { FAILS="$FAILS $1"; }
echo "== blender --version"; "$B" --version 2>&1 | head -4
echo "== mjbx-blender binary"; "$BIN" --help >/dev/null 2>&1; rc=$?; echo "help exit=$rc"; [ $rc -eq 0 ] || bad help
for d in d1_quat_flip d2_fcurve_handles d3_time_euler d5_armature; do
  s=$(t); "$B" $FL -P "$M/regress/$d.py" -- "$OUT/$d.json" >"$OUT/$d.log" 2>&1; rc=$?
  echo "regress $d exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; [ $rc -eq 0 ] || { tail -20 "$OUT/$d.log"; bad "regress_$d"; }
done
s=$(t); "$B" $FL -P "$M/mjbx_blender/apply_clip.py" -- "$FX/rig.json" "$FX/in/probe.npz" "$OUT/dense.blend" \
  --scene-fps 30 --bin "$BIN" >"$OUT/apply_dense.log" 2>&1; rc=$?
echo "apply dense exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(applied|transfer)" "$OUT/apply_dense.log"; [ $rc -eq 0 ] || { tail -40 "$OUT/apply_dense.log"; bad apply_dense; }
s=$(t); "$B" $FL -P "$M/mjbx_blender/apply_clip.py" -- "$FX/rig.json" "$FX/in/probe.npz" "$OUT/ad.blend" \
  --scene-fps 30 --bin "$BIN" --mode adaptive --eps-mm 1.0 --allow-unknown-contacts --motion-blur off >"$OUT/apply_adaptive.log" 2>&1; rc=$?
echo "apply adaptive exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(applied|transfer)" "$OUT/apply_adaptive.log"; [ $rc -eq 0 ] || { tail -40 "$OUT/apply_adaptive.log"; bad apply_adaptive; }
s=$(t); "$B" $FL "$OUT/dense.blend" -P "$M/mjbx_blender/export_clip.py" -- "$OUT/export" probe --density 20 --bin "$BIN" >"$OUT/export.log" 2>&1; rc=$?
echo "export density20 exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(exported|transfer)" "$OUT/export.log"; [ $rc -eq 0 ] || { tail -40 "$OUT/export.log"; bad export; }
"$B" $FL -P "$T/smoke_summary.py" -- "$M" "$OUT" >"$OUT/summary.log" 2>&1; src=$?
grep -E "^SUMMARY|Error|Traceback" "$OUT/summary.log"; echo "summary exit=$src"; [ $src -eq 0 ] || bad summary
if [ -n "$FAILS" ]; then echo "FAIL smoke: failed steps:$FAILS"; exit 1; fi
echo "PASS smoke: all steps exited 0 and the summary verdict is PASS"
exit 0
