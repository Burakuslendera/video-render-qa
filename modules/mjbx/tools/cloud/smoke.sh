#!/bin/sh
# Smoke check of the mjbx Blender glue in script mode (no extension install) in the Blender named by $BLENDER.
# Runs the d1/d2/d3/d5 regress scripts, apply (dense and adaptive), export, then smoke_summary.py.
# It was written for a rented Linux GPU box (Blender 5.2.4 LTS) and also runs locally.
#
# usage: BLENDER=<blender> MJBX_BIN=<built mjbx-blender> sh smoke.sh <fixture_dir> [out_dir]
#   <fixture_dir> holds rig.json and in/probe.npz (a rig description and a clip; for example the toy rig and clip
#   that blender/tests/test_d7_adaptive.py writes into its temporary directory). They are not stored in the repo.
# Nothing here uses a network or a credential. Exit code of the last line is the verdict (0 PASS, 1 FAIL).
set -u
T=$(cd "$(dirname "$0")" && pwd)
M=$(cd "$T/../../blender" && pwd)
FX=${1:?usage: smoke.sh <fixture_dir> [out_dir]}
OUT=${2:-./smoke_out}
B=${BLENDER:-blender}
BIN=${MJBX_BIN:?set MJBX_BIN to the built mjbx-blender executable}
mkdir -p "$OUT"
FL="-b --factory-startup -noaudio --python-exit-code 1"
t() { date +%s.%N 2>/dev/null || date +%s; }
echo "== blender --version"; "$B" --version 2>&1 | head -4
echo "== mjbx-blender binary"; "$BIN" --help >/dev/null 2>&1; echo "help exit=$?"
for d in d1_quat_flip d2_fcurve_handles d3_time_euler d5_armature; do
  s=$(t); "$B" $FL -P "$M/regress/$d.py" -- "$OUT/$d.json" >"$OUT/$d.log" 2>&1; rc=$?
  echo "regress $d exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; [ $rc -eq 0 ] || tail -20 "$OUT/$d.log"
done
s=$(t); "$B" $FL -P "$M/mjbx_blender/apply_clip.py" -- "$FX/rig.json" "$FX/in/probe.npz" "$OUT/dense.blend" \
  --scene-fps 30 --bin "$BIN" >"$OUT/apply_dense.log" 2>&1; rc=$?
echo "apply dense exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(applied|transfer)" "$OUT/apply_dense.log"; [ $rc -eq 0 ] || tail -40 "$OUT/apply_dense.log"
s=$(t); "$B" $FL -P "$M/mjbx_blender/apply_clip.py" -- "$FX/rig.json" "$FX/in/probe.npz" "$OUT/ad.blend" \
  --scene-fps 30 --bin "$BIN" --mode adaptive --eps-mm 1.0 --allow-unknown-contacts --motion-blur off >"$OUT/apply_adaptive.log" 2>&1; rc=$?
echo "apply adaptive exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(applied|transfer)" "$OUT/apply_adaptive.log"; [ $rc -eq 0 ] || tail -40 "$OUT/apply_adaptive.log"
s=$(t); "$B" $FL "$OUT/dense.blend" -P "$M/mjbx_blender/export_clip.py" -- "$OUT/export" probe --density 20 --bin "$BIN" >"$OUT/export.log" 2>&1; rc=$?
echo "export density20 exit=$rc t=$(awk "BEGIN{print $(t)-$s}")s"; grep -E "^(exported|transfer)" "$OUT/export.log"; [ $rc -eq 0 ] || tail -40 "$OUT/export.log"
"$B" $FL -P "$T/smoke_summary.py" -- "$M" "$OUT" >"$OUT/summary.log" 2>&1; rc=$?
grep -E "^SUMMARY|Error|Traceback" "$OUT/summary.log"; echo "summary exit=$rc"
exit $rc
