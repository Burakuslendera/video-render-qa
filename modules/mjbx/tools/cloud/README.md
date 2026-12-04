# Cloud smoke check of the Blender glue

`smoke.sh`, `smoke_summary.py` and `gen_fixture.py` run the mjbx Blender glue in script mode (`blender -b -P ...`, no
extension install) and check it against the recorded Blender 5.3.0 results. The same logic was used on 5 Dec 2026 on a
rented Linux GPU box with Blender 5.2.4 LTS (see "Tested Blender versions" in [../../README.md](../../README.md)).

```
cargo build --release -p mjbx-blender                       # the numeric half; any platform
python -I tools/cloud/gen_fixture.py <fixture_dir>          # needs the dev venv (MuJoCo, numpy)
BLENDER=<blender> MJBX_BIN=<path to mjbx-blender> sh tools/cloud/smoke.sh <fixture_dir> <fresh_out_dir>
```

- `gen_fixture.py` writes `rig.json` and `in/probe.npz`: the toy rig and the 600 Hz clip of
  `blender/tests/test_d7_adaptive.py` (480 ticks, 24 frames at 30 fps). No private data.
- Checks: regress d1/d2/d3/d5 against `blender/regress/expected/` (absolute tolerance 2e-3, as in
  `blender/tests/test_regress.py`), apply dense, apply adaptive (eps 1 mm), export at density 20, and the gate documents
  each run writes. Verdict PASS needs every regress value to match, no gate outside PASS/WARN/INFO/SKIP, no empty gate
  document, and AT01 and DT01 at or below 1.0 mm. `summary.json` records the Blender version.
- Exit codes: 0 PASS; 1 FAIL (a `FAIL smoke:` line names the failed steps; any step with a non-zero exit fails the
  run); 2 setup error. The out dir must not exist or must be empty: the summary reads files the steps wrote, so a reused
  directory could show an earlier PASS. Run again into a new directory.
- No network, no credential.
- Checked 5 Dec 2026 on local Blender 5.3.0 with a fresh fixture: PASS, and the summary equals the recorded local
  baseline. Not re-run on 5.2.4 in this layout (the cloud run used the bundle-layout ancestor).
- Limit: script mode only. The installed extension is expected to be refused on Blender 5.2.x because
  `blender_version_min` is 5.3.0 (not tried).
