# Cloud smoke check of the Blender glue

`smoke.sh` and `smoke_summary.py` run the mjbx Blender glue in script mode (`blender -b -P ...`, no extension
install) and check it against the recorded Blender 5.3.0 results. They were used on 5 Dec 2026 on a rented Linux GPU
box with Blender 5.2.4 LTS (see "Tested Blender versions" in [../../README.md](../../README.md)).

```
cargo build --release -p mjbx-blender            # the numeric half; any platform
BLENDER=<blender> MJBX_BIN=<path to mjbx-blender> sh tools/cloud/smoke.sh <fixture_dir> [out_dir]
```

- `<fixture_dir>` holds `rig.json` and `in/probe.npz`: a rig description and a clip. The repo stores no such pair;
  `blender/tests/test_d7_adaptive.py` writes a toy rig and a 600 Hz clip into its temporary directory, and the cloud
  run used that pair (480 ticks, 24 frames at 30 fps).
- Checks: regress d1/d2/d3/d5 against `blender/regress/expected/` (absolute tolerance 2e-3, as in
  `blender/tests/test_regress.py`), apply dense, apply adaptive (eps 1 mm), export at density 20, and the gate documents
  each run writes. Verdict PASS needs every regress value to match, no gate outside PASS/WARN/INFO/SKIP, and
  AT01 and DT01 at or below 1.0 mm.
- No network, no credential. The scripts were moved from a bundle layout into this folder; the run on the box used the
  bundle layout, so this copy is the same logic with new paths and was syntax-checked, not re-run end to end.
- Limit: script mode only. The installed extension is refused on Blender 5.2.x because `blender_version_min` is 5.3.0.
