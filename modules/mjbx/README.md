# mjbx

Rust transfer plugin between MuJoCo clips and Blender (plan package family D). This directory holds
the workspace: `mjbx-core` (package D1), `mjbx-io` and the `mjbx` command line (package D2, with `mjbx check` of
package D4), `mjbx-sample` (package D3), and `mjbx-blender` together with the Blender Python bridge
`modules/mjbx/blender/mjbx_blender` (package D5, adaptive key reduction D7), and `mjbx-py`, the PyO3 wheel and the
Blender extension (package D6). Sanitizer, Miri, PyO3 and fuzz evidence is package D8. Python helpers live in
`tools/`; `fuzz/` is a separate workspace. Build and try the two commands (Rust >= 1.88; the shared toolchain
setup is under "Commands" at the end):

```
cargo build -p mjbx-cli -p mjbx-blender
target/debug/mjbx --help            # usage of the mjbx command line (prints the usage, exit 0)
target/debug/mjbx-blender --help
```

## mjbx-core

Pure numeric core: no file, network, clock or environment access, `#![forbid(unsafe_code)]`, `f64`
throughout.

| module | content |
| --- | --- |
| `quat` | w-first quaternions; `make_continuous` (= `physanim.clip.continuous_quats`), `hemisphere_fix` and `check_hemisphere` (= `physanim.reference.hemisphere_fix` and the `Reference600.validate` rule); `log`, `exp`, `slerp`, `nlerp`, `angle_to`, `yaw`; `unwrap_angles` |
| `time` | exact rational `Fps` (29.97 is 30000/1001), 600 Hz `Tick`, `frame_to_tick` with its deviation, `frame_sub_of` (= `physanim.reference.frame_sub_of`), `grid_time` |
| `clipdata` | `physanim-clip` rev 2 types (`Clip`, `ClipMeta`, `Event`, `ModelDigest`, `Matrix`, `FlagMatrix`) and `Clip::validate`; rev 1 is read as a subset |
| `blender_enum` | the Blender 5.3 keyframe enum table (identifier to value), runtime table check, input validation, read-back verification, write order |

Compatibility: quaternions are `w x y z`; the hemisphere rules are the ones in
`modules/physanim/docs/REFERENCE600.md`; clip rev 1 fields keep their names and meaning
(`modules/physanim/docs/CLIP_FORMAT.md`). The `.npz` reader and writer and the rev 2 document are
package D2.

## mjbx-io and the command line (package D2)

`mjbx-io` reads and writes `physanim-clip` rev 1 and rev 2 files (`.npz` plus a JSON sidecar) with a
hand-written, limit-checked `.npy` and `.npz` layer, a byte-deterministic writer, strict JSON, the
`gate-result/1` model, `verify`, `selftest` and the `match-rec` importer. The format is specified in
`modules/physanim/docs/CLIP_FORMAT.md` (section Rev 2). `#![forbid(unsafe_code)]`.

```
mjbx inspect  <clip.npz> [--sidecar <file>] [--no-sidecar]     content hash, arrays, sidecar keys (JSON)
mjbx verify   <clip.npz> [--sidecar <file>] [--no-sidecar] [--out <report.json>] [--overwrite]
mjbx selftest [--out <report.json>] [--overwrite]
mjbx upgrade  <in.npz> <out.npz> [--sidecar <file>] [--no-sidecar] [--overwrite]   rev 1 to rev 2
mjbx import-rec --rec <rec.npz> --label <L> (--model <model.xml> | --joints <a,b,c>) --foot-flags none
                [--events <events.json>] --out <out.npz> [--stride <k>] [--name <name>] [--overwrite]
mjbx sample   <request.json> [--out <sampled.json>] [--overwrite]       mjbx-sample: SampleRequest in, Sampled out (package D9)
```

`mjbx sample` (package D9) runs `mjbx-sample` on one request file and writes the same JSON as the `sample_json`
example. Exit 0 written, 1 the sampler refused the request (message on stderr, nothing written), 2 usage, 3 I/O, 4 internal error (a panic caught at the boundary; none is known). A panic prints one stderr line. The whole-binary test of that exit code needs a panic, so it uses the cargo feature `test-hooks` (off by default; `cargo test -p mjbx-cli --features test-hooks`, with its own `--target-dir`: the run leaves a hooked `mjbx` in `target/debug`); a build without the feature, debug or release, has no such switch (a test checks the binary). The
Python side (`physanim.ref_backend`, `PHYSANIM_REF_BACKEND=shadow`) calls it through `MJBX_BIN`, one function that the
PyO3 wheel (package D6) will replace; see `modules/physanim/docs/REF_BACKEND.md`.

Exit codes: 0 PASS or WARN, 1 rejected input or FAIL, NOTM, nothing measured, 2 usage, 3 I/O, 4 internal.
A malformed, truncated or unknown-revision input is always an error with a non-zero exit, never a partial
result. Outputs are written to a temporary file and renamed; an existing output needs `--overwrite`.

`tools/npz_interop.py` checks the Rust side against NumPy, `zipfile`, physanim and `render_qa.gates`
(run it with `python -I` in an environment that has NumPy). `tools/gen_fixtures.py` writes the committed
test fixtures with NumPy.

## mjbx-sample

R8/R9 reference sampler: sparse keys to the 600 Hz `Reference600` grid
(`modules/physanim/docs/REFERENCE600.md`). Library only (no file I/O); `sample(&SampleRequest)` returns
`Sampled` (every `Reference600` field, events, metadata) plus a `Report` of measured properties.

| part | rule |
| --- | --- |
| scalar channels (root position, hinges) | cubic Hermite per key interval; tangents `pchip` (Fritsch-Carlson 1980), `akima` (Akima 1970), `qvel` (recorded key velocities, optionally bounded by the Fritsch-Carlson region `alpha^2 + beta^2 <= 9`), `bessel` (three-point parabola, exact for quadratics; added after the measurement below) |
| root orientation | Kim-Kim-Shin 1995 cumulative cubic Bezier in the quaternion log space; half-angle control vectors `b1 = h w0 / 6`, `b3 = h w1 / 6`; analytic body angular velocity and acceleration (`meta.qacc_root_angular = "exact"`, or `"approximate"` when a strict span fixes the root rotation without source `qacc`, whose angular acceleration is then a finite difference) |
| phase knots | every contact-flag change is a knot exactly on its 600 Hz tick (value and tangent from the local piece, so the scalar curve does not change); orientation pieces are not split (KKS is not closed under subdivision) |
| strict spans | listed columns copied verbatim; the seam knot takes the span's own velocity (given, or a second-order finite difference), so the seam is C1 |
| joint range | optional clamp after interpolation, `zero_clamped` rule (velocity and acceleration exactly 0 where clamped) |

Refused with an explicit `SampleError`, never smoothed: non-finite numbers, key times that do not strictly
increase, fewer than two keys, key or span quaternions that are not unit within 1e-6 (no silent
normalisation), consecutive orientations about a half turn apart, phase events whose kind is not
`takeoff:<contact>` / `touchdown:<contact>` or that are not exactly the set of flag changes (count, column,
direction, tick; a change named twice is refused), events breaking the contract grammar or range, spans that
overlap on a column / split the quaternion / leave the grid, a grid reaching outside the keys (no
extrapolation), no contact column, malformed ranges or producer metadata. Unknown JSON keys are refused in
every request object, the matrices included (`deny_unknown_fields`): a misspelt optional field such as
`strict_span` or `joint_ranges` is an error naming the key, not a silent default. `qvel_fc_limit` has no
default: the caller decides.

`Report` fields that need something to measure are `null` (`None`) when there is nothing to measure, never
0.0: `c0_max_jump` / `c1_max_jump` when `junctions_scalar == 0`, the angular pair when
`junctions_angular == 0` (for example two keys = one piece), a span's `max_dev` when it fixes only the root
rotation and its `max_dev_quat_rad` when it does not fix it. C1 is measured on the curve before the joint-range
clamp; clamped samples get velocity 0 by the `zero_clamped` rule, which is a velocity jump by design.

Contract proof: `cargo run --release -p mjbx-sample --example sample_json -- req.json out.json`, then
`python -I modules/mjbx/tools/sample_contract_check.py out.json [--save x.ref600.npz]` builds a
`Reference600`, validates, saves, reloads bit for bit and compares the phase events with
`events_from_contact` (exit 0 / 1 / 2). The example is a test bridge; the `.npz` I/O and the CLI are D2.

Measured (package D3 report; flight-edge value = `physanim.kinks.com_accel_kink`, threshold 6 m/s^2):

| data | natural spline (today) | pchip | akima | qvel (FC) | qvel (no FC) | bessel |
| --- | --- | --- | --- | --- | --- | --- |
| keys46 r1 | 21.0 | 29.2 | 24.1 | 19.1 | 21.0 | 24.8 |
| c1_ballistic r1 | 3.06 | 28.9 | 13.5 | 20.5 | 3.06 | 3.78 |
| rf4 r2 (A02) | 44.1 | 26.9 | 28.5 | 20.1 | 44.1 | 45.9 |
| tracked sim, keys every 20th sample (truth 0.16) | 4.98 | 24.0 | 19.4 | 23.8 | 1.55 | 9.0 |

The R8 target (flight edge <= 10 m/s^2 on keys46 r1) is not met by any rule. On the first flight of keys46
r1 the authored 30 fps keys set a floor of about 12.5 m/s^2 for any cubic Hermite tangent choice (D3 audit:
second divided difference 12.48, free-tangent optimum 12.54). On the other flights the floor is below 1 m/s^2
and the measured values come from the tangent rules, not the keys. Monotone rules (pchip, akima, the FC bound) flatten flight apexes and break ballistic keys. With
recorded MuJoCo velocities and no FC bound the Hermite reconstruction is the best measured (1.55 vs 4.98).

## mjbx check (package D4)

```
mjbx check <clip.npz> [--sidecar <file>] [--no-sidecar] [--model <model.xml>] [--model-digest <digest.json>]
           [--model-digest-hash <sha256>] [--scene <scene.json>] [--com <com.npy>] [--source <rec.npz>] [--bin <x.sha8.bin>] [--bin-json <file>] [--axis-test <result.json>]
           [--allow-synthetic] [--scene-frame-start <n>] [--checks X01,X05] [--out <report.json>] [--overwrite]
```

Gates X01 to X10 as one `gate-result/1` document. A gate that cannot compare something is NOTM, never PASS;
exit 0 only for PASS or WARN. See [CHECK.md](CHECK.md). The scene document `mjbx-scene/1` has one shape, owned by
`mjbx-io` and described in [SCENE.md](SCENE.md); the Blender reader of package D5 writes it directly.

## mjbx-blender and the Blender bridge (package D5)

`mjbx-blender` is the deterministic Rust numeric half of the Blender bridge (`#![forbid(unsafe_code)]`),
paired with thin Blender 5.x Python glue in `modules/mjbx/blender/mjbx_blender/`. Every subcommand prints
a `gate-result/1` document with the same exit codes as `mjbx` (0 PASS or WARN, 1 rejected input or FAIL,
NOTM or nothing measured, 2 usage, 3 I/O, 4 internal), refuses to overwrite an input file, and writes
outputs atomically via temporary files (`--overwrite` required for existing targets).

```
mjbx-blender plan           --rig <rig.json> --clip <clip.npz> --out-dir <dir> [--scene-fps <fps>]
                            [--frame-start <n>] [--stride <k>] [--name <name>]
                            [--sidecar <file> | --no-sidecar] [--report <file>] [--overwrite]
mjbx-blender verify-apply   --plan-dir <dir> --readback-dir <dir> [--out <report.json>] [--overwrite]
mjbx-blender export-plan    --scene <scene.json> --density <k> [--rig <rig.json>] --out <samples.json>
                            [--overwrite]
mjbx-blender finish         --rig <rig.json> --raw-dir <dir> --out <clip.npz> [--name <name>]
                            [--report <file>] [--overwrite]
mjbx-blender check-transfer --blender <world.npz> --truth <truth.npz> (--stride <k> | --no-frame-slices)
                            [--out <report.json>] [--overwrite]
```

The adaptive and glTF subcommands (`plan --mode adaptive`, `check-adaptive`, `shutter-plan`, `export-gltf`,
`check-gltf`, `check-gltf-import`) are listed under package D7 below; `mjbx-blender --help` prints all of them.

The Python package `modules/mjbx/blender/mjbx_blender` contains only Blender API glue and never computes
clip math:

| module | role |
| --- | --- |
| `fcurves.py` | writes keyframes into Blender 5.x layered actions (`strip.channelbag(slot)`) in the fixed write order (`co`, interpolation, handle types, handles, `fc.update()`, readback) using runtime RNA enum values |
| `apply_clip.py` | importer: calls `mjbx-blender plan`, builds the rig, writes curves via `fcurves.py`, reads all curves back, measures the dense transfer (`DT01`-`DT03`, see below), and saves the `.blend` only if `mjbx-blender verify-apply` passes and the transfer is not FAIL or unmeasured |
| `export_clip.py` | exporter ("bake"): asks `mjbx-blender export-plan` for sample frames, evaluates poses via `frame_set(frame, subframe=...)` (supporting `--density K`), and passes raw samples to `mjbx-blender finish`; the clip is staged, measured (`DT01`-`DT03`) and only then moved to the output folder. `--density` defaults to 1 (one sample per scene frame, 30 Hz on a 30 fps scene); a 600 Hz round trip on a 30 fps scene needs `--density 20` |
| `transfer.py` | the per-run dense transfer measurement: Blender world positions of every mannequin geom and site at every clip tick, against forward kinematics of the clip computed with numpy from the rig description (independent of Blender and of MuJoCo) |
| `rig.py` | builds the MuJoCo-to-Blender armature, hinge range constraints, mannequin geoms, and site empties (`build_rig`) |
| `bridge.py` | locates `mjbx-blender` via `--bin` or `MJBX_BLENDER_BIN`, executes subcommands, and parses `gate-result/1` output |
| `scene_probe.py` | read-only scene serializer emitting plain-JSON `mjbx-scene/1` dictionaries (actions via `strip.channelbag(slot)`, bones, constraints) without making decisions |

Single-source rule (R1), enforced by a lint, not a proof (`blender/tests/r1_gate.py`, an `ast` scan run by
`test_r1_gate.py` over `modules/` and `python/`): it follows aliases, parameters, containers, `getattr` spellings and
keyframe stores, and reports what it cannot follow (`eval`/`exec`, `__import__`, `importlib`, computed `setattr`/`globals()`
writes, star imports) as findings; its docstring lists what it does not cover (objects handed in from another module,
reflection that never spells the names). Not followed yet either (follow-up): keyframe writes through `enumerate`/`zip`/
`reversed`/`list(...)[i]` over `keyframe_points`; a collection returned by a helper, built in a comprehension, passed as a
default argument or `**kwargs`; `bpy.ops.graph.paste`/`bake_keys`/`interpolation_type`, `bpy.ops.action.paste`,
`bpy.ops.pose.paste`, `FCurve.convert_to_keyframes`, `fc.modifiers.new`; `from operator import attrgetter as x`. The two
deliberate fault-injection writes in `archive_export.py` are allowlisted by path, line, exact line text and count; the four
reviewed non-Blender files by the count of each unfollowable construct. All `fcurves` creation, runtime enum lookup, and keyframe write-order logic lives
only in `modules/mjbx/blender/mjbx_blender/fcurves.py`. Likewise, `apply_clip.py`, `export_clip.py`, and
`rig.py` live only in `modules/mjbx/blender/mjbx_blender/`; the scripts under `modules/physanim/blender/`
(`apply_clip.py`, `export_clip.py`, `build_rig.py`) are thin wrappers that delegate to `mjbx_blender`.

Running the bridge tests and regressions: `bridge.py` resolves the binary strictly from `--bin` or
`MJBX_BLENDER_BIN` (no `PATH` search and no hardcoded fallback), and tests launch Blender headless via
`render_qa.blender_run` (`blender -b --factory-startup`) using `RENDER_QA_BLENDER`. Without
`RENDER_QA_BLENDER`, Blender tests skip; with Blender configured but `MJBX_BLENDER_BIN` missing, they fail.

Exit codes: a plain `blender -b <file> -P script.py` **exits 0 when the script raises** (measured on Blender 5.3: plain
run 0, with `--python-exit-code 1` it is 1, `sys.exit(3)` gives 3). Run the scripts through `blender-run`
(`render_qa.blender_run`), which passes `-b --factory-startup -noaudio --python-exit-code 1`, or give
`--python-exit-code 1` yourself; every usage line in the module docstrings does. Independently of that, the entry
points `apply_clip.py`, `export_clip.py` and `archive_export.py` end the process with exit code 1 on any failure
themselves (`bridge.exit_nonzero_on_error`), so a caller that checks only the exit code of the documented command
cannot miss a FAIL (tested: `blender/tests/test_b6_deferred.py`). `rig.py`, `decimate_bench.py` and `gltf_import_check.py`
do the same. A failure *before* the decorator exists (the file does not compile, `import bpy` fails, a package import
fails) cannot be caught by it: only `--python-exit-code 1` (or `blender-run`) turns that into a non-zero exit.

```
cargo build -p mjbx-blender
# Set MJBX_BLENDER_BIN to the built mjbx-blender binary and RENDER_QA_BLENDER to Blender 5.x:
pytest modules/mjbx/blender/tests                    # full bridge suite (including regress)
pytest modules/mjbx/blender/tests/test_regress.py    # blender/regress d1-d5 scripts vs regress/expected/*.json
```

### Dense transfer tolerance and mode policy

Measured real-data dense transfer deviation against MuJoCo forward kinematics on the 600 Hz P2 clip
(7,501 ticks, 22 objects, Blender 5.3.0):

- Half-frames: max **0.0097 mm** (`8,250/8,250` compared/total)
- All ticks: max **0.0106 mm** (`165,022/165,022` compared/total)
- On-frame: max **0.0090 mm** (`8,272/8,272` compared/total)

The likely cause is Blender `float32` keyframe and matrix storage (hypothesis; not yet isolated by a
controlled ablation). **This ~10 um residual is accepted as-is and is not to be corrected**: it is two
orders of magnitude below the 1.0 mm R4 contract and well below human visual resolution.

To keep this residual observable and catch regressions automatically, **every `apply_clip` and `export_clip` run
measures it** (`transfer.py`, then `mjbx-blender check-transfer`; the gate document is written to
`<work>/transfer_gates.json` and the line `transfer DT01=... DT02=... DT03=...` is printed). A run that cannot be
measured stops; it never passes. The gates (`DT01` all ticks, `DT02` half-frame ticks, `DT03` on-frame ticks):

- **`FAIL > 1.0 mm`** (R4 contract); `apply_clip` then does not save the `.blend`, `export_clip` does not move the
  clip to the output folder (it stays in `<work>/staged`)
- **`WARN > 0.02 mm`** (regression alarm; exit code remains 0, alarm surfaced)
- Every applicable gate carries its finite numeric value in mm (`null` when unmeasurable, never `0.0`; an
  unmeasurable gate is `NOTM`, which is never a pass).
- `DT02` is `SKIP` when no half-frame tick exists (ticks per frame is 1, or odd); `DT02` and `DT03` are `SKIP` when
  the clip rate is not a whole multiple of the scene rate (`--no-frame-slices`). `DT01` always applies. `SKIP` means
  "the slice does not exist", not "measured fine".
- Import truth is the clip clamped to the joint ranges (the import clamps and counts it in `IP03`), so `DT` measures
  the transfer and not the declared clamp.
- Dense-mode sparse keys (`apply_clip --stride k`, `k > 1`, no `--mode adaptive`) on a moving clip fail `DT01` and
  are refused: dense mode has no WARN band and its gate is every tick. The sparse mode the owner allowed on 2 December
  (every render frame within 1 mm against the 600 Hz source, no permanent WARN) is `apply_clip --mode adaptive`
  (package D7, below): it is measured against the 600 Hz source by `AT01`. A plain low-rate clip is not a preview path:
  it is measured against its own ticks, not against the 600 Hz source.
- `export_clip` is measured twice: the exported clip against Blender's world positions (`DT01`-`DT03`, as for an
  import) and against the keyed source pose, which comes from `fcurve.evaluate` at the planned frames and not from
  the same `frame_set` the exporter read (`transfer-source ...` line, `<work>/source_check/`). The second one is
  what catches a mistimed read, which the first cannot see. A channel the rig expects to be animated (root position
  and quaternion, the Euler x of every hinge) that has no F-curve, or one with no keys, stops the run and is named
  with the count (`transfer.missing_channels`); the pose bone's current value is never used as the source truth. Per
  run on the P2 clip (7,501 ticks) the cost is in the B6 measurement table below, on top of the `frame_set` sampling.
- `mjbx check` `X04` on a D5 export compares two readers of the same stored stance runs (`scene_probe` and `finish`):
  agreement is `NOTM` there (never `PASS`), a difference is a `FAIL`; X04 can report only `FAIL` or `NOTM` until a reader of
  an independent flag source exists (CHECK.md), so a whole-document `mjbx check` that includes X04 exits 1. `X03` (`model_digest`) has no producer and is `NOTM` on every clip the bridge makes.
- Every rig geom and site must be in the scene: a missing one stops the run and is named.
- A failed run leaves no output that looks current: `<out>.stale` (`.npz`, `.json`, `.blend`) holds the file of an
  earlier run.
- An export keeps the source clip's `import` block (`rec_sha256`, ...) and writes `clip_npz_sha256`, so `mjbx check`
  `X02` can measure; `mjbx import-rec` writes `clip_npz_sha256` too, and `joint_ranges` from its `--model`. Foot flags the source never measured (`import.foot_contact_flags = "none"`) are not turned into
  "no contact": the sidecar says `foot_contact_known: false`, `E05` is WARN and `scene_probe` emits no `flags`.

Notes on the numbers (P2 clip, Blender 5.3.0):

- The earlier plan line "FK space <= 1e-5 m at 600 Hz" was measured at 1.055e-5 m (5.5 percent over); the accepted
  `WARN` threshold of 0.02 mm (2e-5 m) replaces it.
- R13 "hinge export equals source within 3e-8" holds only for `|x| < 1` (half a float32 ULP is 2.98e-8 there). For
  `|x| >= 1` half a ULP is 5.96e-8; the contract is "within half a float32 ULP" (measured ratio 0.99999).
- `mjbx verify` V06 (`site_world`) is circular for a D5 export: `finish` derives `site_pos` from the same
  `site_world` row that V06 compares, so it reports about 3e-16. `DT01` is the real protection of the site position.
- `W10` (write order) is the writer's own statement, not a measurement: INFO when as expected, FAIL when different.
  The handle steps do not run for LINEAR curves.

Transfer mode policy:

- **Dense mode** (full source-rate keys) is the **pipeline default** for all verified and production
  transfers.
- **Sparse mode** (on-frame keys only; measured up to **15.19 mm** at half-frames and **23.31 mm** across
  all ticks on the same P2 clip) is **not a pipeline mode**: those numbers come from the real-data test, and
  `apply_clip` refuses sparse keys on a moving clip because `DT01` fails. Refused until the sparse-mode analysis
  (owner decision); error-bounded sparse key reduction is the opt-in adaptive mode of package D7 (below).

Export cost on the P2 clip (7,501 ticks, 22 objects, Blender 5.3.0 on Windows; package B6, issue 71 items 5 and 9;
one machine under memory pressure, so read the spread, not a single value):

| phase | cold (first call in a fresh Blender process, 3 processes) | warm (same process, repeated) |
| --- | --- | --- |
| `fcurve_pose` (`source_pose_seconds`) | 0.24, 0.26, 0.27 s (first export: 0.24, 0.25, 0.29 s) | 0.26 to 0.55 s over 5 calls |
| `frame_set` sampling of the exporter (pose and world positions) | 2.58, 2.63, 2.71 s | 2.56, 2.67 s |
| both transfer measurements (`transfer_seconds`) | 1.27, 1.33, 1.50 s | 1.22 s (4.5 to 11.5 s in two later repeats under load) |
| whole `export_clip` | 5.5 to 5.9 s | 5.6 s (16 and 43 s in two later repeats under load) |

The 2.49 s `source_pose_s` seen once in the clean-clone check is not a cold-start cost: the same call took 2.53 s
once in a third repeat of the same process while the machine was swapping, and 0.24 to 0.29 s in all three cold
processes. The cheaper variant (F-curve pose everywhere, `frame_set` on about 10 percent of the ticks) saves about
2.3 s of 5.6 s, and its pose is numerically the same as `frame_set` (F-curve forward kinematics against `frame_set`
world positions: max 0.0102 mm over all 7,501 ticks), but it is **not adopted**: a fault on one tick is seen with
probability 0.10 by every 10th tick, on 3 consecutive ticks 0.30, on 5 ticks 0.50, on 9 ticks 0.90 (full coverage:
1.0 each), and a sub-frame mistimed read measures 324.8 mm on all ticks, 179.9 mm on every 10th tick and 0.0088 mm
(not seen at all) on every 20th tick. Full `frame_set` coverage stays.

### Adaptive key reduction and the glTF preview (package D7)

Dense stays the default. `mjbx-blender plan --mode adaptive` writes an opt-in plan (`mjbx-blender-plan/2`) with a
per-channel sparse set of Bezier keys (rule R11: Schneider split with a fixed-x cubic, windowed dynamic programming,
then a global forward-kinematics check with causal knot insertion). Handles are written as `FREE` so Blender's
`fc.update()` cannot move them. Options: `--eps-mm` (default 1.0), `--alpha`, `--dp-window`, `--r-floor-m`,
`--no-dense-fallback`. The reducer targets `eps_safe = max(0.5 eps, eps - 0.025)` mm; if it does not converge the plan
falls back to dense with a `WARN` on `RD01`, or with `--no-dense-fallback` fails and writes nothing.

Adaptive mode has no permanent WARN band. On every **render frame** the forward-kinematics error is `PASS` at or
below 1 mm and `FAIL` above (`AT01`). `AT01` is `NOTM` unless the readback matches the plan: same tick count, the
stride equals the plan's ticks per frame, the scene frame range matches, and (when recorded) the scene frame of every
tick equals the plan's frame. All-tick error is `INFO` (`AT03`).

Every hit and contact tick is pinned (`AT02`). `mjbx import-rec --events <events.json>` imports the clip player's
`kontakt`, `sendeleme_bas`, `toparlandi` and `itme` (push) events (and the foot-flag edges) as pinned ticks. An event
belongs to the player in its `oyuncu` field, or, when that is missing, to the player in its id (`P1.A.itme`); ball events
(`S0`, `S1` ... ids) are not a player's. An event whose player can be read from neither is counted
(`events_unattributed`) and makes the clip's hits unknown (`AT02` NOTM). The sidecar records `events: imported|none`. `AT02` checks every event tick against the keys and is `FAIL` if one is missing, `NOTM` when
the events are unknown (the clip was imported without `--events`), and `SKIP` only when the events are known and empty.
`--allow-unknown-contacts` keeps the run going but stays honest: the hits are NOT pinned, `AT02` is `WARN`, never
`PASS` or `SKIP`.

The reducer bounds the error between ticks as well, always: `--blur-subsamples m` (CLI default 4, `apply_clip` passes 4
whatever the blur statement says) adds `m` probe points per tick interval, and a failing probe inserts a key. The plan
records the blur it assumed (`plan --blur-declared on|off`, `apply_clip` sets it from the blur statement) and the clip it
was made from (`report.identity`: sha256 of the clip and its sidecar); `check-adaptive --clip` refuses a clip or sidecar
that is not that one. `MB01` is `NOTM` when the scene has blur but the plan declared none or was reduced with
`--blur-subsamples 0`; with blur off it is `SKIP`, and the reason says it is the caller's statement. With motion blur on, `MB01`
measures the error at the shutter samples; it needs one sample every half tick at least (`min_shutter_steps`), so
fewer samples is `NOTM`. The blur state of the render scene is stated explicitly (`apply_clip --motion-blur off|on
--motion-blur-shutter S --motion-blur-position P`); the adaptive mode no longer reads it from the factory scene and an
unknown state is `NOTM`. A `NaN` in a readback is `FAIL`/`NOTM` (`non_finite_readback`), never `PASS`, in dense mode
too. Not measured is never a pass.

| Command | What it does |
| --- | --- |
| `mjbx-blender plan --mode adaptive` | reduce, write the v2 plan and the `RD01`-`RD03` gates |
| `mjbx-blender verify-apply` | routes on the plan schema; adaptive plans add `W11`-`W13` |
| `mjbx-blender check-adaptive` | `AT01`-`AT03`, `MB01` from a Blender readback (`--clip`, `--sidecar` for the events) |
| `mjbx-blender shutter-plan` | the shutter sample times (`SP02`) |
| `mjbx-blender export-gltf` | a `.glb` with LINEAR samplers at render frames (`GT01`-`GT03`) |
| `mjbx-blender check-gltf` | re-read a `.glb` with an independent reader (`GT01`, `GT02`) |
| `mjbx-blender check-gltf-import` | compare Blender's own glTF importer with the expected poses (`GT04`) |

`apply_clip --mode adaptive` runs the whole chain in Blender. The glTF round trip tolerance is 1e-5 m. Known limits:
only positions are measured (not geom orientation); the blur reference between ticks is the dense clip interpolated
linearly (a design choice); the glTF preview needs a whole number of ticks per render frame; the lever-arm floor
(0.0448 m) is tuned on the P2 rig. Blender's `Decimate` is compared in `blender/mjbx_blender/decimate_bench.py`.

### The wheel and the Blender 5.3 extension (package D6)

`crates/mjbx-py` builds `mjbx._native`, a PyO3 `abi3` extension module (`cp311-abi3`: one wheel for every CPython
3.11 or newer; Blender 5.3 embeds 3.13). It has no NumPy dependency and no logic of its own: `blender_run(args)`
calls `mjbx_blender::cli::run`, the one implementation of the `mjbx-blender` command line (the executable calls the
same function), and `sample_json(request)` calls `mjbx_sample::sample`. An error is an exception of the `MjbxError`
family, a panic is `InternalError`, the GIL is released while Rust computes. The crate is the only one that does not
inherit `unsafe_code = "forbid"` (the PyO3 macros expand to unsafe code): it denies it and allows it on one module.

`bridge.find_bin()` chooses the backend: a named executable (`--bin`, `$MJBX_BLENDER_BIN`) runs as before; with none
named the module is required, and a missing or foreign-version module is a `BridgeError`. Neither is a fallback of the
other; `$MJBX_BACKEND=native|cli` makes the choice strict. A named executable is an explicit choice and wins even when
the module is broken, so the result of `apply_clip` and `export_clip` has a `backend` record: `native` with the module
version and file, or `cli` with the path and the sha256 of the executable that ran. A reader of a result can tell which
one it was.

```
maturin build --release                                    # cp311-abi3-win_amd64 (or the platform you are on)
maturin build --release --zig --compatibility manylinux_2_28   # Linux wheel that runs on glibc >= 2.28
python -I tools/build_extension.py --wheels <dir> --out <dir> --blender <blender 5.3>
blender --command extension install-file -r user_default -e <dir>/mjbx-<version>-<platform>.zip
```

`build_extension.py` stages `blender/mjbx_blender` with the wheels, lets Blender write one zip per platform
(`--split-platforms`) and reads each zip back: one wheel whose content is checked, not its name (a zip; the `Tag:` lines of its `WHEEL`;
one native member that is a PE of machine AMD64 for `win_amd64`, or an x86-64 ELF for a manylinux tag of glibc 2.28 or
older that links only libraries of the manylinux list), the manifest fields, no tests or caches.
Wheels and zips are build products and stay out of the repository. In the extension the glue is imported as
`bl_ext.<repo>.mjbx` with relative imports; run as a script (`blender -P apply_clip.py`) the modules still import
`mjbx_blender` from the checkout. For a Python without Blender: `pip install bpy mjbx-<version>-<tag>.whl`, put
`modules/mjbx/blender` on `sys.path` and import `mjbx_blender.apply_clip` / `export_clip`.

Tests: `blender/tests/test_extension_d6.py` (set `MJBX_D6_WHEEL_DIR`, `MJBX_BLENDER_BIN`, `RENDER_QA_BLENDER`,
`MJBX_BPY_PYTHON`; `MJBX_D6_REQUIRED=1` turns every skip into a failure). A Blender test uses a temporary
`BLENDER_USER_RESOURCES` and a normal start (not `--factory-startup`, which loads no extensions).
Known: `apply_clip` calls `read_factory_settings`, which resets the preferences of the running Blender and so
disables the extension in that session; the loaded modules keep working and the next start installs the wheel again.
The profile guard (`tools/profile-guard.ps1`, Windows) judges `blender-prefs` and `miri-cache`; a change in `~/.cargo`
or `~/.rustup` is reported and not judged. Where the guard does not run (Linux, or the mutant switch) the measurement
records `NOTM`; the switch is refused when `MJBX_D6_REQUIRED=1`. Not tested: that `blender_run` releases the GIL
(follow-up).

### Why not `mcp-for-blender` as a server

The bridge runs a deterministic Rust CLI (`mjbx-blender`) plus thin headless Blender Python glue. It does not run
`mcp-for-blender` as a server, for three reasons:

1. **Security.** The `mcp-for-blender` server opens a socket without authentication and executes arbitrary Python
   sent to it. Anything that can reach the port runs code as the user. A batch pipeline that touches clips and
   `.blend` files must not hold such a door open.
2. **It does not start headless.** The server add-on does not start under `blender -b` (per the F4g web survey, its `addon.py` returns early
   when `bpy.app.background` is true; not checked against the code), and every bridge run is `blender -b --factory-startup`.
3. **Replacement.** Scene inspection is done by `scene_probe.py`, which is read-only, has no socket, runs inside the
   same headless Blender run and prints plain JSON.

No code from `mcp-for-blender` is imported. Its other pieces (scene info, viewport screenshot, asset download,
code execution) were checked against real needs in package F4g-2: none matched (scene info is `scene_probe.py`; the others
need a GUI, a network or arbitrary code). If a piece is ever taken, the permanent rules in
[docs/EXTERNAL_CODE.md](../../docs/EXTERNAL_CODE.md) apply (no socket or server, no code execution, `blender -b` only,
licence + source + version in `docs/external_code.json`, own tests and mutation tests, optimisation only when measured,
asset download off); `tools/external_code_guard.py` enforces them (`python -I modules/mjbx/tools/external_code_guard.py`).

Also, numeric planning, clamping, quaternion continuity and export finishing stay in deterministic, limit-checked
Rust (`f64`, `#![forbid(unsafe_code)]`) rather than ad-hoc RPC calls, and the single-source F-curve write order
(`fcurves.py`) with exact float32 readback gates (`mjbx-blender verify-apply`) enforces write fidelity before a
`.blend` is saved.

### Sanitizers, Miri, the PyO3 boundary and fuzzing (package D8)

Evidence is separate from the verdict. The runners record raw facts (`d8-evidence/1`) and decide nothing; every
verdict is made by `tools/d8_gate_report.py`, which merges them into one `gate-result/1` document (gates `QA01` to
`QA08`, see `docs/GATE_RESULT.md`). A missing input, a runtime that is not installed, a selfcheck that did not run or
a tool that did not see its deliberate bug is `NOTM` (exit 1), never `PASS`.

| Gate | What | Runner |
|---|---|---|
| QA01/QA02 | AddressSanitizer on Windows MSVC (nightly): selfcheck of heap, stack and use-after-free, then the workspace | `tools/d8_san.py asan-win` |
| QA03 | AddressSanitizer + LeakSanitizer on Linux: the same classes plus a leak | `tools/d8_san.py asan-linux` |
| QA04 | Valgrind memcheck on Linux: heap, use-after-free and a definite leak, then the workspace | `tools/d8_san.py valgrind` |
| QA05 | Miri on `mjbx-core` only (pure Rust; a crate with a `links` key or a `-sys` dependency is refused), with a test-count floor | `tools/d8_san.py miri` |
| QA06 | PyO3 boundary: 100 000 calls per call shape (success and error paths) grow the private memory by at most 1 MiB (a Theil-Sen slope, not a two-point difference) and change no reference count | `tools/pyo3_rss_gate.py` |
| QA07 | libFuzzer, 10 minutes per target, 0 crashes, ooms and timeouts; a planted-bug target proves the harness catches a crash | `fuzz/run_fuzz.py` |
| QA08 | roll-up of QA01 to QA07 | `tools/d8_gate_report.py` |

```
# Windows: ASan and Miri (devTools env first); the profile guard judges the user profile before and after
python -I tools/d8_san.py asan-win --out <ev>/asan-win
python -I tools/d8_san.py miri     --out <ev>/miri
# PyO3: build the wheel (maturin, see package D6), stamp it with the commit, unpack it, point the gate at both
python -I tools/d8_prov.py stamp-wheel --wheel <whl>
python -I tools/pyo3_rss_gate.py --module-dir <unpacked wheel> --wheel <whl> --out <ev>/pyo3.json
# Linux (the agent-owned VM; the shared rules are below). The copy has no .git: d8_prov.py describes the committed
# tree before the copy (`write-source`) and the runners on the VM re-hash every file against it.
python3 -I tools/d8_san.py asan-linux --out <ev>/asan-linux
python3 -I tools/d8_san.py valgrind   --out <ev>/valgrind
python3 fuzz/run_fuzz.py --out <ev>/fuzz --seconds 600 --corpus <seeds> --dict fuzz/dictionaries/edge_numbers.dict
# the verdict (--expect-head defaults to HEAD of the checkout; the evidence must have been produced at that commit)
python -I tools/d8_gate_report.py --out gate.json --asan-win <ev>/asan-win --asan-linux <ev>/asan-linux     --valgrind <ev>/valgrind --miri <ev>/miri --pyo3 <ev>/pyo3.json --fuzz <ev>/fuzz
```

Linux runs need a CPU that valgrind can use: start the VM with `-cpu host` (on a generic virtual CPU valgrind can
stop with SIGILL; this was not reproduced here, the VM runs fine, and `d8_san.py` records that as a failed preflight, i.e. `NOTM`). On Arch the glibc and
`glibc-debug` packages must be the same version, or valgrind refuses to start (memcmp redirection). The fuzz
workspace (`fuzz/`) has its own `Cargo.lock` and `unsafe_code = "forbid"`; the targets are built by `cargo fuzz` with
debug assertions and overflow checks on. `fuzz/examples/seed_gen.rs` and `fuzz/seed_corpus.py` write the seed corpus
from the real writers and the repository fixtures; `fuzz/examples/probe_overflow.rs` is the hand probe of the
overflow and recursion candidates (see `crates/mjbx-io/tests/check_d8_hardening.rs` for what it found).

Evidence is bound to what it measured. Every record carries the git head, the tree id of `modules/mjbx`, a dirty flag and
a `verified` flag for a copy without `.git`; the check kind and platform; the tool versions; the exact argv and the
relevant environment (`RUSTFLAGS`, the cargo runner, `ASAN_OPTIONS`, `MIRIFLAGS`) of every step; and the sha256 of every
log. A PyO3 record also carries the sha256 of the wheel and of the head it was built from. `d8_gate_report.py` makes the
gates NOTM for: another head or tree, a dirty or unverified tree, another platform or check kind, a command of the wrong
shape (no `--workspace`, another crate under Miri, no `-dict`, `-timeout=0`, `-max_total_time` below 600, no sanitizer
flag), a log that changed or lies outside its directory, and a wheel that is not the stamped one. A change to any file of
`modules/mjbx` (this README included) changes the tree id, so the evidence must be collected again at the final commit.
The Rust tests also include fixtures of `modules/physanim` and `modules/motion_archive`; the dirty flag and the
`.d8_source.json` file list cover those two directories as well (their tree ids are not part of the recorded tree id).
The evidence is not signed: it guards against accidents (a stale copy, another commit, a wrong command), not against
someone who edits the record and its log hashes consistently.

How QA06 decides (the same rule is in `pyo3_rss_gate.py` and `d8_gate_report.py`): every shape runs in 3 separate
interpreters; each run records the resident set and the private bytes at 21 points (after the warm-up and after each 5 000
calls, each time after `gc.collect()`). The report takes the Theil-Sen slope (the median of all pair slopes) of the private
bytes over the whole run (limit: 1 MiB per 100 000 calls, 10.49 B/call) and over its second half (limit 5.24 B/call, the
plan's 256 KiB per 50 000 calls); a run is "over" when either slope is. A shape FAILs only when all 3 runs are over (the
repetition rule of CPython's `regrtest -R`); 1 or 2 runs over is NOT MEASURED, never PASS. The resident set is recorded
for information only: the working set is trimmed under memory pressure. The two-point deltas (`rss_delta`,
`private_delta`, second-half deltas) stay in the record for information. Four harness selfchecks run 3 times each and are
required: a leak of 16 B/call (`malloc` without `free`; the allocator's chunk makes it about 35 B/call) and a leak of
exactly 12 B/call (one more page committed each time the calls have used the pages taken; both must FAIL in all 3 runs), a leaked
reference (the count must change), and a noise shape that takes and returns 1 MiB on every call and holds 900 KiB for
13 000 calls at a time (the memory jumps between two levels, as the allocator does for the 221 KB result of
`sample_json.ok_large`; it must PASS, or the gate is NOT MEASURED because it false-alarms). A level shift in the middle
of the second half of one run is read as a slope by an 11-point Theil-Sen, so such a run counts as over; this is what the
3 repetitions are for.

Limits that are known and recorded, not hidden: 1 MiB over 100 000 calls is about 10 bytes per call, so a smaller
leak is not detectable by the PyO3 gate (its selfchecks inject a leak of about 35 B/call and one of exactly 12 B/call; the
measured slopes are in the evidence); the `InternalError` path of
`sample_json` has no shape of its own (no request panics the sampler today; `_selftest_panic` builds the same exception
class); Valgrind does not follow child processes (`--trace-children` is off: the 32 summarised processes are test
executables and the CLI tests' own children run outside memcheck, recorded as `valgrind_trace_children: false`); the fuzz
selfcheck has a 300 s limit and found its planted bug after about 113 s; libFuzzer found none of the
overflow and recursion bugs of the probe within minutes, so a clean fuzz run is evidence about the reached code, not a
proof.

## Commands

Toolchain only through the shared Rust devTools environment script (`env.ps1` for PowerShell, `env.sh`
for Git Bash). It sets `RUSTUP_HOME`, `CARGO_HOME`, `MIRI_SYSROOT`, `BLENDER_USER_RESOURCES` and
`CARGO_TARGET_DIR_BASE`, so nothing is written to the user profile. Build into a directory under
`CARGO_TARGET_DIR_BASE`:

```
. <devTools>\rust\env.ps1
$env:CARGO_TARGET_DIR = "$env:CARGO_TARGET_DIR_BASE\mjbx-core"
cargo test
cargo nextest run
cargo miri test            # first run builds the sysroot into MIRI_SYSROOT (about 5 minutes)
tools\asan-test.ps1        # AddressSanitizer, Windows MSVC nightly
tools\asan-test.ps1 -SelfCheck   # proves the runner reports a heap and a stack overflow
tools\profile-guard.ps1 -Save before.txt ; ... ; tools\profile-guard.ps1 -Check before.txt
```

Golden vectors: `python modules/mjbx/tools/gen_golden.py` rewrites
`crates/mjbx-core/tests/golden/*.json` from the physanim Python code. Sign-only operations must match
exactly, numeric ones to 1e-12. Do not regenerate without a reason; the files are committed.

Miri runs the same tests with smaller loops and the `_small` golden file (`cfg!(miri)`).
