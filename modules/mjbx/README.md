# mjbx

Rust transfer plugin between MuJoCo clips and Blender (plan package family D). This directory holds
the workspace: `mjbx-core` (package D1), `mjbx-io` and the `mjbx` command line (package D2), and
`mjbx-sample` (package D3).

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
                --out <out.npz> [--stride <k>] [--name <name>] [--overwrite]
```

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
mjbx check <clip.npz> [--sidecar <file>] [--model <model.xml>] [--model-digest <digest.json>] [--scene <scene.json>]
           [--com <com.npy>] [--source <rec.npz>] [--bin <x.sha8.bin>] [--bin-json <file>] [--axis-test <result.json>]
           [--allow-synthetic] [--checks X01,X05] [--out <report.json>] [--overwrite]
```

Gates X01 to X10 as one `gate-result/1` document. A gate that cannot compare something is NOTM, never PASS;
exit 0 only for PASS or WARN. See [CHECK.md](CHECK.md). The scene document `mjbx-scene/1` has one shape, owned by
`mjbx-io` and described in [SCENE.md](SCENE.md); the Blender reader of package D5 writes it directly.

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
