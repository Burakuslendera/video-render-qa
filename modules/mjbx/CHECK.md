# mjbx check (package D4)

`mjbx check` runs the gates X01 to X10 on a clip, its rig and its scene and writes one `gate-result/1`
document (`docs/GATE_RESULT.md`). It reads the files; it never rewrites them.

```
mjbx check <clip.npz> [--sidecar <file>] [--no-sidecar] [--model <model.xml>]
           [--model-digest <digest.json>] [--model-digest-hash <sha256>] [--scene <scene.json>]
           [--com <com.npy>] [--source <rec.npz>] [--bin <x.sha8.bin>] [--bin-json <file>]
           [--axis-test <result.json>] [--allow-synthetic] [--scene-frame-start <n>] [--checks X01,X05,...]
           [--out <report.json>] [--overwrite]
```

## The rule behind it: unmeasurable never passes

* Every gate keeps a ledger: how many units it was asked to cover (`total`) and how many it compared
  (`compared`). It is written into the gate as `detail.coverage`.
* A gate that could not compare something (the input is not given, the field is absent) records a
  gap. A gap makes the gate NOTM, with the reason in `detail.not_measured`. It is never PASS.
* Status of a gate: FAIL if anything failed, else NOTM if there is a gap, else SKIP if there was nothing
  to compare (0 of 0), else WARN if something is worth a look, else PASS.
* The document verdict is derived in one place (`GateDoc::overall`). Before the document is built, an
  invariant checks that every PASS or WARN gate compared its whole extent (and had one), that a SKIP gate
  has 0 of 0, that `compared <= total`, and that the requested gates appear exactly once, in order. A
  violation is an internal error (exit 4), never a verdict.
* Exit 0 only for PASS or WARN. NOTM, SKIP-only and FAIL documents exit 1.
* Malformed or unsupported input is an error (exit 1; exit 2 for command line usage). Unknown JSON keys
  and unknown options are errors. An output may never be one of the inputs.

## Gates

| id | what it compares | needs besides the clip |
|----|------------------|------------------------|
| X01 | sidecar `joints[].range_rad` and/or `joint_ranges[]` (what the Blender exporter writes; both present must agree) equals the rig range, 1e-6 rad | `--model` or `--scene`; a producer that writes one of the two range forms (see below) |
| X02 | `clip_npz_sha256` equals sha256 of the `.npz`; `source_sha256` (or `import.rec_sha256`, which `import-rec` writes) equals sha256 of `--source`; both present must agree | `--source` for the second part |
| X03 | clip `model_digest.hash` equals the given digest hash; the clip's digest JSON hashes to its hash; with two full digests a hash difference is judged by tolerance (1e-12 + 1e-9 relative, quaternions sign-aware) and is a WARN when within it | `--model-digest` or `--model-digest-hash` |
| X04 | scene frame count equals `(n - 1) / scene_density + 1` for a clip of `n` frames (rule below), starts at `scene_frame_start` (the sidecar key, or `--scene-frame-start <n>` for a sim clip applied to Blender, whose apply-time start is in no file; neither: NOTM; both must agree, else FAIL; the number is a claim compared with the scene's own `frame_start`, it unlocks nothing else; it is recorded as `detail.scene_frame_start_claimed`, and `mjbx check` prints a note on stderr when the option cannot be used because X04 is not requested or `--scene` is missing); stance flags equal the clip flags on the scene frames (every `scene_density`-th clip frame), frame by frame (a shift of up to 3 frames is named); the flag agreement is always NOTM (no independent flag source reader, below); a difference is FAIL | `--scene` |
| X05 | scene `qpos0` equals the model `ref`; `site_world` equals MJCF forward kinematics at every frame, 1 mm (a non-finite `site_world` row in the clip is a FAIL, like `physanim.verify`; a non-finite value on the model side is not measured); every hinge of the model is in the clip (else NOTM: forward kinematics would hold it at `ref`) | `--model`, `--scene`; `site_world` in the clip |
| X06 | every value inside its range (1e-6 rad); no limit within 0.1 rad of a half turn from `qpos0` | a range from sidecar, model or scene |
| X07 | every key path (`pose.bones["name"].property`, from the action bound to the armature) is readable; its rotation property matches the bone's rotation mode; no position keys on a connected bone; every hinge the clip animates has a rotation curve that is not muted and has keys (scale, location, muted and empty curves do not drive a hinge: NOTM naming the bone) | `--scene` |
| X08 | CoM acceleration kink in flights (accel 6 m/s^2, dv 0.3 m/s, spike 0.5 m/s; the `physanim.kinks` rule, window 5, flight at least 12 samples, edge guard 13) | rev 2 `contact_flags`, `--com` |
| X09 | `frame_map_old == frame_map_new`; scene fps / fps_base times `scene_density` equals the clip's frame rate (no `scene_density` and different rates: NOTM). A clip that stores its rate as a decimal (29.97, 24.975: `detail.clip_rate_spelling` = Snapped, 1e-6 relative from the exact fraction) is a WARN even when the rates match. The scene rate is classified by `Fps::classify_blender`: a whole rate or an exact NTSC fraction `k * 1000 / 1001` (24, 25, 30, 48, 50, 60, 120 over 1.001, float32 base included) is PASS; any other fraction that matches (10/3) is WARN; a pair Blender cannot give (`fps_base` under 1e-4 or over 1e6, a rate that overflows) is FAIL, and for the density of X04 a NOTM naming the base | `--scene` |
| X10 | clip not synthetic (WARN with `--allow-synthetic`); f32 frame quantisation within half a 600 Hz tick; axis test within 1 px (recomputed from `worst_px`); `.bin` name sha8 equals the source hash, `.bin` JSON has schema `match-rec-bin` rev 1, the source hash, and arrays that tile the `.bin` from offset 0 without gap or overlap (whole-number shapes, checked arithmetic) | `--scene`, `--axis-test`, `--bin`, `--bin-json`, `--source` |

Thresholds are the Python ones: `RANGE_TOL` 1e-6 rad (the Python exporter kept 6 decimals; the Rust exporter writes the rig range unrounded, so what the tolerance covers today is the float32 store of a Blender limit: measured worst error 2.4e-7 rad for values below 8 rad in magnitude, 9.5e-7 up to 32, so a range beyond +-32 rad would be a FAIL, not hidden; pinned by a test: a scene range of +-37 rad is a FAIL), `physanim.verify`
(`site_world` 1 mm), `physanim.kinks` (C3) and `physanim.model` (C4). X08 has a golden file shared with
the Python test suite.

`site_world` is compared on all frames, not a sample. If the clip carries `site_world` and no model is
given, X05 is NOTM (partial), not PASS.

## The model reader

There is no MuJoCo in Rust. `check/mjcf.rs` reads the part of an MJCF file that forward kinematics needs
and follows `mj_kinematics`: the free root joint replaces the body frame, a hinge turns the body by
`q - ref` about its anchor, then the body origin is moved so the anchor stays fixed. Default classes and
`childclass` are resolved; `<compiler angle>` defaults to degrees. It is checked against MuJoCo 4.0.1
(`tools/gen_check_golden.py`, 1e-9 m), against eight random models that use every supported construct
(`tools/gen_fk_random_golden.py`, `tests/golden/fk_random_golden.json`) and against the real P1 model over 6601
frames (3.7e-12 mm).
Constructs that would change the geometry and are not read (`euler`, `axisangle`, `xyaxes`, `zaxis`,
`fromto` on sites, include, frame, replicate, attach, composite, flexcomp, non-hinge joints after the
root) are errors, not silent approximations.

## Scene document `mjbx-scene/1`

One shape, owned by `crates/mjbx-io/src/check/scene.rs`, written by the Blender reader of package D5
(`scene_to_dict`) and read as it is. The field list, what each gate takes from it and what D5 still has to
add are in [SCENE.md](SCENE.md). Strict: unknown keys are errors; a missing optional field makes the gates
that need it NOTM.

## Sidecar keys the gates read

`joints[name].range_rad`, `joint_ranges[name]` (the Blender exporter writes this form; if both exist they must agree
within 1e-6 rad), `clip_npz_sha256`, `source_sha256` (or `import.rec_sha256`), `scene_frame_start`, `scene_density`.
A sidecar key in the `scene_` namespace that is not `scene_frame_start` or `scene_density`, or one that is one or two edits away
from a key above (a typo), is an error: the comparison it was meant for would silently not happen.

Producers today: `mjbx import-rec` writes `import.rec_sha256` (read by X02 as the source hash) and, since package
B6, `clip_npz_sha256` (the hash of the `.npz` next to the sidecar, as `mjbx-blender finish` does), so X02 is measured on
an `import-rec` clip given `--source`. Since A3 part 2 it also writes `joint_ranges` (the form the Blender exporter writes)
from the MJCF given with `--model`, in radians, so X01 can be measured on an `import-rec` clip checked against a scene or against another model file. A comparison is never skipped: any difference with the model or the scene is a FAIL. But while the sidecar ranges are the table `import-rec` copied from an MJCF (`import.joint_ranges.source = "model"` and no `exporter` key), a model that agrees is no evidence about the rig (it is that file, or a copy of it; `import.joint_ranges.model_sha256` is informational), so with no other leg the hinge is a gap and X01 is NOTM. A scene that agrees is a real leg, and so is the model once Blender has exported the clip (`mjbx-blender finish` writes the rig's ranges, sets `exporter` and renames the import note to `joint_ranges_at_import`). A hinge with no range in the model (unlimited), a hinge the model does not define, and a model the range reader cannot
read get no entry and are named in `import.joint_ranges` (`unlimited`, `missing`, `error`); X01 is NOTM for them. With
`--joints` (no model) nothing is written and X01 stays NOTM. Nothing is guessed.

X03 has no producer: `model_digest` is computed from the compiled MuJoCo arrays (`physanim.model.model_digest`), and
there is no MuJoCo in Rust, so neither `import-rec` nor `mjbx-blender finish` can write it. X03 is NOTM ("the clip
carries no model_digest") on every clip they make, and stays so until a Python producer embeds the digest.

X04 flags, fail safe (B6 audit rounds 1 and 2): `mjbx-blender finish` makes the clip's foot flags from the stance runs
stored on the rig, and `scene_probe` reads the same runs back (`scene.flags.origin` = `stored_runs`). Agreement of the
two says the two readers agree with each other, not that the flags equal anything independent. X04 has no reader of an
independent flag source, so **X04 can report only FAIL or NOTM today**: a flag that differs, or a flag count that does not
match, is FAIL; agreement is NOTM ("no independent flag source reader; see follow-up"), whatever the scene says in
`flags.origin` / `flags.source_sha256` and whatever the sidecar says (`exporter` key of any value, `scene_frame_start`,
`scene_density`). Those statements only bind a claim to a file, not the flags to that file, so they unlock nothing. A real
reader (load the independent source's flags, place them on the scene frames, compare; PASS on agreement, FAIL on a
difference, NOTM when the source has no flags) is the follow-up; until then a whole-document run of `mjbx check` that
includes X04 exits 1.

## Dense bake: `scene_density`

The Blender exporter bakes a scene at a low rate and a clip at `scene_density` times that rate (a 30 fps scene
and a 600 Hz clip: density 20). The sidecar key `scene_density` (a whole number of at least 1) says so.

* X04: the scene holds `(n - 1) / scene_density + 1` frames for a clip of `n` frames, so the scene frames sit on
  every `scene_density`-th clip frame. The division must be exact: a clip whose `n - 1` is not a multiple of the
  density is a FAIL (the scene cannot hold a whole number of frames), and the flags are not compared. Scene
  stance flags are one per scene frame and are compared with the clip flags `0, d, 2d, ...`.
* X09: scene fps / fps_base times the density must equal the clip rate (exact rational compare).
* No `scene_density` in the sidecar: equal rates mean density 1; different rates are NOTM, never PASS.

## CoM track

`--com` is a `.npy`, float64, shape (n, 3), on the 600 Hz grid of the clip's `contact_flags`. The Rust side
has no mass model, so it does not compute the CoM; without `--com` X08 is NOTM. The CoM is not bound to
the clip: any `.npy` of the right length is judged (only the `inputs` hash records which one).

## Tests

`tests/check.rs` holds one negative fixture per gate (each must FAIL its own gate and no other), one
positive fixture (PASS on all ten), a table of inputs whose absence must give NOTM, strict-input tests and
golden tests (forward kinematics, digest hash, kink). `tests/check_round2.rs` holds the round 2 fixes (the
dense bake, `joint_ranges`, X07 curves that do not drive a hinge, real exporter sidecars in
`tests/fixtures/d5_*_sidecar.json`). `tests/check_hardening.rs` holds the round 1 review
fixes (X07 data paths, the X10 `.bin` JSON, sidecar keys, NaN rows, hinges the clip lacks, the single scene
shape read from a real Blender scene dump) and the boundary tests. `tools/check_gate_result.py` validates
dumped documents with `render_qa.gates`.
