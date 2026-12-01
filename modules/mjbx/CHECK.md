# mjbx check (package D4)

`mjbx check` runs the gates X01 to X10 on a clip, its rig and its scene and writes one `gate-result/1`
document (`docs/GATE_RESULT.md`). It reads the files; it never rewrites them.

```
mjbx check <clip.npz> [--sidecar <file>] [--no-sidecar] [--model <model.xml>]
           [--model-digest <digest.json>] [--model-digest-hash <sha256>] [--scene <scene.json>]
           [--com <com.npy>] [--source <rec.npz>] [--bin <x.sha8.bin>] [--bin-json <file>]
           [--axis-test <result.json>] [--allow-synthetic] [--checks X01,X05,...]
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
| X01 | sidecar `joints[].range_rad` equals the rig range, 1e-6 rad | `--model` or `--scene`; a producer that writes `joints[].range_rad` (see below) |
| X02 | `clip_npz_sha256` equals sha256 of the `.npz`; `source_sha256` (or `import.rec_sha256`, which `import-rec` writes) equals sha256 of `--source`; both present must agree | `--source` for the second part |
| X03 | clip `model_digest.hash` equals the given digest hash; the clip's digest JSON hashes to its hash; with two full digests a hash difference is judged by tolerance (1e-12 + 1e-9 relative, quaternions sign-aware) and is a WARN when within it | `--model-digest` or `--model-digest-hash` |
| X04 | scene frame count equals the clip's, starts at `scene_frame_start` (a sidecar without it: NOTM); stance flags equal frame by frame (a shift of up to 3 frames is named) | `--scene` |
| X05 | scene `qpos0` equals the model `ref`; `site_world` equals MJCF forward kinematics at every frame, 1 mm (a non-finite row is not measured); every hinge of the model is in the clip (else NOTM: forward kinematics would hold it at `ref`) | `--model`, `--scene`; `site_world` in the clip |
| X06 | every value inside its range (1e-6 rad); no limit within 0.1 rad of a half turn from `qpos0` | a range from sidecar, model or scene |
| X07 | every key path (`pose.bones["name"].property`, from the action bound to the armature) is readable; its rotation property matches the bone's rotation mode; no position keys on a connected bone | `--scene` |
| X08 | CoM acceleration kink in flights (accel 6 m/s^2, dv 0.3 m/s, spike 0.5 m/s; the `physanim.kinks` rule, window 5, flight at least 12 samples, edge guard 13) | rev 2 `contact_flags`, `--com` |
| X09 | `frame_map_old == frame_map_new`; scene fps and fps_base equal the clip's frame rate | `--scene` |
| X10 | clip not synthetic (WARN with `--allow-synthetic`); f32 frame quantisation within half a 600 Hz tick; axis test within 1 px (recomputed from `worst_px`); `.bin` name sha8 equals the source hash, `.bin` JSON has schema `match-rec-bin` rev 1, the source hash, and arrays that tile the `.bin` from offset 0 without gap or overlap (whole-number shapes, checked arithmetic) | `--scene`, `--axis-test`, `--bin`, `--bin-json`, `--source` |

Thresholds are the Python ones: the 6 decimal rounding of the exporter (range 1e-6), `physanim.verify`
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

`joints[name].range_rad`, `clip_npz_sha256`, `source_sha256` (or `import.rec_sha256`), `scene_frame_start`.
A sidecar key in the `scene_` namespace that is not `scene_frame_start`, or one that is one or two edits away
from a key above (a typo), is an error: the comparison it was meant for would silently not happen.

Producers today: `mjbx import-rec` writes `import.rec_sha256` (read by X02 as the source hash) and no
`joints[].range_rad` and no `clip_npz_sha256`; X01 and the clip hash part of X02 are therefore NOTM on an
`import-rec` clip until a producer writes those keys. That is stated, not worked around.

## CoM track

`--com` is a `.npy`, float64, shape (n, 3), on the 600 Hz grid of the clip's `contact_flags`. The Rust side
has no mass model, so it does not compute the CoM; without `--com` X08 is NOTM. The CoM is not bound to
the clip: any `.npy` of the right length is judged (only the `inputs` hash records which one).

## Tests

`tests/check.rs` holds one negative fixture per gate (each must FAIL its own gate and no other), one
positive fixture (PASS on all ten), a table of inputs whose absence must give NOTM, strict-input tests and
golden tests (forward kinematics, digest hash, kink). `tests/check_hardening.rs` holds the round 1 review
fixes (X07 data paths, the X10 `.bin` JSON, sidecar keys, NaN rows, hinges the clip lacks, the single scene
shape read from a real Blender scene dump) and the boundary tests. `tools/check_gate_result.py` validates
dumped documents with `render_qa.gates`.
