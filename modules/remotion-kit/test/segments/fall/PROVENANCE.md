# Provenance of the `fall` segment

Real-physics test segment of the 3D bridge (K3). A standing player is pushed from behind, tips forward and ends near the floor; used for: glTF body (K3 part B); no insert is rendered.
The racket of the player model is hidden in every use (Blender hide for the insert, no mesh binding for its leaf in the glTF body).

## Source

- A recorded MuJoCo simulation (`match-rec` rev 1, 600 Hz, one `qpos_<label>` array per player), produced by the maintainers' private match simulator. Scene id `T08_itme06`, player label `I4`.
- Simulator source tree: commit `9b7ec78a405b14266aaa8da5d1a6153c5ac34012`, **recorded as dirty** (`+dirty` in the record's metadata): the exact run cannot be regenerated from that commit. MuJoCo 4.0.1, Python 3.13.18, numpy 2.5.5, Windows 11.
- Full source record `rec.npz`: sha256 `4624741f1abf42621610f0cff5336758fbb894f140f348e1f51fe4972f4d0c02`; the record's own state hash (`sha256_state`): `171c032849790891ec6772bc406dfe94599b12040b93c15d649cd43f6ac763a4`. The record itself is not committed (about 23-28 MB).
- Committed cut `src/rec.npz`: record steps 520..1720 (scene frames 26..86 at 30 fps, 1201 samples at 600 Hz) of `qpos_I4` and `t_step` only, written by `tools/regenerate_segment.py` as a deterministic zip. **The sha256 of a cut slice does not equal the hashes in the record's `meta.json`** (those are the full arrays).
- Model `src/model.xml`: copy of the record's `model.xml`, sha256 `cc0052e26c0d297742d292aa8e73c8cdf2d8fe52c1f05ddfb2787d7dc733be13`.

## Third-party attribution

The player model's capsule sizes are those of the DeepMind `humanoid.xml` (Apache-2.0), scaled by 1.12 (about 1.75 m), mass 68 kg. This repository's external-code registry holds Python files only, so the attribution lives here.

## Tools and versions

- `mjbx` and `mjbx-blender` 0.1.0 built from `modules/mjbx` of this repository (unchanged by this work); `physanim` from `modules/physanim` (MuJoCo 4.0.1 environment).
- Blender 5.3.0, build date 2026-11-10, build hash `02f0899d78e3`, executable sha256 `6670c69fbb562c0fd1fae1e35f5413a90781cdf7d44af151ee4c9c3b82a38174` (a self-updating store build; the tested LTS 5.2.4 was not installed on the machine that ran this chain; the pinned build for regeneration is chosen in the restore notes).
- Remotion 4.0.547 is not involved in this chain.

## Commands

`tools/regenerate_segment.py` runs these steps with every argument spelled out (`<w>` = work dir, `<bin>` = built tools, `<repo>` = repository root; machine paths are reduced by the script):

2. `<bin>/mjbx.exe import-rec --rec '<w>\src\rec.npz' --label I4 --model '<w>\src\model.xml' --foot-flags none --stride 1 --out '<w>\clip.npz' --overwrite`
3. `uv run --project modules/physanim physanim dump-rig '<w>\src\model.xml' '<w>\rig.json'`
4. `uv run --project python blender-run -o '<w>\br_apply.json' --quiet -- --python '<repo>\modules\mjbx\blender\mjbx_blender\apply_clip.py' -- '<w>\rig.json' '<w>\clip.npz' '<w>\clip.blend' --scene-fps 30 --work '<w>\plan'`
5. `uv run --project python blender-run --blend '<w>\clip.blend' -o '<w>\br_probe.json' --quiet -- -P '<repo>\modules\mjbx\blender\tests\probes\scene_probe_run.py' -- '<repo>\modules\mjbx\blender' '<w>\scene.json'`
6. `<bin>/mjbx.exe check '<w>\clip.npz' --model '<w>\src\model.xml' --source '<w>\src\rec.npz' --scene '<w>\scene.json' --checks X01,X02,X05,X06,X07 --out '<w>\check.json' --overwrite`
7. `<bin>/mjbx-blender.exe export-gltf --rig '<w>\rig.json' --plan-dir '<w>\plan' --out '<w>\body.glb' --expected-out '<w>\fk.npz'`

Step 8 (numpy, no command line) wrote `joint_range` and `body_vs_recording` into `chain.json`. Step 0 cut the record: steps 520..1720 of `qpos_I4`. Step 7 wrote `fk.json` from `fk.npz` (the arrays plus `fk_npz_sha256`). The whole chain was run twice from the same inputs on the same machine: every file in the table below (and `insert/` in `jump`) was byte-identical between the runs. `chain.json` also hashes `rig.json`, `scene.json` and `clip.json` (written by other tools, not committed); their line ends are platform dependent, so those three entries are not expected to match when regenerated on another platform.

## Gates (recorded, not edited)

`mjbx check --checks X01,X02,X05,X06,X07`:

| gate | status | compared |
|---|---|---|
| X01 | PASS | 31 of 31 | |
| X02 | PASS | 2 of 2 | |
| X05 | PASS | 31 of 31 | |
| X06 | FAIL | 37262 of 37262 | — ankle_y_left: 3114 value(s) outside the range, worst by 5.716e-1 rad; ankle_y_right: 3114 value(s) outside the range, worst by 4.701e-1 rad; elbow_left: 1482 value(s) outside the range, worst by 6.317e-2 rad; elbow_right: 1524 value(s) outside the range, worst by 1.810e-2 rad ... |
| X07 | PASS | 32 of 32 | |

- **X06 FAIL is the recording's own excess, not a chain error, and no tolerance is applied.** The recorded simulation leaves the model's declared joint ranges (MuJoCo joint limits are soft constraints [T]). The raw recording (`src/rec.npz`, before any step of the chain) is out of range at 14 joints, ankle_y_left 1038 samples (worst 0.5716 rad), ankle_y_right 1038 samples (worst 0.4701 rad), hip_z_right 863 samples (worst 0.1847 rad), hip_z_left 814 samples (worst 0.1464 rad), knee_left 517 samples (worst 0.0716 rad), knee_right 582 samples (worst 0.0681 rad), elbow_left 494 samples (worst 0.0632 rad), hip_y_right 541 samples (worst 0.0628 rad), hip_y_left 416 samples (worst 0.0572 rad), hip_x_left 588 samples (worst 0.0252 rad), shoulder2_left 733 samples (worst 0.0229 rad), elbow_right 508 samples (worst 0.0181 rad), shoulder2_right 725 samples (worst 0.0171 rad), hip_x_right 575 samples (worst 0.0166 rad). `clip.npz` holds the recorded values exactly (largest difference 0.0 rad). X06 counts each sample once per range source it knows (3 here), so its counts are 3 times the raw counts, and its worst values equal the raw ones (overall 0.571555 rad against 0.571555 rad raw, limit 1e-6). `chain.json` (`joint_range.x06_parity`) records this check, the chain tool exits 1 when it fails, and `python/tests/test_k3_segments.py` recomputes the raw excess from the committed record and model: a violation the chain itself created would still fail.
- **Import clamp (IP03 WARN): the glTF body and the Blender insert show the range-clamped pose, not the recording.** `mjbx-blender plan` writes every sample outside its range at the range edge: 9432 samples in 14 joints (`chain.json`, `joint_range.import_clamp`; the counts equal the raw recording's). `fk.npz`, `body.glb` and the insert are that clamped pose; `fk.npz` does **not** equal the forward kinematics of the recording. The import has no option to keep the recorded value and `modules/mjbx` is not edited here, so this is documented, not removed.
- Body against the forward kinematics of the unclamped recording (`chain.json`, `body_vs_recording`; numpy, the same product of exponentials as the DT gates, no clamp): worst leaf deviation 49.9 mm (foot1_left, scene frame 41); 52 of 61 scene frames have a leaf more than 1 mm off. Foot capsule centres lower than the capsule radius (30.2 mm, 1 mm tolerance): 22 frames in the body, 1 in the recording.
- Not run, with reasons: X03 (no producer: the clip carries no `model_digest`), X04 (agreement is always NOTM: no independent flag source), X08 (needs `--com`; the Rust side has no mass model), X09 (the 600 Hz `import-rec` sidecar has no `scene_density` against a 30 fps scene), X10 (needs `--axis-test` / `--bin` / `--bin-json`).
- Transfer gates DT01-DT03 (Blender against plan, millimetres): DT01 PASS 0.0064, DT02 PASS 0.0062, DT03 PASS 0.0042 (warn above 0.02, fail above 1.0).
- glTF export gates GT01-GT03: see `chain.json` step `export-gltf` (round-trip position error below 1e-6 m).
- `physanim check` (feasibility) and flight metrics are **information only**: `import-rec` writes every foot flag false, so the air residual is about one body weight whenever the player stands and the numbers are noise, not proof. The real-physics evidence is this provenance plus X05 (Rust forward kinematics against the model) plus DT01-DT03.
- Foot slip, from the glTF forward-kinematics track (`fk.npz`, the clamped body): between two consecutive scene frames that both have a foot leaf within 30 mm of the segment's lowest foot height (39 pairs; the band stands in for contact because the clip has no foot flags and includes take-off and landing frames): maximum 25.9 mm per frame, 95th percentile 13.0 mm per frame. The same measure on the unclamped recording: 45 pairs, maximum 22.3 mm, 95th percentile 10.7 mm. Information, not a gate.
- The simulator's own foot-slip metric for this player over the whole record: maximum 40.0 mm per frame, 95th percentile 8.5 mm per frame (its definition is the simulator's; not reproduced here, so the two figures are not comparable [T]).

## Committed files

| file | sha256 |
|---|---|
| `body.glb` | `8e66bf47c6d3165d827a98528ae58ad0cebc00ce04bfc45888a57d62f1df9785` |
| `chain.json` | `3ed408e3672e9567dd491913e02d5651f6ec672633bc3c4cbfa8fc0cb102fe65` |
| `check.json` | `596554f147d512ead7e4a37d8ab5ba78247813208e8f88e13ca8138b5409a1ee` |
| `fk.json` | `2761c2bf98d7c4a3ee52548d063385920637ba4c7203c5ca261f224691a0629d` |
| `fk.npz` | `a984b35ee98bd0859709c2d7c74d1399b9e86d83967717b6dde9cb4645408ba3` |
| `src/model.xml` | `cc0052e26c0d297742d292aa8e73c8cdf2d8fe52c1f05ddfb2787d7dc733be13` |
| `src/rec.npz` | `560e52cb7b576ff3fa535b219c9247f365334b835c355bdbe50d939ef308e2fa` |
| `transfer_gates.json` | `833201b479732f22e3335dcab0a507a437195795d393f0d0c14647dcda346cb0` |

## Notes

- No machine paths, personal names or channel names are recorded here. `chain.json` holds path-reduced commands; Blender's own run envelopes (they record the executable path) are not committed.
- The insert PNGs keep Blender's colour description chunks and drop its text chunks (scene path, date, render times); `insert-check` refuses a frame that still has them.
