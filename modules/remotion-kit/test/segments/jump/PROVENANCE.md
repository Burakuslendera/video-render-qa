# Provenance of the `jump` segment

Real-physics test segment of the 3D bridge (K3). A standing player crouches, jumps and lands (one player, no ball); used for: Blender insert (`insert/`) and glTF body.
The racket of the player model is hidden in every use (Blender hide for the insert, no mesh binding for its leaf in the glTF body).

## Source

- A recorded MuJoCo simulation (`match-rec` rev 1, 600 Hz, one `qpos_<label>` array per player), produced by the maintainers' private match simulator. Scene id `J_sicrama`, player label `J3`.
- Simulator source tree: commit `9b7ec78a405b14266aaa8da5d1a6153c5ac34012`, **recorded as dirty** (`+dirty` in the record's metadata): the exact run cannot be regenerated from that commit. MuJoCo 4.0.1, Python 3.13.18, numpy 2.5.5, Windows 11.
- Full source record `rec.npz`: sha256 `acc54cc64abbf21738a28f11cbaa6cf0ecd66a663dec3df3625c065900a13cba`; the record's own state hash (`sha256_state`): `f415913a8ac46c7fc75c7f4587e2504e146f42600858ae73829bde549bbc32d9`. The record itself is not committed (about 23-28 MB).
- Committed cut `src/rec.npz`: record steps 720..1920 (scene frames 36..96 at 30 fps, 1201 samples at 600 Hz) of `qpos_J3` and `t_step` only, written by `tools/regenerate_segment.py` as a deterministic zip. **The sha256 of a cut slice does not equal the hashes in the record's `meta.json`** (those are the full arrays).
- Model `src/model.xml`: copy of the record's `model.xml`, sha256 `fae6499e727fc762bd1b8c5f02800e12f8532124285a17211c3de972708e4c1c`.

## Third-party attribution

The player model's capsule sizes are those of the DeepMind `humanoid.xml` (Apache-2.0), scaled by 1.12 (about 1.75 m), mass 68 kg. This repository's external-code registry holds Python files only, so the attribution lives here.

## Tools and versions

- `mjbx` and `mjbx-blender` 0.1.0 built from `modules/mjbx` of this repository (unchanged by this work); `physanim` from `modules/physanim` (MuJoCo 4.0.1 environment).
- Blender 5.3.0, build date 2026-11-10, build hash `02f0899d78e3`, executable sha256 `6670c69fbb562c0fd1fae1e35f5413a90781cdf7d44af151ee4c9c3b82a38174` (a self-updating store build; the tested LTS 5.2.4 was not installed on the machine that ran this chain; the pinned build for regeneration is chosen in the restore notes).
- Remotion 4.0.547 is not involved in this chain.

## Commands

`tools/regenerate_segment.py` runs these steps with every argument spelled out (`<w>` = work dir, `<bin>` = built tools, `<repo>` = repository root; machine paths are reduced by the script):

2. `<bin>/mjbx.exe import-rec --rec '<w>\src\rec.npz' --label J3 --model '<w>\src\model.xml' --foot-flags none --stride 1 --out '<w>\clip.npz' --overwrite`
3. `uv run --project modules/physanim physanim dump-rig '<w>\src\model.xml' '<w>\rig.json'`
4. `uv run --project python blender-run -o '<w>\br_apply.json' --quiet -- --python '<repo>\modules\mjbx\blender\mjbx_blender\apply_clip.py' -- '<w>\rig.json' '<w>\clip.npz' '<w>\clip.blend' --scene-fps 30 --work '<w>\plan'`
5. `uv run --project python blender-run --blend '<w>\clip.blend' -o '<w>\br_probe.json' --quiet -- -P '<repo>\modules\mjbx\blender\tests\probes\scene_probe_run.py' -- '<repo>\modules\mjbx\blender' '<w>\scene.json'`
6. `<bin>/mjbx.exe check '<w>\clip.npz' --model '<w>\src\model.xml' --source '<w>\src\rec.npz' --scene '<w>\scene.json' --checks X01,X02,X05,X06,X07 --out '<w>\check.json' --overwrite`
7. `<bin>/mjbx-blender.exe export-gltf --rig '<w>\rig.json' --plan-dir '<w>\plan' --out '<w>\body.glb' --expected-out '<w>\fk.npz'`
9. `uv run --project python blender-run --blend '<w>\clip.blend' --timeout 1800 -o '<w>\br_render.json' --quiet -- --python '<repo>\modules\remotion-kit\blender\insert_export.py' -- --out '<w>\insert' --width 240 --height 320 --fit front --margin 0.12 --emission --hide racket_face,racket_handle`

Step 0 cut the record: steps 720..1920 of `qpos_J3`. Step 7 wrote `fk.json` from `fk.npz` (the arrays plus `fk_npz_sha256`). The whole chain was run twice from the same inputs: `clip.npz`, `body.glb`, `fk.npz`, `fk.json` and `check.json` were byte-identical.

## Gates (recorded, not edited)

`mjbx check --checks X01,X02,X05,X06,X07`:

| gate | status | compared |
|---|---|---|
| X01 | PASS | 31 of 31 | |
| X02 | PASS | 2 of 2 | |
| X05 | PASS | 31 of 31 | |
| X06 | FAIL | 37262 of 37262 | — hip_y_left: 54 value(s) outside the range, worst by 1.111e-1 rad; hip_y_right: 57 value(s) outside the range, worst by 1.490e-1 rad; lumbar_y: 96 value(s) outside the range, worst by 1.431e-1 rad |
| X07 | PASS | 32 of 32 | |

- **X06 FAIL is a finding, not a fix target:** the recorded simulation leaves the model's declared joint ranges (MuJoCo joint limits are soft constraints [T]); the largest excursion is 0.149 rad. Owner question, see the pull request.
- Not run, with reasons: X03 (no producer: the clip carries no `model_digest`), X04 (agreement is always NOTM: no independent flag source), X08 (needs `--com`; the Rust side has no mass model), X09 (the 600 Hz `import-rec` sidecar has no `scene_density` against a 30 fps scene), X10 (needs `--axis-test` / `--bin` / `--bin-json`).
- Transfer gates DT01-DT03 (Blender against plan, millimetres): DT01 PASS 0.0042, DT02 PASS 0.0036, DT03 PASS 0.0036 (warn above 0.02, fail above 1.0).
- glTF export gates GT01-GT03: see `chain.json` step `export-gltf` (round-trip position error below 1e-6 m).
- `physanim check` (feasibility) and flight metrics are **information only**: `import-rec` writes every foot flag false, so the air residual is about one body weight whenever the player stands and the numbers are noise, not proof. The real-physics evidence is this provenance plus X05 (Rust forward kinematics against the model) plus DT01-DT03.
- Foot slip, from the glTF forward-kinematics track (`fk.npz`): between two consecutive scene frames that both have a foot leaf within 30 mm of the segment's lowest foot height (188 pairs; the band stands in for contact because the clip has no foot flags and includes take-off and landing frames): maximum 109.3 mm per frame, 95th percentile 4.0 mm per frame. Information, not a gate.
- The simulator's own foot-slip metric for this player over the whole record: maximum 11.3 mm per frame, 95th percentile 0.8 mm per frame (its definition is the simulator's; not reproduced here, so the two figures are not comparable [T]).

## Committed files

| file | sha256 |
|---|---|
| `body.glb` | `a2f6827cfe63850b537ece2de5da4e9822e714234105e5e049306a0a2440955f` |
| `chain.json` | `95b1a6d2432670db13caf061c4349b1e00521a53c37e597ff796bd33657d4247` |
| `check.json` | `13fb69a741a9c25af42150f135494d6b941d431817be2e12f834a60bb2ef6cae` |
| `fk.json` | `df9e075022853a89e9b0f1f77ad2dab52fdf1c02a8483f37331a7a042bbe576c` |
| `fk.npz` | `bd1f9161595d2d476f3381c4757639b8b2190ab0e11c2f2c2f5bcadde8bfa91b` |
| `insert/insert.json` | `20a8407f3ab97fdecc63dd5b92aa6ac32b45b58700251bebf945f1af7887319d` |
| `src/model.xml` | `fae6499e727fc762bd1b8c5f02800e12f8532124285a17211c3de972708e4c1c` |
| `src/rec.npz` | `bb80b1498081d2fde0d3630753825c3d0d912e57b9bdac755a4ab6a431ad73b0` |
| `transfer_gates.json` | `70bcfff28e45d2cef2492b8394ca452f5ba1e914f1532141a9db9506f4b5b780` |
| `insert/f000.png` .. `insert/f060.png` (61 files) | sha256 of the sorted per-file hashes: `d326c65361d2aa14ed2603c0864789e99e06b96634265099521854aa2f51a452`; per-file hashes are in `chain.json` (`outputs_sha256`) |

## Notes

- No machine paths, personal names or channel names are recorded here. `chain.json` holds path-reduced commands; Blender's own run envelopes (they record the executable path) are not committed.
- The insert PNGs keep Blender's colour description chunks and drop its text chunks (scene path, date, render times); `insert-check` refuses a frame that still has them.
