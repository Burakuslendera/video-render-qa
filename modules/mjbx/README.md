# mjbx

Rust transfer plugin between MuJoCo clips and Blender (plan package family D). This directory holds
the workspace; only `mjbx-core` exists so far (package D1).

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
