# Run provenance (`run.json`)

```sh
provenance record -o run.json -i clip.npz --artifact out.mp4 [--python VENV_PYTHON] [--blender PATH] [--studio-repo DIR]
provenance check run.json -i clip.npz --artifact out.mp4 [--python VENV_PYTHON] [--blender PATH] [--studio-repo DIR]
```

`record` writes a `run-provenance/1` record:

- `inputs`, `outputs`: sha256 by normalised name (relative, forward slashes, lower case; never a full path).
- `locks`: sha256 of `uv.lock`, `requirements.lock`, `python/uv.lock`, `modules/physanim/uv.lock` when present, plus `--lock`.
- `command`: tool name and arguments. Any path-like token (contains a separator, starts with a drive letter, `~` or `file:`; also glued forms such as `-iPATH` and `--opt=PATH`, `NAME=PATH`) is reduced to its file name, absolute or relative, so `../../x/clip.npz` keeps only `clip.npz`. The run.json path (`-o`) is dropped. `--no-command` stores nothing.
- `tools`: python, numpy, mujoco, mujoco_warp, warp_lang, ffmpeg, blender, node, render_qa. A `null` always has a reason in `tool_notes`. `--python PATH` reads the first five from another interpreter (package metadata only, nothing is imported). A tool requested with `--python`, `--blender` or `--ffmpeg` that cannot be measured stops `record` with exit 3.
- `repos.engine` (and `repos.studio` with `--studio-repo`): `commit`, `dirty`, `tree_hash`. Dirty means modified or staged tracked files or untracked files that `.gitignore` does not hide; the `run.json` path (also when `check` reads it), the `--out` file, every declared `--artifact` (they are hashed under `outputs`, so a stage that writes its outputs into the repository does not change the key) and `.pipeline/` are left out. `tree_hash` covers the HEAD tree, the `git diff HEAD` bytes and the untracked files, so it is the source-tree hash including uncommitted content.
- `platform`: OS and machine only (no kernel release).
- `digest`: sha256 of inputs, command, tools, locks, repos and platform. Uncommitted changes and another command change it, so it can be used as a cache key; `cacheable` (also inside the digest and validated on read) is false when a repository has no source-tree hash. `cacheable` does not mean a clean tree: uncommitted content is inside the hash, so a dirty run has a valid key but is only a preliminary result.

`check` prints a `gate-result/1` document (see `GATE_RESULT.md`) and exits with the usual gate exit code.

| Gate | Meaning | Differs / unmeasured |
|---|---|---|
| P01 | MuJoCo version equals the recorded one | different: FAIL (exit 1). One side unmeasured or `unknown`: NOTM. Neither side: SKIP |
| P02 | other tool versions equal the recorded ones | different: WARN. Recorded but not measured now (also a failing `--blender`): NOTM |
| P03 | git tree clean, same commit and content | dirty, other commit or content: WARN. Record has no commit, or no repository now: NOTM. No repository on either side: SKIP |
| P04 | inputs re-hashed equal the record | different or unreadable: FAIL. Recorded input not given with `-i`: NOTM |
| P05 | outputs re-hashed equal the record | same rules as P04 |
| P06 | lock files equal the record | different: WARN. Recorded lock missing now: NOTM |

Exit codes: 0 PASS or WARN, 1 FAIL or NOTM, 2 usage error or bad record (including an edited digest), 3 I/O error or a requested tool that cannot be measured, 4 internal error.

Notes: git `autocrlf` can change the bytes of text inputs between machines, which changes their hash. Blender is measured only when `--blender` is given.
