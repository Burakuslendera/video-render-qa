# Run provenance (`run.json`)

```sh
provenance record -o run.json -i clip.npz --artifact out.mp4 [--python VENV_PYTHON] [--blender PATH] [--studio-repo DIR]
provenance check run.json -i clip.npz --artifact out.mp4 [--python VENV_PYTHON] [--blender PATH] [--studio-repo DIR]
```

`record` writes a `run-provenance/1` record:

- `inputs`, `outputs`: sha256 by normalised name (relative, forward slashes, lower case; never a full path).
- `locks`: sha256 of `uv.lock`, `requirements.lock`, `python/uv.lock`, `modules/physanim/uv.lock` when present, plus `--lock`.
- `command`: display only. Tool name and arguments; a real path token (absolute, `./` `../` `~` `file:`, drive prefixed, containing a backslash, or existing on disk; also glued `-iPATH`, `--opt=PATH`, `NAME=PATH`) is reduced to its file name, a home directory becomes `~`, an absolute or climbing path without a file extension becomes `<dir>`. Values that are not paths (`--fps=30000/1001`, `--ratio=3/4`, `scale=iw/2:ih/2`, dates, URLs) stay intact. The run.json path (`-o`) is dropped. `--no-command` stores no `command`.
- `command_sha256`: sha256 of the UNsanitised argv with absolute paths made relative to the repository (or work) root; only the hash is stored. This, not `command`, is part of the digest, so another fps, ratio or config path gives another key.
- `tools`: python, numpy, mujoco, mujoco_warp, warp_lang, ffmpeg, blender, node, render_qa. A `null` always has a reason in `tool_notes`. `--python PATH` reads the first five from another interpreter (package metadata only, nothing is imported). A tool requested with `--python`, `--blender` or `--ffmpeg` that cannot be measured stops `record` with exit 3.
- `repos.engine` (and `repos.studio` with `--studio-repo`): `commit`, `dirty`, `tree_hash`. Dirty means modified or staged tracked files or untracked files that `.gitignore` does not hide; the `run.json` path (also when `check` reads it), the `--out` file, every declared untracked `--artifact` (they are hashed under `outputs`, so a stage that writes its outputs into the repository does not change the key) and `.pipeline/` are left out. `tree_hash` covers the HEAD tree, the `git diff HEAD` bytes and the untracked files, so it is the source-tree hash including uncommitted content.
- `env_sha256`, `implicit` (library callers such as `pipeline-run`, see `PIPELINE.md`; absent from records written by the CLI): `env_sha256` is the hash of an explicit allow set of the environment (declared env, env_allow and a small built-in list; unset differs from empty; only the hash is stored), `implicit` maps names to hashes of things a command reads without declaring them (its executable and the installed packages of a Python interpreter, undeclared files and directories whose content was hashed). Both are part of the `digest` when present, so records without them keep their digest. `collect(verbatim_command=True)` keys an external command without dropping `-o` / `--out`; `collect(running=...)` reuses an environment measured once.
- `platform`: OS and machine only (no kernel release).
- `digest`: sha256 of inputs, `command_sha256`, tools, locks, repos and platform. Uncommitted changes and another command change it, so it can be used as a cache key; `cacheable` (also inside the digest and validated on read) is false when a repository has no source-tree hash. `cacheable` does not mean a clean tree: uncommitted content is inside the hash, so a dirty run has a valid key but is only a preliminary result.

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

Exclusions are literal pathspecs (a file named `gen[a-z].txt` hides only itself) and apply to untracked paths only. A tracked file given as `--artifact` is refused with exit 2, because excluding it would hide a real source change.

Library callers: `check(rec)` with `running=None` measures the environment WITHOUT any exclusion. Pass `running=measure_running(exclude=[run_json, result_file, *outputs])` yourself; the CLI does this.
