# pipeline-run

```sh
pipeline-run pipeline.toml [--work DIR] [--resume | --no-cache] [--from STAGE | --only STAGE] [--dry-run]
                           [--format md|json] [--lock-wait S] [--lock-max-wait S] [--gpu-lock DIR]
```

Runs the stages of a manifest in dependency order. The engine does not know the stages: the project declares
them. Each stage is a command with declared inputs and outputs. `pipeline-run` decides CACHE or RUN from the
stage's provenance record (`run.json`, see `PROVENANCE.md`), runs the command, judges the result, writes the
outputs atomically and prints one table.

## Manifest

```toml
[pipeline]
name = "clip"
repo = "."                  # a directory inside the git repository whose source tree is part of every key
studio_repo = "../engine"   # optional second repository
env_allow = ["STUDIO_*"]    # extra environment variables hashed into every key (NAME or PREFIX*)
hash_undeclared = false     # default for the stages: hash undeclared files instead of giving up caching
# python / blender / ffmpeg = "PATH": interpreters and tools whose versions are part of every key

[[stage]]
name = "track"
command = ["python", "tools/track.py", "--in", "{in:clip}", "--out", "{out:track}"]
inputs  = { clip = "data/clip.npz" }       # or an array of paths
outputs = { track = "out/track.bin" }

[[stage]]
name = "audit"
command = ["python", "tools/audit.py", "{in:track}", "--json", "{out:report}"]
inputs  = { track = "out/track.bin" }
outputs = { report = "out/audit.json" }
gate = "report"             # a gate-result/1 file written by the command

[[stage]]
name = "render"
command = ["node", "scripts/render.mjs", "--out", "{out:video}"]
inputs  = ["out/track.bin"]
outputs = { video = "out/clip.mp4" }
lock = "gpu"                # take the engine GPU lock (waits, releases on failure, Ctrl+C and SIGTERM)
timeout_s = 3600
env = { STUDIO_PROFILE = "final" }
```

Stage keys: `name`, `command`, `inputs`, `outputs`, `gate`, `lock` (`none` | `gpu`), `timeout_s`, `env`,
`env_allow`, `hash_undeclared`, `atomic` (default true), `after` (explicit order). Unknown keys are an error.

* All paths are relative to the manifest directory, which is also the working directory of every command.
* `command` is an argument list. There is no shell. **`command` is also never the cache key by itself**: the key is
  computed from the verbatim argument list plus everything below.
* `{in:NAME}` becomes the absolute path of a declared input. `{out:NAME}` becomes a temporary name next to the
  declared output (`clip.<12 hex>.partial.mp4`, same extension); the pipeline renames it after the stage passed.
* The order is the manifest order, moved so that producers come first. A stage that reads another stage's output
  depends on it; `after` adds more. A cycle, a duplicate name, two stages writing one file, an unknown key or
  placeholder, and an output that is not written through `{out:...}` (unless `atomic = false`) are manifest errors.
* A FAIL or NOTM stage is a barrier: every later stage is BLOCKED, whether or not it reads the failed stage's
  files (a failed gate must stop the render even if the render does not read the gate file).

## Status of a stage

| Status | Meaning | Counts as |
|---|---|---|
| PASS, WARN | exit code 0, and the gate file (if declared) is PASS or WARN | pass |
| CACHE | key and outputs match a recorded PASS or WARN; nothing ran | the recorded status |
| FAIL | exit code 1, or the gate file says FAIL (also with exit code 0) | FAIL |
| NOTM | could not be measured: other exit code, declared gate file missing or invalid or NOTM, output not written, timeout, program not found, GPU lock not acquired | NOTM (never a pass) |
| BLOCKED | an earlier stage did not pass | NOTM |
| SKIP | not selected by `--from` / `--only` | ignored |

The overall exit code is `gates.exit_code` of the `gate-result/1` document the run writes: 0 only for PASS or WARN.
Other exit codes: 2 bad command line or manifest, 3 missing or unreadable file, input or tool (also a second
`pipeline-run` in the same work directory), 4 internal error, 130 Ctrl+C.

A stage that FAILed leaves no file under its declared output names (old outputs belong to older inputs); the gate
document is kept at `.pipeline/stages/NAME/gate.json`, the log at `.pipeline/logs/NAME.log`.

## Cache

The key of a stage is the `digest` of its provenance record (`collect`): sha256 of the declared inputs, the
verbatim command, the tools (Python, numpy, MuJoCo, warp, ffmpeg, node, `render_qa`, plus `python`, `blender`,
`ffmpeg` from `[pipeline]`), the lock files, the git state of `repo` (and `studio_repo`) **including the content of
uncommitted changes**, the platform, and the two additions below. A stage is CACHE when all of these hold:

1. `.pipeline/state.json` has a PASS or WARN entry with the same stage definition and the same digest;
2. `.pipeline/stages/NAME/run.json` is valid (its digest is re-checked) and has the same digest;
3. the declared outputs exist and hash to the recorded values.

A hit skips the stage and never takes the GPU lock. The key is made of content hashes, so if a rebuilt stage
produces identical bytes, the next stage is still a hit.

Cache safety (issue #46):

* **A1 undeclared files.** Every path-like token of the command (absolute, `./` `../` `~`, drive prefixed, with a
  backslash, existing on disk; also `--opt=PATH`, `-iPATH`, `NAME=PATH`) must be a declared input or output, or a
  file that git sees in `repo` / `studio_repo` (tracked, or untracked and not ignored: its content is in the source
  tree hash). Otherwise the stage is **not cacheable**: it always runs and the table says `NOT CACHEABLE` and why.
  With `hash_undeclared = true` an existing undeclared file is hashed into the key instead (`implicit`). A directory
  or a path that does not exist is always not cacheable. The program itself (argv[0]) outside the repository is
  fingerprinted: sha256, or size and mtime above 64 MiB.
* **A2 environment.** The variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, `MUJOCO_GL`, `PYTHONHASHSEED`, `AUDIT_TEST_RUNS`, `CUDA_VISIBLE_DEVICES`, `STUDIO_*`, the
  pipeline's and stage's `env_allow`, and every variable of a stage's `env` table are hashed with their values into
  `env_sha256` (unset differs from empty). Only the hash is stored. **A variable that is not on the list is not in
  the key**: a stage that depends on one must declare it.
* **A3 verbatim command.** `-o` / `--out` values are part of a stage command's key. The dropping of the run.json
  path applies only to provenance's own argv (`provenance record -o run.json`).
* **A4 dirty tree.** Uncommitted changes are inside the key, so a dirty run is cacheable, but its result is labelled
  `preliminary`. `final` needs every stage PASS or CACHE of PASS, nothing skipped, no warning and a clean tree.
  Files that a stage writes into the repository must be declared outputs (they are excluded from the tree hash;
  undeclared ones make the tree dirty and change the next key). Outside a git repository nothing is cached.

## `--resume`, `--from`, `--only`, `--no-cache`, `--dry-run`

* Plain run: every stage is evaluated by key, so a changed environment, tool or source re-runs it.
* `--resume`: continue after the last good stage. Leading stages with a recorded PASS/WARN whose recorded input
  and output hashes still match (and whose definition is unchanged) are shown as `CACHE` ("resumed") **without
  recomputing the key**; the rest is evaluated normally. A changed input, output or manifest entry ends the trusted
  part there. Use a plain run to re-check environment and tools.
* `--from S` / `--only S`: other stages are SKIP. The stages a selected stage depends on must have a good recorded
  result that still matches the disk, otherwise exit 2 (never run on stale files). The label is `partial`.
* `--no-cache` runs everything. `--dry-run` prints CACHE/RUN per stage and changes nothing.

## Atomic outputs

* A stage writes `{out:NAME}` (a temp file next to the final path). After the command and its gate file passed, the
  temp files are flushed and renamed. Until then the final name holds the older file or nothing.
* `state.json`, `run.json`, the table files and the gate result are written with a temp file, fsync and rename.
* A crash or kill (also `taskkill /F`) leaves at most temp files named `*.<12 hex>.partial.*`, never a half output
  under a final name; the next start removes them. Catchable stops (Ctrl+C, Ctrl+Break, SIGTERM, SIGHUP) remove
  them at once, end the stage's process tree and release the GPU lock.
* `atomic = false` lets a command write the final path itself. The old file is deleted before the run and removed
  if the stage does not pass; the table notes it. Use it only for tools that cannot write elsewhere.
* A stage that is killed is recorded as `RUNNING` in `state.json` and is never trusted.

## GPU lock

A `lock = "gpu"` stage takes the engine lock (`render_qa.gpu_lock`, the same directory as `gpu-run`;
`RENDER_QA_GPU_LOCK`, `[paths] gpu_lock`, or `--gpu-lock`). It retries every `--lock-wait` seconds up to
`--lock-max-wait`; then the stage is NOTM ("GPU lock not acquired") and the lock of the other holder is left alone.
The command runs as a tracked process tree, so the lock is not reclaimed while any of its processes runs. The lock
is released after success, failure, timeout and catchable signals.

## Files

`.pipeline/` in the work directory (default: the manifest directory; add it to `.gitignore` or leave it: it is
excluded from the source-tree hash): `state.json`, `stages/NAME/run.json`, `stages/NAME/gate.json` (failed
stages), `logs/NAME.log`, `table.md`, `table.json` (`pipeline-table/1`), `gate-result.json` (`gate-result/1`, ids
`PL01...`), `pipeline.lock` (one run per work directory).
