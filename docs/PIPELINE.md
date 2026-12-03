# pipeline-run

```sh
pipeline-run pipeline.toml [--work DIR] [--cache | --resume | --no-cache] [--from STAGE | --only STAGE] [--dry-run]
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
env_allow = ["MY_BACKEND_*"]    # extra variables hashed into every key (NAME or PREFIX*)
env_ignore = ["OMP_*"]          # built-in keyed variables to leave out
hash_undeclared = false     # default for the stages: hash undeclared files and whole directories instead of giving up caching
# python / blender / ffmpeg = "PATH": interpreters and tools whose versions are part of every key
tools = ["ffmpeg"]          # programs found on PATH at run time; keyed by resolved path + sha256 (+ --version output)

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
lock = "gpu"                # take the engine GPU lock IF one is opted in (waits, releases on failure, Ctrl+C and SIGTERM)
timeout_s = 3600
env = { STUDIO_PROFILE = "final" }
```

Stage keys: `name`, `command`, `inputs`, `outputs`, `gate`, `lock` (`none` | `gpu`), `timeout_s`, `env`,
`env_allow`, `env_ignore`, `tools`, `hash_undeclared`, `atomic` (default true), `after` (explicit order). Unknown keys are an error.
A stage name must be a plain word (letters, digits, `_`, `-`), may not end in a dot or a space and may not be a
Windows device name (`CON`, `NUL`, `COM1`, ...). `timeout_s` must be a finite number above 0.

* All paths are relative to the manifest directory, which is also the working directory of every command.
  Every declared output must be inside the manifest directory or the work directory; anything else is exit 2 and
  nothing is touched. Nothing the pipeline did not create is ever deleted (see Atomic outputs).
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
`pipeline-run` on the same work directory, manifest or output files), 4 internal error, 130 Ctrl+C.

A stage that did not pass leaves no file under its declared output names (old outputs belong to older inputs): an
older output is **moved** to `.pipeline/stale/NAME/`, never deleted. The gate document is kept at
`.pipeline/stages/NAME/gate.json`, the log at `.pipeline/logs/NAME.log`.

A Python stage that dies with a traceback (exit code other than 0, `Traceback` at the end of its log) is NOTM, not
FAIL: a crash is not a measurement. A plain `exit 1` stays FAIL.

## Cache

**The contract (round 4): the cache is opt-in, best-effort, not proof, and a cache hit is never final.** Which
files a command really reads cannot be proven complete without access tracing or a sandbox (Mokhov et al., *Build
Systems a la Carte*, ICFP 2018; Bazel's hermeticity rules say the same), and every audit round found one more
implicit input. So the key is a best effort, and the design makes an incomplete key unable to produce a wrong
FINAL result:

1. By default **every stage runs**. Reuse is requested with `--cache` (or `--resume`, which continues a run in the
   same work directory). The label `final` is possible only when every stage ran in this run.
2. Any reused stage is `CACHE`, marks the stage and the whole run `preliminary` with the reason
   `cache hit (best-effort reuse, not proof): STAGES`, whatever the drift; `--strict-cache` makes a drifted hit a
   RUN but a plain hit still cannot be final.
3. The `gate-result/1` document is derived from the run label in one place. A reused or drifted stage is a `WARN`
   row (never `PASS`), detail `preliminary: cache hit s1; drift NAMES`. Any label other than `final` (and other than
   `failed`, which is a FAIL already, and `incomplete`, which is a NOTM already: a stage row, or, when the run was
   interrupted after every stage had a result, a run-level `NOTM` row named `run`) adds a **run-level** `WARN` row named `run`, whose detail
   is the label and its reasons: `preliminary: cache hit ...; drift ...; uncommitted changes in a repository (dirty
   tree)` or `partial: stages not run in this invocation (--from/--only): s1`. So an outside consumer (an outer
   pipeline, CI) reads `WARN`, never `PASS`, for a cache hit, drift, a dirty tree, `--from` and `--only` (exit code
   0, like any WARN). Before the files are written an invariant checks that the verdict is `PASS` only if the label
   is `final` and every stage was executed in this run; a violation is an internal error (exit 4).
4. Known gap: a *bare module* (a `.py` file or package dropped into site-packages or the user site without a
   `dist-info`) is not in the packages key. Rule 1 and 2 cover it: it can only matter on an opt-in, non-final hit.

**The rule: every input either is in the key, or is observed and surfaced; nothing is silently ignored.**
Each stage evaluation classifies the input categories (command, declared inputs, source tree, tool versions,
declared environment, other environment, program, declared `tools`, interpreter, packages, code paths, node
dependencies, path-like tokens). The probe that looks at a category sets it (`keyed`, `observed`, `absent` = probed
and not present for this stage, or `uncacheable` with a named reason) together with its **evidence**: a keyed mark
has a digest and the number of items that were hashed, an absent mark the existence check that was made, an
observed mark the names captured. Nothing is pre-filled and nothing is assigned by hand; the categories the record
covers (command, inputs, source tree, tool versions, declared and other environment) are read from what `collect`
hashed and from what `observed_env` returned. `assert_coverage` also holds the marks to facts computed independently
of the probes (a python program is never absent, node dependencies that exist are never keyed with 0 files,
observable variables are never observed as an empty list, every declared input and tool is counted). It also
binds the evidence to the key material (#58): each keyed digest is recomputed from the implicit key that went into the
record and compared; the installed-packages hash is asked of the interpreter once more, the `node_modules` files and
their signatures are recounted without the probe's helpers, the declared inputs and the environment slice are hashed
again, and the record's digest must change when its inputs, command, environment, tools or implicit key change. A
mutant that zeroes, drops or fakes one of these (well-formed evidence that is not the key's) is an internal error with
the reason `input coverage broken`. Not yet bound: the `code_paths` digest (PYTHONPATH and `.pth` entries) and inputs
above 32 MiB (only the shape of their hash is checked). `keying.assert_coverage`
checks that at the end of every key evaluation, including the upstream check of `--from` / `--only` and dry runs (a
category no probe set, or one without a reason, is an internal error, exit 4; the tests remove each probe in turn
and expect it). Keyed inputs decide
CACHE or RUN. Observed inputs are stored next to `run.json` (`observed.json`, per-name hashes, no values) and
compared on a cache hit: any difference makes the stage `CACHE (drift: NAMES)` and the whole run `preliminary`
(never a final PASS); `--strict-cache` turns the drift into a RUN. An observation record that is missing counts as
drift. Observed: every environment variable that is not keyed, except this minimal documented volatile set
(`keying.OBSERVE_SKIP`): ids of sessions (`CLAUDE*`, `*SESSION*`), pids, working-directory and prompt/terminal
details (`PWD`, `OLDPWD`, `SHLVL`, `_`, `PROMPT`, `PS1`, `PS2`, `LINES`, `COLUMNS`, `TERM*`, `WT_*`, `VSCODE_*`, `SSH_*`),
shell identity (`MSYSTEM`, `SHELL`, `EXEPATH`, `PSMODULEPATH`, `ORIGINAL_PATH`, `COMP_WORDBREAKS`, and the measured
Git Bash / PowerShell noise `GCM_INTERACTIVE`, `GIT_ASKPASS`, `GIT_TERMINAL_PROMPT`, `NO_COLOR`, `PATHEXT`,
`PLINK_PROTOCOL`, `PSEXECUTIONPOLICYPREFERENCE`), temp locations, the lock handoff variables and secrets.
**`env_ignore` silences the observation as well as the key** (an explicit, documented choice). Observed hashes are
salted with a random per-work-directory salt (`.pipeline/observed.salt`). A clean RUN re-records the observation, so
drift is not sticky. `PATH` and `HOME` are observed, so a switch between two shells shows up as
drift; the table names the variables, never the values.

The key of a stage is the `digest` of its provenance record (`collect`): sha256 of the declared inputs, the
verbatim command, the tools (Python, numpy, MuJoCo, warp, ffmpeg, node, `render_qa`, plus `python`, `blender`,
`ffmpeg` from `[pipeline]`), the lock files, the git state of `repo` (and `studio_repo`) **including the content of
uncommitted changes**, the platform, and the additions below. A stage is CACHE when all of these hold:

1. `.pipeline/state.json` has a PASS or WARN entry with the same stage definition and the same digest;
2. `.pipeline/stages/NAME/run.json` is valid (its digest is re-checked) and has the same digest;
3. the declared outputs exist and hash to the recorded values.

A hit skips the stage and never takes the GPU lock. A hit may carry a **drift** label (rule above). The key is made of content hashes, so if a rebuilt stage
produces identical bytes, the next stage is still a hit.

Cache safety (issue #46):

* **A1 undeclared files.** Every path-like token of the command (absolute, `./` `../` `~`, drive prefixed, with a
  backslash, existing on disk; also `--opt=PATH`, `-iPATH`, `NAME=PATH`) must be a declared input or output, or a
  **file** that git sees in `repo` / `studio_repo` (tracked, or untracked and not ignored: its content is in the
  source tree hash). Otherwise the stage is **not cacheable**: it always runs and the table says `NOT CACHEABLE`
  and why. With `hash_undeclared = true` an existing undeclared file is hashed into the key instead (`implicit`).
  **A directory token is never covered by the source-tree hash** (git-ignored files inside it would not be in it):
  it makes the stage not cacheable unless `hash_undeclared = true`, which hashes the names and contents of every
  file below it, ignored ones included. A path that does not exist is always not cacheable.
* **Program and interpreter.** The program (argv[0]) is resolved with the PATH the stage will really run with,
  from the stage's working directory, and the pipeline starts exactly that file (a bare `python` is not
  resolved by Windows from the parent's own directory first). A program outside the repository is fingerprinted
  (sha256, or size and mtime above 64 MiB). For a Python interpreter the version, `sys.prefix` and `sys.base_prefix`
  (two venvs are two interpreters even with identical packages), the user site and every installed distribution
  (`name==version` plus the hash of its `RECORD` file and the size and mtime of every file it lists, so a file patched
  in place counts; the interpreter is asked the way the stage runs it, so the user
  site is probed like site-packages) are part of the key, so `pip install -U` and a rebuild with the same version are a
  miss. A distribution without a `RECORD` is keyed by the files of its top-level packages, or, if there are none,
  the stage is not cacheable and says which distribution. Code reached through a `.pth` file or an editable install
  (`direct_url.json`) outside the repositories is treated like `PYTHONPATH`: not cacheable unless `hash_undeclared`
  hashes that tree. If the query fails the stage is not cacheable.
* **`PYTHONPATH`.** It is part of the environment key. An entry outside the repositories makes the stage not
  cacheable (its module code is not keyed) unless `hash_undeclared = true`, which hashes the entry's tree.
* **A2 environment: an explicit allow set.** Only these variables are keyed, hashed with their values into
  `env_sha256` (unset differs from empty; only the hash is stored): (1) every variable of the stage's own `env`
  table; (2) the names or `PREFIX*` patterns in `env_allow` (pipeline and stage level); (3) the built-in list
  `keying.BUILTIN_ENV`: `OMP_*`, `OPENBLAS_*`, `MKL_*`, `NUMEXPR_*`, `VECLIB_*`, `MUJOCO_*`, `PYOPENGL_*`, `CUDA_*`,
  `CUBLAS_*`, `WARP_*`, `PYTHONHASHSEED`, `PYTHONPATH`, `PYTHONHOME`, `PYTHONOPTIMIZE`, `PYTHONUTF8`, `AUDIT_*`,
  `STUDIO_*`, `RENDER_*`, `SDL_VIDEODRIVER`, `LIBGL_ALWAYS_SOFTWARE`, `GALLIUM_DRIVER`, `__GL_*`, `VK_*`, `TZ`,
  `SOURCE_DATE_EPOCH`, `PYTHONUSERBASE`, `PYTHONNOUSERSITE`, `FFMPEG`, `BLENDER_*`, `JAX_*`, `XLA_*`. `env_ignore` removes names from (2) and (3). From (3), `STUDIO_GPU_LOCK_HELD`,
  `RENDER_QA_GPU_LOCK`, `RENDER_QA_CONFIG`, `RENDER_QA_WORK_DIR` and anything with `TOKEN`, `SECRET`, `PASSWORD`,
  `CREDENTIAL` or ending in `_API_KEY` are never keyed (name them in `env_allow` to force it).
  **Everything else is observed, not keyed** (see the rule above): agent session ids, sockets, tokens, shell and
  terminal details differ between two sessions or between Git Bash and PowerShell without changing what a command
  computes, and keying the whole environment made every GPU result miss across sessions. A stage that depends on
  another variable (`LC_ALL`, `NODE_ENV`, `DEBUG_OVERLAY`, ...) must name it in `env_allow`; until then a change
  of it is reported as drift and is never a silent CACHE.
* **`PATH` and declared `tools`.** `PATH` is not keyed as a value. What it selects is keyed through the resolved
  program, the installed packages of an interpreter and the manifest's `tools` list (pipeline and stage level):
  each declared tool is resolved on the stage's PATH at run time and keyed by resolved path, file sha256 and the
  hash of its `--version` output (when it answers). The version is asked once per file content
  (`.pipeline/tool_versions.json`) and never in a dry run. A tool that cannot be found or read makes the stage not
  cacheable. So `ffmpeg` 6 to 7 behind the same name is a miss for a stage that lists it, and drift otherwise.
* **Unreadable directories.** `hash_undeclared` walks fail closed: a subdirectory that cannot be read makes the
  stage not cacheable and names it (relative to the hashed directory), instead of leaving it out of the hash.
* **Node dependencies.** A command that runs a node program (`node`, `npx`, `npm`, `bun`, ...) or has a script
  argument (`.mjs`, `.cjs`, `.js`, `.ts`, ...) is probed for `node_modules` directories upwards from the stage
  directory and from each script's directory. Their content is keyed by relative name, size and mtime of every file
  (a git-ignored dependency counts; measured on a studio tree of 18k files: 0.3 s warm, about 3 s with a cold disk cache). A tree that cannot be
  read or has more than 400,000 files makes the stage not cacheable and says so.
* **Spellings of one path (#46).** Absolute tokens and path-like relative tokens (`./a/../b`, `a\b`, an existing
  relative file) are resolved with `realpath` (links, `..`, 8.3 short names), written with forward slashes, folded to
  lower case on Windows and made relative to the repository root, so one file has one key. `..` after a link is not
  collapsed lexically. `~...` tokens stay as written.
* **A3 verbatim command.** `-o` / `--out` values are part of a stage command's key. The dropping of the run.json
  path applies only to provenance's own argv (`provenance record -o run.json`).
* **A4 dirty tree.** Uncommitted changes are inside the key, so a dirty run is cacheable, but its result is labelled
  `preliminary`. `final` needs every stage PASS or CACHE of PASS, nothing skipped, no warning and a clean tree.
  Files that a stage writes into the repository must be declared outputs (they are excluded from the tree hash;
  undeclared ones make the tree dirty and change the next key). Outside a git repository nothing is cached.

## `--cache`, `--resume`, `--from`, `--only`, `--no-cache`, `--dry-run`

* Plain run: every stage runs. `--cache`: a stage whose key matches a recorded PASS is reused (best-effort; the run
  is then `preliminary`). `--strict-cache`: a hit with drift runs the stage too.
* `--resume`: continue a run in this work directory with the same reuse as `--cache`: **every stage's key is recomputed now**, so a
  stage whose source, environment, tools or inputs changed since the interrupted run re-runs. It is never weaker
  than a plain run (a stage that was killed is `RUNNING` in `state.json` and never trusted).
* `--from S` / `--only S`: other stages are SKIP. The stages a selected stage depends on are verified by
  **recomputing their keys now**: each must still be a cache hit (same key, same outputs on disk). A stale one
  is exit 2 (`stale upstream: stage 'x': ...`) and nothing runs: run it first or run without `--from` / `--only`.
  The label is `partial`.
* `--no-cache` runs everything (the default; it cannot be combined with `--cache` or `--resume`, exit 2). `--dry-run` prints CACHE/RUN per stage and changes
  nothing.

## Atomic outputs

* A stage writes `{out:NAME}` (a temp file next to the final path). After the command and its gate file passed, the
  temp files are flushed and renamed. Until then the final name holds the older file or nothing.
* `state.json`, `run.json`, the table files and the gate result are written with a temp file, fsync and rename.
* A crash or kill (also `taskkill /F`) leaves at most temp files named `*.<12 hex>.partial.*`, never a half output
  under a final name; the next start removes them. Catchable stops (Ctrl+C, Ctrl+Break, SIGTERM, SIGHUP) remove
  them at once, end the stage's process tree and release the GPU lock.
* `atomic = false` lets a command write the final path itself. The old file is moved to `.pipeline/stale/NAME/`
  before the run and again if the stage does not pass; the table notes it. Use it only for tools that cannot write
  elsewhere.
* The pipeline deletes only its own `*.<12 hex>.partial.*` files. Everything else is moved: stale outputs to
  `.pipeline/stale/NAME/`, and that folder's leftovers to `.pipeline/_eski/NAME-<id>/` when the stage runs again.
* A stage that is killed is recorded as `RUNNING` in `state.json` and is never trusted.

## GPU lock

The GPU lock is **opt-in** (see [CONFIG.md](CONFIG.md)). A `lock = "gpu"` stage takes the engine lock
(`render_qa.gpu_lock`, the same directory as `gpu-run`) only when a folder is set: `--gpu-lock DIR`,
`RENDER_QA_GPU_LOCK` or `[paths] gpu_lock`. With none of them the stage runs **unlocked**: it does not wait, does
not fail, and is still run as a tracked process tree with the same exit codes, timeout and gate handling; the stage
carries a note ("GPU lock: not opted in ...") because timings can be noisy when other jobs share the GPU. A lock
folder that cannot be created makes the stage NOTM ("GPU lock could not be set up"; the command did not run), never
an unlocked run. Opted in, it retries every `--lock-wait` seconds up to
`--lock-max-wait`; then the stage is NOTM ("GPU lock not acquired") and the lock of the other holder is left alone.
The command runs as a tracked process tree, so the lock is not reclaimed while any of its processes runs. The lock
is released after success, failure, timeout and catchable signals.

**Nested use.** The stage command is told that the lock is already held: the owner text carries `[NONCE]` and the
child environment has `STUDIO_GPU_LOCK_HELD=<absolute lock dir>|NONCE` (the contract of the studio's
`gpu_lock_run.py` and `gpu_lock.mjs`). `gpu-run` (and so `gpu_lock_run.py`) inside a stage sees that the lock is
held by its parent and does not wait for it. The variable is not part of the cache key.

The child is believed only if it **descends from the lock holder**: the parent chain of the process must contain the
owner (or a recorded tree process) with the same pid and start time (a record without a start time never matches:
pid alone is not proof), so a nonce copied out of the world-readable
`owner.json` by an unrelated process does not bypass the lock. `gpu-run` follows the same contract in both
directions: it puts `[nonce]` in its owner text and `STUDIO_GPU_LOCK_HELD` in its children's environment, and it
does not take a lock that an ancestor holds (it then says so instead of "lock released"); `pipeline-run` does the
same for a GPU stage. `blender-run --gpu-lock` honours it too: under a lock held by an ancestor it takes nothing and runs Blender with no lock
record (the ancestor records the process tree). `held_by_ancestor(require_ancestor=False)` skips the descent check and is
for compatibility and tests only; if the ancestor chain cannot be read (access denied, process gone, no start time
recorded) the lock counts as not inherited and the process waits normally. The studio wrapper's own check is separate
(see the follow-up issue).

## Files

`.pipeline/` in the work directory (default: the manifest directory; add it to `.gitignore` or leave it: it is
excluded from the source-tree hash): `state.json`, `stages/NAME/run.json`, `stages/NAME/gate.json` (failed
stages), `logs/NAME.log`, `table.md`, `table.json` (`pipeline-table/1`), `gate-result.json` (`gate-result/1`, ids
`PL01...`), `pipeline.lock` (one run per work directory), `stale/NAME/` (outputs moved aside; leftovers of an earlier run are moved to `_eski/`, never deleted).
A second OS lock on the manifest and on every output path (under the engine's state directory) refuses two runs
with different `--work` directories on the same files (exit 3). Those lock files always live in `pipeline-locks/` in the per-user state directory, whatever the GPU lock setting is (they are not the GPU lock); ones untouched for 30 days and not held are
moved to `pipeline-locks/_eski/`.

## Privacy of the table files

`table.md`, `table.json` and `gate-result.json` are meant to be shared. Text taken from errors and details has the
home directory replaced by `~`, any other absolute path reduced to its last part, and the user name replaced by
`<user>`. Logs under `.pipeline/logs/` are the stage's own output and are not rewritten.
