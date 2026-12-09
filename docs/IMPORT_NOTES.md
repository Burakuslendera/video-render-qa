# Import notes (milestone 1)

The Python tools under `python/` were imported from an in-house measurement package and translated to
English. This file records what changed in behavior, which known bugs were fixed (during the import and
after an independent review), and how the old coverage maps to the new tests. The legacy command, flag
and key names are not listed here; files written with legacy key names can still be read through
`[input.key_aliases]` (see [CONFIG.md](CONFIG.md)).

## Tools

| Legacy tool | New command | Module |
| --- | --- | --- |
| legacy tool A (with a compare subcommand) | `frame-hash` (`hash`, `compare`) | `render_qa.frame_hash` |
| legacy tool B | `seek-parity` | `render_qa.seek_parity` |
| legacy tool C | `resource-sampler` | `render_qa.resource_sampler`, `render_qa.pdh_gpu`, `render_qa.winjob` |
| legacy tool D | `audio-sync` | `render_qa.audio_sync` |
| legacy tool E | `color-check` | `render_qa.color_check` |
| legacy tool F | `cut-jump` | `render_qa.cut_jump` |
| legacy tool G | `head-angle-error` | `render_qa.head_angle` |
| legacy tool H | `summary` | `render_qa.summary` |
| legacy tool I | `machine-idle` | `render_qa.machine` |
| shared helpers | - | `render_qa.common`, `render_qa.config`, `render_qa.gpu_lock` |

Every flag, JSON key and result value was translated. Results are `PASS` / `FAIL` / `INFO`; exit codes are
0 = PASS (or INFO), 1 = FAIL. The envelope keys are `tool`, `version`, `measured_at`, `command`,
`groups`, `result`, `summary`, `criterion`, `machine`, `data`. `groups` used to be a fixed list of numbered
contract parts and is now free-form labels. The legacy shell wrappers were not ported (they sourced a
machine-specific environment); use `uv run --locked <command>` inside `python/`.

## Removed machine-specific values

| Old hard-coded value | Replacement |
| --- | --- |
| GPU lock directory on a fixed data drive | `paths.gpu_lock` / `RENDER_QA_GPU_LOCK`; the lock is opt-in, there is no default folder |
| Font directory on a fixed data drive | `paths.font_dir` / `RENDER_QA_FONT_DIR`, default Pillow font |
| Remotion project directory on a fixed data drive | `seek_parity.project` / `RENDER_QA_REMOTION_PROJECT`, default `.` |
| Work directory inside the old package | `paths.work_dir` / `RENDER_QA_WORK_DIR`, default `out/render-qa` |
| Wrapper scripts sourcing a tools environment by absolute path | not ported |
| A project palette as color-check default | no default; `--palette` or `[color_check.palette]` |
| Fixed list of contract parts in the summary | free-form `groups` + `summary --expect` |
| Project colors in charts, tests and help texts | neutral colors |
| A project-specific script name in machine-idle's process check | replaced by command-based classification |

## Known bugs fixed during the import

1. **head-angle-error read event samples as the trajectory.** The old reader returned the first
   `(t, position)` list in document order; exporters write event records (e.g. two extra event points) before
   the dense sample list, so the ball was interpolated between two event points. See "Trajectory
   selection" below for the new, strict rules. Verified with a synthetic file of the same layout.
2. **seek-parity did not forward Chromium flags (GPU selection).** Every Remotion call (sequence render
   and each still) now gets the same `--gl=<gl>` and `--chromium-flags=<JSON>` (default `--gl=angle` and
   `{"force_high_performance_gpu":true}`) plus any `--remotion-arg`. Verified with a fake runner and
   through a Windows `.cmd` shim. No real Remotion render was run.
3. **resource-sampler did not release the GPU lock when it was killed.** See "GPU lock" below.
4. **resource-sampler's Blender profile missed Blender 5.3 log lines** (`00:19.7 render | Saved: '...'`).
   The profile matches `Saved:` at the line start or after a `|` separator, and ignores mid-line text.

## Fixes after the independent review

**GPU lock** (`render_qa.gpu_lock`). The lock is a directory created with `mkdir`, holding `owner.json`
with a random `token`, the holder's pid, start time and name, and a `tree` of the processes doing the GPU
work. Writing the owner, updating the tree, breaking a stale lock and releasing all happen under a short mutex
and re-check the token there. The mutex is an OS file lock on `<lock>.mutex` (msvcrt / flock), which the
OS drops when its holder dies, so a killed process cannot leave it behind:

- a waiter breaks a stale lock only if it still carries the token the waiter saw, so two waiters can never
  both take over the same stale lock, and a slow waiter cannot delete the fresh lock of another;
- release removes the lock only if it still carries the holder's token;
- a lock is stale only when the holder **and** every process in `tree` are gone (pid reuse is detected by
  start time; when the start time is hidden by access rights, by process name);
- a directory holding only `sahip.txt` (written by the render script, the Blender runner or by hand) is held at any age and never broken automatically; remove it by hand if its writer is gone;
- an owner file that exists but cannot be read is treated as held; a lock without an owner file counts as
  held for 60 s. The creator checks, under the mutex, that the directory is still the one it created before
  writing the owner, so a creator stalled for more than 60 s never writes into or deletes a lock another
  waiter took meanwhile.

**Process tree.** resource-sampler and seek-parity (`render_qa.proctree`) start every GPU command
suspended inside a job object with kill-on-close (Windows) and keep the live process tree recorded in the
lock while it runs. If the tool is killed hard, the kernel ends the render with it, and the next job
reclaims the lock only after that tree is gone. On POSIX an orphaned render keeps the lock held until it
exits. If resuming the suspended child fails, the child and the job are ended before the error is raised.
resource-sampler's `--no-job` disables the job object.

**Acquiring.** A lock that disappears while a waiter looks at it is retried at once; a lock that was just
created and has no owner file yet is looked at again after 0.2 s. If an error or signal comes between
creating the lock directory and writing `owner.json`, the ownerless directory is removed.

**Signals.** SIGTERM and SIGHUP (POSIX) and SIGBREAK / Ctrl+Break (Windows) are turned into a normal exit,
so the measured tree is ended and the lock released. SIGKILL and Windows `TerminateProcess`
(`taskkill /F`, `os.kill(pid, SIGTERM)` on Windows) cannot be caught; they leave a lock that is reclaimed
as described above.

**Trajectory selection** (head-angle-error). It never guesses:

- `--trajectory-path a/b/c` selects one list explicitly (combining it with `--shot` is an error);
- `--shot KEY` restricts the search to the subtree under KEY; a missing KEY or one that occurs more than
  once is an error;
- lists under event-like keys (`events`, `contacts`, `markers`, `keyframes`,
  plus `head_angle.ignored_keys`) are never used;
- of the remaining lists, one under a samples-like key (`samples`, `trajectory`, `ball`, `path`) wins,
  otherwise the only one; several equally good candidates are an error naming all of them;
- the chosen list must have at least 10 samples;
- frame times are read from `scene_time`, `sceneTime` or `t`; a frame without any of them is an error.

**machine-idle.** Processes are classified by what they run, not by substrings of the command line:
`python -m manim`, `bpy` scripts, render/bake script names, a `render` subcommand, `blender -b`, headless
Chrome, `remotion render|still|benchmark`, ffmpeg. This toolkit's own processes (its package, entry points
and pytest) are never counted. Only the executable, the `-m` module and the script's file name are compared
with them, never directories or other arguments, so a checkout called `video-render-qa` neither hides
nor fakes a render. An unreadable lock is reported as held.

**Configuration.** `render-qa.toml` is searched from the current directory upwards to the repository
root; relative paths in it are resolved against the file's directory (so a relative `paths.gpu_lock`, if you opt in, is
the same lock from every subdirectory); `RENDER_QA_CONFIG` pointing to a missing file is an error.

**seek-parity.**

- `--frames` defaults to `29,1,15` (`seek_parity.frames`): seek forward, back, then into the middle.
  Frame 0 alone needs no seek and is reported as a warning; invalid lists are an error.
- Every Remotion call runs as a tracked process tree, under the GPU lock when one is opted in (see "Process tree").
- With `--sequence-dir` the existing render's flags are unknown; the report says so
  (`sequence_source`, `warnings`).
- On Windows `npx` is a `.cmd` run through cmd.exe, which expands `%VAR%` and treats `& | < > ^` as
  operators; arguments containing them are rejected instead of being changed silently. Spaces and JSON
  quotes pass through unchanged (tested through a `.cmd` shim).

**resource-sampler.** With a custom `--frame-regex` that has two or more groups, group 2 is read as the
frame total (e.g. `Rendered (\d+)/(\d+)`). Help text documents `-d/--output-dir` (there is no `-o`).

**summary.** Files that are not measurements (unreadable JSON, other JSON, missing paths) are counted and
listed (`skipped`) instead of being dropped silently. `--strict` exits 1 when a group is FAIL or not
measured, when nothing was found, or when a file was skipped.

## Other behavior changes

- resource-sampler exits 0/1 by its verdict (previously the child's exit code); `--no-gpu` skips GPU sampling.
- color-check: `--no-tag-check` disables the bt709/tv/yuv420p tag requirement for video.
- seek-parity: `--fps` (default 30) replaces a hard-coded frame rate.
- head-angle-error: `--shot` has no default.

## Tests

The old package had standalone scripts and one end-to-end script that re-ran every tool against private
render outputs; that script was not ported. The new pytest suite in `python/tests` uses only synthetic
data generated at run time:

| Old coverage | New test |
| --- | --- |
| CIEDE2000 reference pairs | `test_color_science.py` (Sharma 2005 pairs) |
| frame-hash determinism + negative test | `test_frame_hash.py` |
| color-check | `test_color_check.py` |
| cut-jump | `test_cut_jump.py` |
| audio-sync | `test_audio_sync.py` (synthesized effects with known offsets and a slowed event) |
| head-angle-error | `test_head_angle.py` (good/bad crowd dumps, delay fit, selection rules) |
| seek-parity | `test_seek_parity.py` (fake runner instead of Remotion; `.cmd` shim quoting; hard kill with a fake npx) |
| resource-sampler | `test_resource_sampler.py` (python child processes instead of renders) |
| GPU lock | `test_gpu_lock.py` (token races, stale breaking, tree records) and the sampler kill tests |
| summary, machine-idle, config | `test_summary_config_machine.py` |

Engine-to-engine comparisons and real render timings need real renders and stay out of this repository.

## Development environment

pytest is declared in the `dev` dependency group. In `python/`: `uv sync --locked --offline`, then
`uv run --locked --offline pytest` (or `.venv/Scripts/python -m pytest` on Windows, `.venv/bin/python -m pytest`
elsewhere).
