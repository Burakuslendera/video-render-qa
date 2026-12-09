# Configuration

The Python tools (`python/`) read settings in this order; the first hit wins:

1. command-line flag of the tool
2. environment variable (`RENDER_QA_*`)
3. config file: `$RENDER_QA_CONFIG` (an error if that file does not exist), otherwise the first
   `render-qa.toml` found in the current directory or a parent directory, up to and including the
   repository root (the first directory that contains `.git`)
4. built-in default

No machine-specific path is built in. Relative paths from the config file are resolved against the
directory of that file, so every subdirectory sees the same paths (in particular the same GPU lock folder, when you opt in).
Relative paths from environment variables and the defaults are resolved against the current directory.

## Settings

| Setting | Env variable | Config key | Default |
| --- | --- | --- | --- |
| GPU lock directory (opt-in) | `RENDER_QA_GPU_LOCK` | `paths.gpu_lock` | **none: no lock is used** (see "GPU lock: off by default" below) |
| Work directory (seek-parity stills, sequences) | `RENDER_QA_WORK_DIR` | `paths.work_dir` | `out/render-qa` |
| Font directory for PNG charts | `RENDER_QA_FONT_DIR` | `paths.font_dir` | none: Pillow's built-in font |
| Font file names | - | `fonts.regular`, `fonts.bold` | `JetBrainsMono-Regular.ttf`, `JetBrainsMono-Bold.ttf` |
| Remotion project for seek-parity | `RENDER_QA_REMOTION_PROJECT` | `seek_parity.project` | `.` |
| npx program for seek-parity | `RENDER_QA_NPX` | - | `npx.cmd` / `npx` on `PATH` |
| ffmpeg program for the tools that decode video (ffprobe is taken from the same folder when it is there) | `RENDER_QA_FFMPEG` | `paths.ffmpeg` | `ffmpeg` on `PATH` |
| Job marker (set by `gpu-run` for its commands; never set it by hand) | `RENDER_QA_JOB` | - | unset outside `gpu-run` |
| Blender executable (blender-run) | `RENDER_QA_BLENDER` (`PHYSANIM_BLENDER` is also read) | `[blender] exe` | `blender` on `PATH` |
| Remotion `--gl` | - | `seek_parity.gl` | `angle` |
| Remotion `--chromium-flags` (JSON object) | `RENDER_QA_CHROMIUM_FLAGS` | `seek_parity.chromium_flags` (string or table) | `{"force_high_performance_gpu":true}` |
| Frames seek-parity checks | - | `seek_parity.frames` (comma-separated) | `29,1,15`: seek forward, back, then into the middle |
| Frame rate used to report seek times | - | `seek_parity.fps` | `30` |
| Palette for color-check palette mode | - | `color_check.palette` (table name = "#RRGGBB") | none (pass `--palette` or `--region`) |
| ffmpeg filter that converts RGB to YUV in your encode chain (color-check `--channel-threshold auto`) | `RENDER_QA_COLOR_ENCODE_FILTER` | `color_check.encode_filter` | `scale=out_color_matrix=bt709:out_range=tv` |
| Extra keys whose lists head-angle-error never uses as the trajectory | - | `head_angle.ignored_keys` (list) | none (built-in: events, contacts, markers, keyframes) |
| Input JSON key renames | - | `input.key_aliases` (table old = "new") | none |
| Config file location | `RENDER_QA_CONFIG` | - | `render-qa.toml` here or in a parent directory, up to the repository root |

## GPU lock: off by default, opt-in

**Default: no lock.** With no lock setting every job runs without the GPU lock: it does not wait, does not fail
and does not warn, and any number of jobs may use the GPU at the same time. That is an accepted mode, not an
error. There is no built-in lock folder (an earlier per-user default folder turned the lock on by itself and was
removed).

**What counts as "set"** (the lock is used only then):

1. `gpu-run --lock DIR` or `pipeline-run --gpu-lock DIR` (a flag names the folder), else
2. the environment variable `RENDER_QA_GPU_LOCK`, else
3. `paths.gpu_lock` in `render-qa.toml`.

A `render-qa.toml` that is not valid TOML (or cannot be read) is **exit 3** with one line on stderr and nothing run, for every tool; the file is never skipped and defaults are never used instead.

A blank value (empty or only spaces) counts as not set. A `paths.gpu_lock` that is not a string is an error
(exit 3), never silently "no lock". The first hit wins. Relative paths: see above.

**Tools that take a flag.** `blender-run --gpu-lock` and `resource-sampler --gpu-lock` mean "I want the lock": they
need a folder from (2) or (3) and exit 3 without one (nothing runs). `blender-run` writes a FAIL envelope
for that case when given `-o`; `resource-sampler` writes no `measurement.json` (and no `gate-result.json`) at all,
it only prints the reason on stderr. Without the flag they run unlocked. `seek-parity` and `pipeline-run` (`lock = "gpu"` stages)
take the lock only when a folder is set; `seek-parity --no-lock` switches it off even then. `gpu-run` with no folder
runs its commands unlocked and prints one calm line saying so; exit codes, 127 and the tracked process tree are
the same as with the lock.

**Opted in, the lock behaves as before:** one holder per folder, stale detection, nesting through
`STUDIO_GPU_LOCK_HELD` (the holder also hands its folder to its children in `RENDER_QA_GPU_LOCK`), exit 75 when it
is not acquired within the wait. New: a lock folder that cannot be created (a file in the way, no permission, disk
full) or a lock path that is a file is **exit 3** with nothing run, never a hang and never an unlocked run.

For agents and checkouts that should exclude each other, set the same `RENDER_QA_GPU_LOCK` (or the same
`paths.gpu_lock`) everywhere. Note: with only the environment variable or the config key set, `blender-run` and
`resource-sampler` still run unlocked; they take the lock only when given their own `--gpu-lock` flag (which then
uses that folder). Pass `--gpu-lock` to them for Blender and sampler runs that must exclude other GPU jobs.

**WebGL adapter check (seek-parity).** Every Remotion call runs with `--log=verbose` (unless `--remotion-arg=--log=...` chose a
level) and the `GL_ADAPTER <renderer>` lines the scene prints are read from the log slice of that call. With the GPU expected
(the default), a software adapter (SwiftShader, llvmpipe, Microsoft Basic Render Driver ...) or two different adapters in one
run (for example the sequence on the card, a still on SwiftShader) is a FAIL; an adapter that cannot be verified (no line, a
masked or generic name) is NOTM (exit 1, `result` `NOTM`, never PASS); this applies per call, so a still that prints no
line is NOTM even when the sequence proved the card (a sequence that is not rendered because of `--sequence-dir` is exempt). Software is accepted only when asked for explicitly:
`--gl swangle|swiftshader`, or `disable-gpu` in the Chromium flags. `--allow-unverified-gl` accepts a missing or masked adapter with
a recorded warning (for scenes that print no adapter); it never excuses software or mixed adapters. The envelope records
`data.adapters` (per call) and `data.gl_check`. A scene that is not channel-studio must print the line itself, for example
`console.log('GL_ADAPTER ' + <unmasked renderer>)` once per canvas.

**Machine load (resource-sampler).** A noisy machine never passes silently.

| Situation | Result | Exit | Command started |
| --- | --- | --- | --- |
| clean before and during the run | `PASS` | 0 | yes |
| noisy or unknown before the run, no `--allow-busy` | `NOTM` | 1 | **no** |
| clean before, noisy or unwatched during the run, no `--allow-busy` | `NOTM` | 1 | yes (result is NOTM) |
| noisy or unknown, with `--allow-busy` | `WARN` | 0 (gate-result/1: WARN is exit 0) | yes |
| `--no-machine` (label `unknown`) | `NOTM`, with `--allow-busy` `WARN` | 1 / 0 | no / yes |
| command exits non-zero or yields no frame events | `FAIL` (whatever the machine did) | 1 | yes |

`summary --strict` follows the same convention: `WARN` passes (and is named on stderr), `FAIL`, `NOTM` and
"not measured" do not. The record is `data.machine_load` in `measurement.json` and `RS01.detail.machine_load` in
`gate-result.json` (see [GATE_RESULT.md](GATE_RESULT.md)); `samples.csv` has `cpu_external_pct`,
`ext_gpu_engine_pct`, `ext_gpu_vram_mb`, `ram_used_pct`, `ram_available_mb`, `ram_external_mb` per sample. Label
`noisy` beats `unknown` (a known-busy machine is busy whatever else is missing).

The limits were written down before any run was looked at ("pre-registered") and are the `LOAD_*` / `PRE_*`
constants of `render_qa.machine`; the record's `thresholds` repeats them:

| Limit | Value | Reason |
| --- | --- | --- |
| external CPU, % of all cores | > 20 | unchanged from `machine-idle`; not loosened. The before-check reads a 2 x 1 s window and the **worst** reading counts, so it is never looser than the old single reading |
| external GPU engine use, % | > 20 | unchanged limit. What is measured, exactly: per adapter and engine type (3D, Copy, VideoDecode, Compute_0 ...) the processes outside the measured tree are summed (capped at 100) and the busiest type counts; when nvidia-smi's system wide `utilization.gpu` is readable, the value is at least that reading minus the tree's own busiest engine type, so a load split over several types is not under-counted. Without PDH (Linux) the outside load cannot be separated |
| RAM | > 90% used or < 2048 MB available | paging distorts timings; system wide, because pressure from any source (also the measured tree) does |
| during the run | time-weighted mean above the limit, or above it for 2 s in a row (and 2+ samples) | one spike (an antivirus scan tick) is recorded but does not decide; a sustained load does. RAM pressure: more than half the run, or 2 s in a row |
| coverage | watched time / command time >= 0.9, and at least one full sample | the CPU and PDH baselines are reset when the command starts, so the first row covers no command time and is not judged; the last, partial interval is measured, and the tree's CPU in it comes from the Windows job object's accounting (user + kernel time of every process the job held, also the ones that already ended). Without a job (`--no-job`, non-Windows, or the job could not be read) the tree counts as 0 in that interval, so the external share can only be over-, never under-estimated (toward NOTM). A command too short to be watched is `unknown`, never clean |
| unknown | GPU unreadable, PDH failed or missing while the GPU is watched, GPU not watched (`--no-gpu`) on a machine not shown to be GPU-less, coverage too low, no sample taken, `--no-machine`, machine check raised | an unreadable or unwatched value is never read as 0% |

`--no-gpu` only stops the sampling of the measured tree (nvidia-smi reader, PDH tree columns). The machine's GPU is
still read before the run, so a busy GPU stays a blocker. During the run an unwatched GPU is `unknown` (NOTM, WARN with
`--allow-busy`), unless the absence of a GPU is itself measured: nvidia-smi is missing or lists none AND the adapter
list is empty (Windows DXGI without the Basic Render Driver; Linux a `/sys/class/drm` that exists but has no `card*`). A DXGI enumeration error other than "no more adapters", or a Linux box without `/sys/class/drm`, is `unknown`, not "no adapter". Then the label can be
`clean` and the record says `gpu: absent` with the evidence (`during.gpu_presence`). Every summary line says
`GPU watch watched | absent | not watched`, and the `summary` table has a "GPU watch" column.

The phase split is its own gate: RS02 is `PASS` only with a measured render phase (two or more frame events, so
`render_s` > 0 and `ms_per_frame` set). A single frame event, or none that give a phase, is `NOTM` ("phase split not
measured"); a failed command or no frame event at all is `FAIL`.

Known limits: a short-lived process in the measured tree that starts and ends between two samples is missing from
the tree's CPU, and a process seen for the first time reports 0 CPU once; both push CPU into the "external" share,
so a render that spawns many short ffmpeg/Chrome helpers can read noisier than it is (a false NOTM, the safe
direction). `summary --strict` treats `WARN` like gate-result/1 does (exit 0) and names the WARN groups on stderr;
`FAIL`, `NOTM` and "not measured" fail it.

Reference: a quiet RTX class desktop idles at about 0% GPU and a few hundred MB of VRAM; VRAM and the list of compute
processes are recorded but are not limits, because an idle desktop lists many graphics processes there. On Linux the
per-process split of GPU load is not available (no PDH): with the GPU watched the label is `unknown` there, and the
result NOTM, unless `--allow-busy` is given (the result is then WARN) or no GPU is present.

**Measurements on a shared GPU.** Render time, frame-hash comparisons (seek-parity), solver timing and other
determinism measurements can be noisy when several jobs share the GPU. A result should say whether it ran under
concurrent load: the JSON of `blender-run` and `seek-parity` records `gpu_lock_mode` (`held`, `inherited` or `off`),
the machine record has `gpu_lock_folder` (the lock folder's name, never its location; null = no lock opted in) and the GPU utilisation before the run
(`resource-sampler` also watches the CPU, GPU and RAM load of other processes during the run and records it as
`machine_load`, see "Machine load" below), and a `pipeline-run` stage that ran unlocked carries a
note. Absence of the lock is not evidence of a quiet machine: when timing matters, opt in to the lock or check
that nothing else runs.

`input.key_aliases` lets head-angle-error and audio-sync read files written with other key names
(for example by an exporter in another language) without converting them. Renames apply to every
object key in the loaded JSON; an existing key with the new name is never overwritten.

## color-check channel limit

`--channel-threshold` is `auto` by default, or an integer (a fixed limit; the old default was 1).

- **Lossless PNG:** limit 1.
- **Video:** each expected color is encoded as a flat patch with the encode filter above (RGB to yuv420p, lossless, so it equals qp0)
  and decoded with the checker's own decode filter. `limit = max(1, realized)`, where `realized` is the largest channel
  difference that chain produces. The **floor**, the best any 8-bit Y'CbCr code triple can reach for that color, is computed
  with a float model and reported next to it (`reachable.floor`, `reachable.realized`).
- When `realized > floor`, the chain loses codes to rounding. The JSON (`data.notes`) and the summary then carry an
  `encoder_rounding_loss` note per color; adding `flags=accurate_rnd+full_chroma_int` to the `scale` filter usually brings
  the chain down to the floor. Set `encode_filter` to the filter your pipeline really uses; a looser filter loosens the gate.
- If the encode filter's `out_color_matrix`/`out_range` contradicts the decode settings (`--matrix`, `--range`, tags),
  or `realized` is more than 2 above the floor, the probe would only measure that mismatch. The limit then stays 1 and
  an `encode_decode_mismatch` note is emitted. A filter ffmpeg rejects stops the run with a message instead of a traceback.
- Videos that are not 8-bit yuv420p get limit 1 and a note (the probe does not model them).

## Example `render-qa.toml`

```toml
[paths]
gpu_lock = "../.locks/gpu"          # OPT-IN: relative to this file; shares one lock between sibling projects (omit it: no lock)
work_dir = "out/render-qa"
font_dir = "assets/fonts"

[seek_parity]
project = "."
gl = "angle"
chromium_flags = { force_high_performance_gpu = true }
frames = "29,1,15"

[color_check]
encode_filter = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"

[color_check.palette]
background = "#FFFFFF"
ink = "#202020"

[input.key_aliases]
pos = "position"
```

## External programs

- `ffmpeg` and `ffprobe` on `PATH` (video inputs, 16-bit PNG hashing).
- `npx` on `PATH` and a Remotion project (seek-parity). `--chromium-flags` needs Remotion 4.0.543 or newer;
  for older versions pass `--chromium-flags '{}'`. On Windows `npx` is a `.cmd` file run through cmd.exe;
  seek-parity rejects arguments containing `% & | < > ^` because cmd.exe would rewrite them.
- `nvidia-smi` (optional; resource-sampler and machine-idle GPU readings). Per-process GPU memory uses
  Windows PDH counters and is skipped elsewhere.
