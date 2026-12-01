# Configuration

The Python tools (`python/`) read settings in this order; the first hit wins:

1. command-line flag of the tool
2. environment variable (`RENDER_QA_*`)
3. config file: `$RENDER_QA_CONFIG` (an error if that file does not exist), otherwise the first
   `render-qa.toml` found in the current directory or a parent directory, up to and including the
   repository root (the first directory that contains `.git`)
4. built-in default

No machine-specific path is built in. Relative paths from the config file are resolved against the
directory of that file, so every subdirectory sees the same paths (in particular the same GPU lock).
Relative paths from environment variables and the defaults are resolved against the current directory.

## Settings

| Setting | Env variable | Config key | Default |
| --- | --- | --- | --- |
| GPU lock directory | `RENDER_QA_GPU_LOCK` | `gpu_lock` in the per-machine `machine.json` (not `render-qa.toml`) | per-user state dir: `%LOCALAPPDATA%/render-qa/gpu.lock` (Windows), `$XDG_STATE_HOME/render-qa/gpu.lock` or `~/.local/state/render-qa/gpu.lock`. See "GPU lock folder" below |
| Work directory (seek-parity stills, sequences) | `RENDER_QA_WORK_DIR` | `paths.work_dir` | `out/render-qa` |
| Font directory for PNG charts | `RENDER_QA_FONT_DIR` | `paths.font_dir` | none: Pillow's built-in font |
| Font file names | - | `fonts.regular`, `fonts.bold` | `JetBrainsMono-Regular.ttf`, `JetBrainsMono-Bold.ttf` |
| Remotion project for seek-parity | `RENDER_QA_REMOTION_PROJECT` | `seek_parity.project` | `.` |
| npx program for seek-parity | `RENDER_QA_NPX` | - | `npx.cmd` / `npx` on `PATH` |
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

## GPU lock folder

The GPU lock is on by default for every tool that uses the GPU (`gpu-run`, `blender-run`, `resource-sampler`,
`seek-parity`, `pipeline-run` GPU stages, and the studio scripts). Nothing has to be configured: with nothing set the
per-user default folder is locked. **One machine, one folder**: every entry point resolves it with the same rule, so
two processes never take different folders by accident. This is the one place the rule is written down.

Resolution order (first hit wins; engine Python `render_qa.lock_path`, studio Python tools (they use the engine
resolver) and studio Node `scripts/gpu_lock_path.mjs` all follow it):

| # | Source | Where | `source` in the output |
| --- | --- | --- | --- |
| 1 | explicit argument | `--gpu-lock DIR` (pipeline-run), `--lock DIR` (gpu-run), `lock=` in code | `arg` |
| 2 | environment | `RENDER_QA_GPU_LOCK` (empty counts as unset) | `env` |
| 3 | per-machine config | `gpu_lock` in `machine.json`: `%LOCALAPPDATA%/render-qa/machine.json` (Windows), `$XDG_CONFIG_HOME/render-qa/machine.json` or `~/.config/render-qa/machine.json` (Linux, macOS) | `machine-config` |
| 4 | per-user default | `%LOCALAPPDATA%/render-qa/gpu.lock` (Windows), `$XDG_STATE_HOME/render-qa/gpu.lock` or `~/.local/state/render-qa/gpu.lock` | `default` |

`machine.json` is `{"gpu_lock": "<absolute folder>"}`. Put it on every machine that shares one GPU between several
users or checkouts and wants a folder other than the default (for example on another drive), so that processes started
without `RENDER_QA_GPU_LOCK` still use it.

Rules:
- Values from the environment and from `machine.json` must be absolute. A relative lock folder depends on the current
  directory, which is how two processes end up with two locks; it is an error (exit 3), never a guess.
- A `machine.json` that exists but is unreadable, not a JSON object, or has a bad `gpu_lock` is an error (exit 3). It is
  never skipped.
- `paths.gpu_lock` in `render-qa.toml` and `gpuLock` in the studio's `studio.local.json` are **no longer sources**
  (they depend on where a process was started). If one is still set and names another folder than the resolved one, the
  run stops with exit 3 and says what to do; if it names the same folder it is harmless.
- The resolved folder and its source are written to the lock's `owner.json` (`lock_path`, `lock_source`), printed once
  on stderr (`[lock] GPU lock <folder> (source: env)`), and recorded in the JSON of `blender-run`, `resource-sampler`,
  `seek-parity` and `machine-idle`. `python -m render_qa.lock_path` prints the resolution.
- Opting out: `blender-run --no-gpu-lock`, `resource-sampler --no-gpu-lock`, `seek-parity --no-lock`, only for a caller
  that already holds the lock; a warning is printed. There is no silent unlocked path: a lock folder that cannot be
  resolved or created stops the run (exit 3), a timeout is 75.
- A parent that holds a lock (`STUDIO_GPU_LOCK_HELD`) is honoured; if a live parent holds a lock under another folder
  than the child resolved, the child stops (exit 76).

Split detection: every live lock holder writes a small record to `<state dir>/gpu-locks-active/` (always the same
per-user place, whatever folder it locked). A process that starts and finds a live holder under another folder has
found a split (two folders, no mutual exclusion). If its own folder came from the default or `machine.json` it stops
(exit 76) and names the other folder and how to fix it; if it came from `arg` or `env` (a deliberate choice, e.g. a test)
it prints a warning. `machine-idle` lists a split as a blocker. Detection covers the same user on the same machine.

The studio Node resolver and the engine resolver are tested against the same golden vectors
(`python/tests/data/lock_path_vectors.json`).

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
gpu_lock = "../.locks/gpu"          # relative to this file; shares one lock between sibling projects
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
