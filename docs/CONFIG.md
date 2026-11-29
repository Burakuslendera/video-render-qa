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
| GPU lock directory | `RENDER_QA_GPU_LOCK` | `paths.gpu_lock` | per-user state dir: `%LOCALAPPDATA%/render-qa/gpu.lock` (Windows), `$XDG_STATE_HOME/render-qa/gpu.lock` or `~/.local/state/render-qa/gpu.lock` |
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

The GPU lock must be the same path for every agent and checkout that shares a GPU, which is why its
default is per user rather than per repository.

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
