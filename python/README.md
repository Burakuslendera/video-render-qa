# render-qa (Python tools)

Measurement tools for code-generated video. Every tool writes the same JSON envelope and exits with
`0` = PASS (or INFO) and `1` = FAIL. `resource-sampler` also has `NOTM` (machine noisy or unverifiable, exit 1) and
`WARN` (`--allow-busy`, exit 0) and writes a gate-result/1 file, see below.

| Command | What it checks |
| --- | --- |
| `frame-hash` | per-frame pixel md5 (metadata excluded); `compare` two runs |
| `seek-parity` | Remotion `still --frame=N` vs. frame N of a sequential render |
| `resource-sampler` | process-tree memory, GPU memory, startup/render/shutdown phases of a command |
| `audio-sync` | event frames vs. peak times in the mix WAV |
| `color-check` | decoded colors vs. expected hex (CIEDE2000 + channel difference; `--channel-threshold auto` follows the encode chain, see docs/CONFIG.md) |
| `cut-jump` | color and position jump at a cut |
| `flicker-scan` | tile-based flicker scan of a video or image directory: single-frame pops with their extent (tiles, share of the frame, bounding box), global luma zigzags, static floor, tile shimmer; supports `--intended <json>` (`intended-events/1`) and `--cuts <frames>` three-way classification (`intended`, `source_cut`, `defect`) |
| `grid-shimmer` | background shimmer of a ground (grid, paper) at 540p, 720p and 1080p viewing size, events per 1000 background tile-frames; NOTM when no tile is background |
| `grid-lineprof` | sub-pixel profile of the vertical grid lines in a lossless grid-only image sequence (integral, peak and energy variation, width histogram) |
| `frame-diff` | PSNR, largest channel difference, differing-pixel extent and a heatmap between two frames or two sequences (exact match by default; the first block of golden-frame regression) |
| `insert-check` | checks a Blender insert (PNG RGBA frames plus `insert.json`) against the pinned colour and determinism contract of the 3D bridge: manifest values, frame rate and count, 8-bit RGBA files of the manifest size, no text chunks; reports the covered area per frame as information; exit 0 PASS or WARN, 1 FAIL, 2 when the manifest is missing, unreadable or not valid JSON |
| `mask-diff` | checks a placed Blender insert against the 2D layer rendered without it: exactly equal on the transparent mask, outside the insert rectangle and outside its frames; opaque and edge pixels within a level of the straight-alpha composite |
| `screen-gates` | screen content gates S01 (blank or static), S02 (ball and players in frame), S03 (ball radius in px), S05 (tone mapping vs render log), S07 (cut jump); S02/S03 read a camera dump, see docs/CAMERA_DUMP.md; supports `--intended <json>` (`intended-events/1`) for S01 `hold` and S02 `offscreen`/`cutaway`; `--words <json>` (`word-timings/1`) makes S01 flag a static window only when it is also silent; style-threshold violations (S01, S02, S03, S07) are `WARN` (exit 0) unless `--strict-style` makes them `FAIL`, see "Style thresholds and WARN" below |
| `glyph-check` | font coverage gates GL01-GL02 from a built-in `cmap` reader (TTF, OTF, TTC via `--face`; WOFF/WOFF2 refused): `--font F` (repeatable; coverage is the union, and `F#N` picks face N of a collection) must map the Turkish letters (GL01, `--no-default-set` drops it) and every non-space character of `--chars` / `--text-file` (GL02). A missing glyph is `FAIL` (exact lookup); an unreadable font is exit 2. A mapped code point does not prove a non-empty outline. See "glyph-check" below |
| `final-mux` | final-deliverable mux gates FM01-FM04: encoded frame count (`--expected-frames` / `--segments`), A/V duration alignment (`--max-av-diff-frames`), integrated loudness (`--target-lufs`, default -14 LUFS, a common streaming-platform convention and not the EBU R128 broadcast target of -23 LUFS) and true peak (`--max-true-peak`, default -1 dBTP as in EBU R128; `--lufs-tol`), and optional `INFO`-only freeze/duplicate summary (`--freeze-info`). Without `--expected-frames` or `--segments`, FM01 is `NOTM` and the run exits 1; a loudness measurement that cannot be made (no audio stream, ffmpeg failure) is FM03 `NOTM` with the reason in `detail.error`. See "final-mux" below |
| `stitch-audit` | stitching checks for sectioned renders ST01-ST06: per-section frame contract (`--sections`, `--expected-frames`), freezedetect over the concat filter at the joins (own noise floor -45 dB, not final-mux's -60 dB, which misses a freeze at a join), full-frame and per-cell (`--grid CxR`, default 12x8) duplicates at native size (a join transition is judged relative to the neighbouring motion on 8x8 blocks, or by block SSIM when nothing moves), outlier runs of 1-5 frames (`--intended events.json` excludes declared flash/pop/glitch/cut from ST04 and declared holds from ST02), source clip fps and regular duplicate pattern (`--source`, `--fps`), mean L* across each seam (measurement, `PASS` when measured). Style findings are `WARN`, `--strict` makes them `FAIL`; only the exact frame count (ST01) fails by default. Measures the encode it is given; for a borderline result measure a low-crf (about 15) native-size encode. See ../docs/THRESHOLDS.md |
| `provenance` | `record` / `check` of `run.json`: input and output hashes, tool versions, git state; stops when the recorded MuJoCo version differs (see ../docs/PROVENANCE.md) |
| `head-angle-error` | crowd head direction vs. the (delayed) direction to the ball |
| `summary` | collects envelopes into one Markdown table |
| `machine-idle` | is the machine idle enough to measure? |
| `pipeline-run` | not a check: runs the stages of a TOML pipeline manifest with an opt-in provenance-keyed cache (`--cache`), `--resume`, `--dry-run` and one result table (see [../docs/PIPELINE.md](../docs/PIPELINE.md)) |
| `gpu-run` | not a check: runs commands, holding the GPU lock only when it is opted in (see below) |
| `blender-run` | not a check: starts Blender headless with `-b --factory-startup -noaudio --python-exit-code 1`, records the Blender version, enforces a timeout (see below) |

All commands have `--help`. Configuration: [../docs/CONFIG.md](../docs/CONFIG.md).
Origin and renames: [../docs/IMPORT_NOTES.md](../docs/IMPORT_NOTES.md).
Shared gate result format (`render_qa.gates`): [../docs/GATE_RESULT.md](../docs/GATE_RESULT.md).
Screen content gates S01, S02, S03, S05, S07 (`render_qa.screen_gates`) and the camera dump they read: [../docs/CAMERA_DUMP.md](../docs/CAMERA_DUMP.md). Pass `--intended <json>` (`intended-events/1`) to declare intentional S01 `hold` windows or S02 `offscreen`/`cutaway` windows.

## Style thresholds and WARN

Every numeric threshold carries a source tag, `M` (measured, physical or standard) or `S` (style or provisional),
see [../docs/THRESHOLDS.md](../docs/THRESHOLDS.md). The intended policy is that a violated `S` threshold is a `WARN`
(exit 0) and only an `M` threshold fails by default. Today that policy is **implemented only** in the screen gates
S01, S02, S03 and S07 (and in the remotion-kit `TextFloorGuard`): there `screen-gates` reports `WARN` by default and
`--strict-style` turns the same violations into `FAIL` (exit 1). S05 is an `M` gate and always fails. Every other tool
in this package (`cut-jump`, `audio-sync`, `color-check`, `head-angle-error`, `grid-shimmer`, `final-mux`,
`flicker-scan`, `machine-idle`) still reports a violated `S` threshold as `FAIL`; they have no `--strict-style` flag.
The `S` tags there record where the number came from and that it is provisional, not a softer verdict.

```sh
uv run --locked screen-gates --video clip.mp4 --dump cam.json --only S02,S03          # style violation -> WARN, exit 0
uv run --locked screen-gates --video clip.mp4 --dump cam.json --only S02,S03 --strict-style   # same input -> FAIL, exit 1
```

## final-mux

`final-mux VIDEO [--expected-frames N | --segments N1,N2,...]` runs FM01 (frame count), FM02 (A/V duration), FM03
(loudness and true peak) and, with `--freeze-info`, FM04 (freeze and duplicate frames, always `INFO`).

- FM01 needs the frame count contract. With neither `--expected-frames` nor `--segments` it is `NOTM` and the run
  exits 1: a frame count that is not compared to anything is not a pass.
- FM03 defaults to a target of **-14 LUFS** (tolerance 1.5) and a true-peak ceiling of -1 dBTP. -14 LUFS is a
  streaming-platform convention; EBU R128 broadcast loudness is -23 LUFS, so pass `--target-lufs -23` for broadcast
  delivery. The -1 dBTP ceiling is the EBU R128 / ITU-R BS.1770 value.
- FM03 is `NOTM` when the clip has no audio stream or ffmpeg cannot measure it; `detail.error` holds the reason
  (`no audio stream` or the tail of the ffmpeg error text).

## glyph-check

`glyph-check --font F.ttf [--font G.ttf] [--chars TEXT] [--text-file T.txt] [--face N] [--no-default-set]` reads the
`cmap` table with a small built-in parser (no fontTools) and checks that the fonts map the characters a render needs.
GL01 requires the Turkish set (c-cedilla, g-breve, dotless i, dotted I, o-umlaut, s-cedilla, u-umlaut, both cases);
GL02 requires every non-whitespace, non-control, non-format character of `--chars` and `--text-file` (UTF-8; variation selectors U+FE00-FE0F and U+E0100-E01EF are not required, combining marks are). A missing
character is a measured fact (exact lookup) and `FAIL`s; the missing characters are listed as code points (first 50,
the count is exact).

- Several `--font` options give the union of their coverage, so the order does not change the verdict. ffmpeg `drawtext`
  takes ONE font file and has no fallback: check that file alone, because a union can PASS text that drawtext draws as
  missing-glyph boxes. A face of a collection is picked per font with `PATH#N`; `--face` is only the default for
  collections and is ignored for plain fonts. A font with no Unicode cmap (Mac Roman or symbol only) is skipped and listed in
  `detail.skipped_fonts`; if no font has one the run exits 2.
- TrueType, OpenType-CFF and `.ttc` collections are read (Unicode subtables, formats 0, 4, 6, 12). WOFF and WOFF2 are
  refused as an unsupported container. A truncated or damaged font is exit 2 with one line on stderr; an unreadable
  file is exit 3.
- A mapped code point does not prove a non-empty outline (a `.notdef`-like blank glyph still counts as covered). That is
  not measured here.
- The repo-wide companion is `tests/test_drawtext_fontfile.py`: every `drawtext` filter in the tracked Python sources
  must name `fontfile=`.

## Flicker, shimmer and frame difference

`flicker-scan`, `grid-shimmer`, `grid-lineprof` and `frame-diff` read frames through ffmpeg or Pillow (no OpenCV): the ffmpeg program is `RENDER_QA_FFMPEG`,
then `paths.ffmpeg` in the config file (a relative path there is relative to the config file; a bare name is looked up on `PATH`), then `ffmpeg` on `PATH`. Every JSON result carries the tool version in the
envelope and the ffmpeg version line in `data.ffmpeg`. Sources are a video or a directory of consecutively numbered
images (a gap, a mixed prefix or a mixed digit width is refused by every tool, because ffmpeg would end the sequence at
the gap). Frame numbers in results are absolute: the 0-based index in a video, the number in the file name for an image
directory (a range render that starts at `element-190` reports 190). `--start S` is rounded up to the next frame
boundary (the first frame at or after S, ceil(S * fps)); `source.first_frame` in the result says which frame that is. A video always uses its container frame rate
(`--fps` must agree with it); `--fps` is for image directories (default 30). Names may be zero-padded to one width
or unpadded; a `%` in a path is fine.

- `flicker-scan SOURCE [--start S --duration S --tile 30 --width 960 --height 540 --intended FILE.json --cuts FRAMES]`: frames are grey and
  area-downscaled to the analysis size. A single-frame pop is a tile whose difference to both neighbours exceeds
  `--spike-min` while the neighbours agree (`--spike-ratio`); each event gives its frame, the tiles hit, the share of
  the frame and the bounding box. Frame numbers are absolute (the `--start` offset is added). PASS needs at most
  `--max-events` pop, flash and global-pop events (default 0); `--info` reports only. A flash of 2 to
  `--max-flash-frames` (default 3) frames is found when the tile jumps abruptly, every flash frame differs from the
  frames before and after it (a decaying flash counts), and the frames before and after agree, also in the
  neighbouring tiles (an object that moves on, held frames, 3:2 pulldown and stepped animation are not flashes).
  Ramps, fades and bumps with a moving top are not flashes. The window gets `--max-flash-frames + 4` frames of context
  on each side, so a flash at the start of `--start` is seen; only events that touch the window are reported.
  A pop counts toward the verdict only when its tile MAD is above `--verdict-min-mad` (default 3.0 grey levels) and
  its affected tile area fraction is at least `--verdict-min-area` (default 0.012, i.e. 1.2% of the frame; pass
  `--verdict-min-area 0` restores the behaviour from before the floor; the comparison is on the exact tile share, and
  a pop at exactly the floor counts). Weaker or smaller pops stay in the JSON (`spikes_top`, `spike_count`) as
  information, each pop carries `counted`, `spikes_top` lists counted pops first, and `spike_counted` is the number
  that counted. Measured on 54 clean grainy x264 clips (grain sigma 1 to 3, crf 18 to 28, several scenes): the strongest
  weak pop is MAD 1.84 (1 to 8 tiles); heavy grain (sigma 5, crf 23) reaches 2.55, so the margin is small there.
  Flashes of about +4 grey levels or more that are found give MAD about 4 or more, strong ones 35 to 61.
  Trade-off: a single-frame pop's tile MAD is about amplitude x share of the tile covered. On grain-free renders,
  single-frame +1.5, +2 and +3 pops and tiny one-frame sparkles (about 6 to 10 px at 1080p) now PASS; larger sparkles
  and pops of about +4 or more that also reach the area floor still FAIL. For grain-free renders use `--verdict-min-mad 1.0` (the old behaviour); it
  is not safe for grainy encodes. The floors apply to single-frame pops only: flash events of 2 to
  `--max-flash-frames` frames and global spikes are not floored, so a 2-3-frame flash of +1.5 to +3 still FAILs.
  Area floor, provisional: the default 0.012 sits just above the largest false-positive pop of the one good
  fast-motion clip in a synthetic 10-clip local suite (1.042% of the frame, 6 tiles of 576); 7 tiles (1.215%) count.
  It is agent-set and not calibrated beyond that suite (owner calibration pending, #159). Coverage lost: at the
  default 960x540 analysis size with tile 30 (576 tiles), a single-frame pop of 6 tiles or fewer is no longer
  counted whatever its amplitude, so a small real one-frame defect passes (`--verdict-min-area 0` brings it back).
  The floor is a share of the frame, so a given physical area is judged the same on any grid, but it was only checked
  at 960x540 / tile 30: another size or `--tile` changes how many tiles a pop covers (tile 15 needs 28 tiles for 1.2%;
  a 72-tile grid counts a single tile) and the tile MAD it produces, and false positives were not measured there.
  Motion limit: smooth motion on ones is limited by the single-frame test (no neighbourhood tolerance): a small
  object (radius 12 px, tile 30) FAILs from about 20 px per frame (0.67 tile), a large one (radius 40 px) from about
  30 px per frame (1 tile). Held content (holds of 2 and 3, 3:2 pulldown) is tolerated up to about 1.33 tiles per
  pose; false events start at about 1.5 tiles per pose. The 3x3 neighbourhood is kept on purpose.
  Blind spots: a flash longer than the limit; a flash on the very first or last frames of the whole clip (no frame
  before or after to compare); a flash on the moving object itself or on its path may be missed (there is no motion
  compensation; flashes in tiles next to the path were still found); drift is not flicker; features much smaller
  than a tile barely move the tile mean. Variable frame rate is not supported: frame numbers assume the container's
  constant rate.
  Intended events and cuts: pass `--intended <json>` (an `intended-events/1` manifest declaring intentional `flash`,
  `pop`, `glitch` or `cut` events) and/or `--cuts <frames>` (known source cut frames). Every detected event is
  classified into one of three buckets: `intended`, `source_cut`, or `defect`; only `defect_count` counts toward the
  PASS/FAIL verdict, while `intended` and `source_cut` events remain reported in the JSON output. To prevent
  rubber-stamping, `intended-events/1` manifests enforce abuse limits: each entry requires a non-empty `reason`,
  per-kind maximum frame durations apply, and total intended coverage cannot exceed 25% of the clip.
- `grid-shimmer SOURCE [--z 0.3 0.6 --bg-std 10 --max-rate N]`: the shimmer rate at three viewing sizes (each tile
  is 60x60 px of a 1080p frame). Result INFO without `--max-rate`; a size with no background tile gives a null rate
  and NOTM (exit 1), never 0.
- `grid-lineprof DIR [--frames a-b]`: for a lossless 1:1 grid-only sequence, the integral, peak and energy variation
  (CV %) of the vertical minor lines and their width histogram. Report only; NOTM when no line is found.
- `frame-diff A B [--max-diff 0 --min-psnr dB --heatmap FILE.png]`: two single frames (`file.png`, `dir@N`,
  `video@N`) or two sequences (two videos or two image directories, paired by position). Identical frames have PSNR
  `null` and `identical: true`. A sequence of another length is a FAIL, not a prefix match. The heatmap is black where
  equal and reaches white at `--heatmap-scale` (default 32) channel levels; for a sequence it shows the worst frame.
- `mask-diff FRAMES REFERENCE INSERT --from N --x X --y Y [--tol 1]`: FRAMES and REFERENCE are directories of PNGs numbered by
  composition frame (the composition with and without the insert), INSERT the insert's own frames (`f000.png` ...); the
  placement is a whole-pixel offset. Reports `mask_violations`, `outside_violations` (both must be 0), `opaque_max` and
  `edge_max` (within `--tol`). Exit 0 PASS, 1 FAIL, 2 unusable inputs (sizes, frame sets, placement outside the frame).

## Envelope

```json
{
  "tool": "frame-hash.compare", "version": "0.1.0", "measured_at": "2026-01-01T12:00:00+00:00",
  "command": ["..."], "groups": ["determinism"], "result": "PASS | FAIL | INFO (resource-sampler also NOTM | WARN)",
  "summary": "one line", "criterion": "what PASS means",
  "machine": { "machine-idle record" },
  "data": { "tool specific" }
}
```

`command` is the command line with every path reduced to a file name (`argv[0]` to its base name; absolute or
separator-containing arguments and the values of path options to their base names; flags and other values unchanged),
so a result carries no folder of the machine that wrote it. The account and home-folder name of the machine is also replaced by `<user>` wherever it still appears. `command_sha256` in a provenance record is a separate matter.

Common flags (all tools except `summary`, `machine-idle` and `resource-sampler`): `-o/--output FILE`
(stdout if omitted), `--group NAME` (repeatable; `summary` groups by it), `--no-machine` (skip the
machine-idle record). `resource-sampler` writes several files and takes `-d/--output-dir DIR` instead of
`-o` (`measurement.json`, `samples.csv`, `log.txt`, optional `memory.png`); it accepts `--group`, `--allow-busy` and
`--no-machine`. `machine-idle` takes `-o` (and `--samples N`, `--no-gpu`); `summary` takes `-o` for the Markdown output.

## resource-sampler and a busy machine

`resource-sampler` checks the machine before the run (a 2 x 1 s window) and watches the CPU, GPU and RAM load of
other processes during it. A noisy machine, or one whose load cannot be verified (unreadable GPU telemetry,
`--no-machine`), is never a PASS:

- without `--allow-busy`: result `NOTM`, exit 1; when the problem is known before the run the command is **not started**;
- with `--allow-busy`: the command runs and the result is `WARN` (exit 0, the gate-result/1 convention for WARN);
  `machine_load.label` says `noisy` or `unknown`;
- a command that crashes (non-zero exit, no frame events) stays `FAIL`, apart from the machine state; a single
  frame event (no measured render phase) is `NOTM`;
- `--no-gpu` stops only the tree's GPU sampling: on a machine with a GPU an unwatched GPU is `unknown`;

Files in `--output-dir`: `measurement.json` (envelope, backward compatible, `data.machine_load`), `gate-result.json`
(gate-result/1: `RS01` machine load, `RS02` command), `samples.csv` (with the external load columns), `log.txt`,
`memory.png`. Limits and reasons: [../docs/CONFIG.md](../docs/CONFIG.md), "Machine load"; gates:
[../docs/GATE_RESULT.md](../docs/GATE_RESULT.md).

## gpu-run

```sh
uv run --locked gpu-run --owner "blender preview" -- blender -b scene.blend -a --next-- ffmpeg -i ... out.mp4
```

Runs every command in order as a tracked process tree. The GPU lock is **opt-in**: gpu-run takes it only when a
folder is set (`--lock DIR`, `RENDER_QA_GPU_LOCK` or `paths.gpu_lock`, see [CONFIG.md](../docs/CONFIG.md)) and
releases it at the end, also on Ctrl+C or SIGTERM. With no folder set the commands run unlocked at once (one
stderr line says so; any number of jobs may share the GPU). Options: `--lock DIR`, `--owner TEXT` (recorded in
the lock), `--wait S` (retry interval, default 30), `--max-wait S` (default 6 h), `--stop-on-error`, `--no-job`.
The commands inherit stdout and stderr. Exit code: the first non-zero exit code of the commands; 127 if a command
could not be started, 2 for a usage error, 3 if the lock folder cannot be created (nothing ran), 75 if the lock
was not acquired within `--max-wait`.

**Job marker.** Every command of one gpu-run sees `RENDER_QA_JOB=<12 hex digits>` (new for each gpu-run, set also
when no lock is used), and so does everything the command starts. A render script can refuse to run without it, so
renders do not start from a plain shell where no process tree is tracked. Only gpu-run sets it, never by hand: a value
inherited from outside is replaced for the commands and restored afterwards. On Windows the commands run in a
kill-on-close job, so a process a command leaves behind (also a detached one) ends when gpu-run is done; with
`--no-job`, or off Windows, only the descendants still linked to the command are ended. Why the processes stay behind in the first place is not
measured; this is a mitigation, see [../docs/REMOTION_RENDER_RULES.md](../docs/REMOTION_RENDER_RULES.md).

## blender-run

```sh
RENDER_QA_BLENDER=/path/to/blender uv run --locked blender-run --timeout 300 -o run.json -- -P script.py -- script args
```

Starts Blender with `-b --factory-startup -noaudio --python-exit-code 1` on every call, so a script that
raises makes the run fail. Options: `--blender EXE`, `--blend FILE`, `--timeout S` (default 600, 0 = none),
`--gpu-lock` (hold the opt-in GPU lock: needs `RENDER_QA_GPU_LOCK` or `paths.gpu_lock`, exit 3 without a folder; without the flag Blender runs unlocked), `--quiet`, `-o`. The JSON envelope records the Blender path, version, the
real exit code and the output tails; the output of Blender itself goes to stderr. Executable lookup:
`--blender`, `$RENDER_QA_BLENDER`, `[blender] exe` in `render-qa.toml`, `$PHYSANIM_BLENDER`, then `blender`
on `PATH`. Exit code: 0 ok, 1 Blender failed, 2 usage or configuration error, 3 Blender not found or the requested lock cannot be set up, 4 timeout (process tree
killed), 75 GPU lock not acquired. From Python: `render_qa.blender_run.run_blender(args, blend=...)`.

## Development

```sh
cd python
uv sync --locked --offline
uv run --locked --offline pytest      # pytest comes from the dev dependency group
```

Without uv, run `.venv/Scripts/python -m pytest` (Windows) or `.venv/bin/python -m pytest`.
This is the quick per-project venv. Reported results come from the shared dev venv built from the lock files:
[docs/TESTING.md](../docs/TESTING.md). Tests marked `slow` (the real process table) are not run by default; use
`pytest -m slow`.
`ffmpeg`/`ffprobe` must be on `PATH` for video inputs. Tests only use synthetic data generated at run time.
