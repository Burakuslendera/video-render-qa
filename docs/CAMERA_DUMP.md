# camera-dump/1

The camera dump is the contract between a renderer and the screen gates S02 (ball and players in frame)
and S03 (minimum ball radius). The gates project world positions with the dumped camera; they never look
at pixels, so a wrong picture cannot hide a wrong position and a wrong position cannot hide behind a
good-looking picture. Code: `python/src/render_qa/screen_gates.py`. The producer lives in the renderer's
own repository; this repository does not import from it.

## Document

```json
{"schema": "camera-dump/1", "fps": 30, "width": 1280, "height": 720,
 "ball_radius_m": 0.0335,
 "tone_mapping": {"name": "NeutralToneMapping", "exposure": 1.0},
 "cuts": [118, 179],
 "cameras": {"main": {"pos": [0, -8, 3], "target": [0, 0, 1], "up": [0, 0, 1], "fov": 35,
                      "rect": [0, 0, 1280, 720]}},
 "frames": [{"n": 0, "cam": "main", "ball": [-2.0, 0.0, 1.0], "players": [[-3.0, 1.0, 1.0], [3.0, -1.0, 1.0]]}]}
```

| Field | Rule |
| --- | --- |
| `schema` | exactly `camera-dump/1` |
| `fps`, `width`, `height` | positive numbers; the video frame size and rate |
| `ball_radius_m` | optional, default 0.0335 (tennis ball); metres |
| `tone_mapping` | optional; `{name, exposure}` the scene meta that S05 compares with the render log |
| `cuts` | optional; frame indices (0-based) of the first frame after each cut that must be seamless (S07) |
| `cameras` | optional map label to pose, so a static camera is written once |
| `frames[]` | one entry per video frame, in order; the count must equal the video's frame count, and `width`, `height` and `fps` must equal the video's (a mismatch gives NOTM) |
| `frames[].n` | optional; when present it must equal the index in `frames` (the list is in frame order, nothing is re-sorted) |
| `frames[].cam` | a label from `cameras` or an inline pose |
| `frames[].ball` | `[x, y, z]` world metres, or `null` when no ball exists in that frame (not counted) |
| `frames[].players` | list of `[x, y, z]` world points (for example torso height); empty or absent means not applicable |

### Pose

| Field | Meaning |
| --- | --- |
| `pos`, `target` | world look-at, 3 finite numbers each; right-handed |
| `up` | world up axis, default `[0, 0, 1]` (z up); must not be parallel to the view direction, so a top-down camera needs an explicit `up` |
| `fov` | vertical field of view in degrees (perspective) |
| `ortho` | `{w, h}` visible width and height in world metres; replaces `fov` for an orthographic camera |
| `rect` | `[x0, y0, w, h]` viewport inside the frame in pixels, origin top left; default the whole frame |

### Producer notes

- **Up axis.** three.js is y-up by default. Either write positions in the renderer's own world and set
  `up: [0, 1, 0]` on every pose, or convert the positions to z-up. The gates only use the pose and the
  positions, so both are fine as long as `pos`, `target`, `ball` and `players` share one world and `up` names its
  up axis.
- **Zoom.** `camera.zoom` is not a field. Fold it into `fov`: `fov_eff = 2 * atan(tan(fov/2) / zoom)`.
- **Aspect and view offset.** The projection assumes `aspect = rect.w / rect.h` and a centred principal point.
  A camera with `aspect` different from the viewport, `setViewOffset` or `filmOffset` is not representable;
  do not dump it as if it were (the gates would give wrong pixels). Unknown extra fields are ignored.
- **Sample time.** The positions of frame `n` are the values the renderer evaluated for that frame, at time
  `n / fps` of the render timeline; no simulation offset or interpolation is applied by the gates.
- **Validation.** Every frame is checked: poses need finite numbers, `fov` in (0, 180), `rect` with positive
  size, 3-vectors for `ball` and each player, `n` equal to the index. A failure makes S02 and S03 NOTM with the
  first problems listed.

Projection: `right = fwd x up`, `up2 = right x fwd`; for a perspective camera
`nx = xc / (zc * tan(fov/2) * w/h)`, `ny = yc / (zc * tan(fov/2))`, pixel
`(x0 + (nx+1)/2*w, y0 + (1-ny)/2*h)`; a point with `zc <= 0` is behind the camera and not in frame.
Ball radius in pixels: `r * (h/2) / (zc * tan(fov/2))` (orthographic: `r / (ortho.h/2) * h/2`).

## Render log line (S05)

S05 reads one line per canvas from the render log:

```
TONE_MAPPING {"name": "NeutralToneMapping", "exposure": 1.0}
```

Every line that contains `TONE_MAPPING` must carry a readable JSON object equal to `tone_mapping` of the dump
(or the value given by the caller, CLI `--tone-mapping NAME:EXPOSURE`). No such line or no expected value gives
NOTM, never PASS. A `TONE_MAPPING` line whose object cannot be read (a colon glued to the tag, a truncated
line) is a FAIL: it may be the one canvas that differs, so it is never ignored. Escaped quotes (`\"`), as
browser consoles print them, and text after the closing brace are accepted.

## Gate rules (starting values [T])

| Gate | Input | Rule |
| --- | --- | --- |
| S01 | video | (WARN by default) mean luma difference of consecutive frames (ffmpeg `tblend=all_mode=difference` + `signalstats`), over every 1 s window >= 0.05 (0..255 scale); no run of 1 s of flat frames (`YMAX - YMIN <= 4`, the true extremes, so a plain background with a few objects is not blank). Optional `--words <word-timings/1 json>` (`{"schema": "word-timings/1", "words": [{"start_s", "end_s", "word"}]}`): a static or flat window counts as a violation only when no word, padded by 0.15 s, overlaps it; windows under speech are listed in `detail.static_under_speech` and do not change the status |
| S02 | dump | (WARN by default) ball in frame and at least one player in frame in >= 95 % of the applicable frames, longest gap < 0.5 s |
| S03 | dump | (WARN by default) smallest ball radius over the frames where the ball is in frame >= 3 px |
| S05 | dump or caller, log | every logged `TONE_MAPPING` equals the expected name and exposure |
| S07 | video, cuts | (WARN by default) at each declared cut, mean per-pixel dE00 and edge shift between the two frames exceed the median of the 5 steps on each side by no more than 2.0 dE00 and 1.0 px (the `cut-jump` defaults); cuts found by `--auto-cuts` are editorial and only reported as INFO. A dump without a `cuts` key (and a CLI call without `--cuts`) gives NOTM: nothing says whether a seam exists. An explicit empty list (`cuts: []`, `--cuts ""`) gives SKIP |

`S04` (developer text) and `S06` (colour) are reserved ids and are not produced here.

### Style gates warn by default, `--strict-style` fails

S01, S02, S03 and S07 are style gates: their numbers are provisional `S` thresholds (`docs/THRESHOLDS.md`). A violated
rule is `WARN` by default, which exits 0 (a WARN overall verdict is not a failure, see `docs/GATE_RESULT.md`).
`--strict-style` (`Thresholds(strict_style=True)`) turns the same violations into `FAIL` and exit 1. This changes the
status only: the same rule, the same numbers and the same detail are reported either way. Not measurable input is
still `NOTM` (exit 1) in both modes, and S05 (tone mapping) is an `M` gate that always fails when it differs. A gate
that was `PASS` stays `PASS`. CI that must block on a style violation has to pass `--strict-style`.

```sh
screen-gates --video clip.mp4 --dump cam.json --only S02,S03                 # style violation: WARN, exit 0
screen-gates --video clip.mp4 --dump cam.json --only S02,S03 --strict-style  # same input: FAIL, exit 1
```

## Golden vector

A producer can test its own dump against this case (z up, `up` given, rect 1000x500, fov 40, ball radius
0.0335 m); `python/tests/test_screen_gates.py::test_golden_vector_in_camera_dump_md` pins the same numbers.

```json
{"pos": [0, -10, 0], "target": [0, 0, 0], "up": [0, 0, 1], "fov": 40, "rect": [0, 0, 1000, 500]}
```

| World point | Pixel x | Pixel y | Depth |
| --- | --- | --- | --- |
| `[0, 0, 0]` | 500.000 | 250.000 | 10 |
| `[1, 0, 0]` | 568.687 | 250.000 | 10 |
| `[0, 0, 1]` | 500.000 | 181.313 | 10 |
| `[2, 5, -1]` | 591.583 | 295.791 | 15 |

Ball radius at depth 10: 2.301 px. With `"ortho": {"w": 20, "h": 10}` instead of `fov`: `[1, 0, 1]` gives
(550, 200) and the radius is 1.675 px at any depth.

## Exit codes and unmeasurable input

`screen-gates` follows the gate-result exit rule: 0 for PASS or WARN (a style violation without `--strict-style` is a WARN), 1 for FAIL or any NOTM, 2 for a bad
command line, 3 for an unreadable or missing input file, 4 for an internal error. An unreadable (corrupt)
video, a one-frame video, a malformed dump or a dump that does not match the video are NOTM gates with a
reason, never a traceback.

## Status of producers

The studio currently prints `CAMERA_DUMP {...}` once per still (pose and `rect` of one frame, same field
names as above) and does not write a per-frame dump or a `TONE_MAPPING` line. Until it does, S02, S03 and
S05 report NOTM on real renders, which fails the run on purpose: not measured is not passed.
