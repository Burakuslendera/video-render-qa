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
| `frames[]` | one entry per video frame, in order; the count must equal the video's frame count |
| `frames[].cam` | a label from `cameras` or an inline pose |
| `frames[].ball` | `[x, y, z]` world metres, or `null` when no ball exists in that frame (not counted) |
| `frames[].players` | list of `[x, y, z]` world points (for example torso height); empty or absent means not applicable |

### Pose

| Field | Meaning |
| --- | --- |
| `pos`, `target` | world look-at; right-handed, `up` defaults to `[0, 0, 1]` (z up) |
| `fov` | vertical field of view in degrees (perspective) |
| `ortho` | `{w, h}` visible width and height in world metres; replaces `fov` for an orthographic camera |
| `rect` | `[x0, y0, w, h]` viewport inside the frame in pixels, origin top left; default the whole frame |

Projection: `right = fwd x up`, `up2 = right x fwd`; for a perspective camera
`nx = xc / (zc * tan(fov/2) * w/h)`, `ny = yc / (zc * tan(fov/2))`, pixel
`(x0 + (nx+1)/2*w, y0 + (1-ny)/2*h)`; a point with `zc <= 0` is behind the camera and not in frame.
Ball radius in pixels: `r * (h/2) / (zc * tan(fov/2))` (orthographic: `r / (ortho.h/2) * h/2`).

## Render log line (S05)

S05 reads one line per canvas from the render log:

```
TONE_MAPPING {"name": "NeutralToneMapping", "exposure": 1.0}
```

Every such line must equal `tone_mapping` of the dump (or the value given by the caller). No line or no
expected value gives NOTM, never PASS. Escaped quotes (`\"`), as browser consoles print them, are accepted.

## Gate rules (starting values [T])

| Gate | Input | Rule |
| --- | --- | --- |
| S01 | video | mean luma difference of consecutive frames (ffmpeg `tblend=all_mode=difference` + `signalstats`), over every 1 s window >= 0.05 (0..255 scale); no run of 1 s of flat frames (`YHIGH - YLOW <= 2`) |
| S02 | dump | ball in frame and at least one player in frame in >= 95 % of the applicable frames, longest gap < 0.5 s |
| S03 | dump | smallest ball radius over the frames where the ball is in frame >= 3 px |
| S05 | dump or caller, log | every logged `TONE_MAPPING` equals the expected name and exposure |
| S07 | video, cuts | at each declared cut, mean per-pixel dE00 and edge shift between the two frames exceed the median of the 5 steps on each side by no more than 2.0 dE00 and 1.0 px (the `cut-jump` defaults); cuts found by `--auto-cuts` are editorial and only reported as INFO |

`S04` (developer text) and `S06` (colour) are reserved ids and are not produced here.

## Status of producers

The studio currently prints `CAMERA_DUMP {...}` once per still (pose and `rect` of one frame, same field
names as above) and does not write a per-frame dump or a `TONE_MAPPING` line. Until it does, S02, S03 and
S05 report NOTM on real renders, which fails the run on purpose: not measured is not passed.
