"""flicker-scan: tile-based flicker scanner for a video or an image sequence.

Frames are decoded by ffmpeg to grey, area-downscaled to an analysis size (default 960x540) and cut into
square tiles (default 30 px). Per tile and frame the scanner measures:

- spike: a single-frame pop. A tile is hit at frame t when min(MAD(t,t-1), MAD(t,t+1)) > spike_min and that is
  more than spike_ratio times MAD(t-1,t+1), i.e. frame t differs from both neighbours while the neighbours
  agree. Every event reports its extent: tiles hit, share of the frame, and the bounding box.
- flash: a flash of k = 2..--max-flash-frames frames (default 3): every flash frame differs from the frame
  before it and from the frame after it, those two frames agree (also in the neighbouring tiles, so an object that
  moves on, held frames and stepped animation are not flashes), and the steps into and out of them are small
  (abrupt entry and exit). A decaying flash counts; a ramp, a fade or a bump with a moving top does not.
- gspike: the global mean luma zigzags (|dL| > gspike_min on both sides, opposite signs, and the two-frame
  step smaller than half the smaller one-frame step).
- static floor: per frame the 10th percentile of the tile MAD against the previous frame (the quietest
  tiles). Animated grain shows up as a raised floor on hold frames.
- shimmer: the tile standard deviation (and mean) zigzags between consecutive frames, counted at each
  threshold in --shimmer-z.

Verdict floor: a single-frame pop counts toward the verdict only above --verdict-min-mad (default 3.0 grey levels
of tile MAD) and at or above --verdict-min-area of the frame (see "Area floor"); weaker or smaller pops stay in the result as information (spike_count, spikes_top; spike_counted is the number
that counted). Measured: on 54 clean grainy x264 clips (grain sigma 1-3, crf 18-28, several scenes) the strongest
weak pop is MAD 1.84 (1-8 tiles); flashes of about +4 grey levels or more that are found give about 4 or more (strong
flashes 35-61). Heavy grain (sigma 5, crf 23) reaches MAD 2.55, so the margin to 3.0 is small there.
Trade-off: the tile MAD of a single-frame pop is about amplitude x share of the tile covered. On grain-free renders,
single-frame +1.5, +2 and +3 pops and tiny one-frame sparkles (about 6-10 px at 1080p, 3-5 analysis px) now PASS;
larger sparkles and pops of about +4 or more that also reach the area floor below still FAIL. Use --verdict-min-mad 1.0
(the old behaviour) for grain-free renders; it is not safe for grainy encodes. The floors apply to single-frame pops
only: flash events of 2 to --max-flash-frames frames and global spikes are not floored, so a 2-3-frame flash of +1.5
to +3 still FAILs.

Area floor: a single-frame pop must also cover at least --verdict-min-area of the frame (default 0.012, 1.2%);
smaller pops stay in the result as information (spike_count, spikes_top, spike_counted) and do not count. The
comparison uses the exact tile share (tiles / all tiles), not the rounded area_fraction in the result. The default is
provisional: it sits just above the largest false-positive pop of the one good clip with fast motion (a turnaround:
1.042% of the frame, 6 tiles of 576) in a synthetic 10-clip local suite, and 7 tiles (1.215%) already count. It is not
calibrated beyond that suite; owner calibration is pending (#159).
Coverage lost: at the default 960x540 analysis size with tile 30 (32 x 18 = 576 tiles), a single-frame pop of 6 tiles or
fewer (1.04% of the frame or less) no longer counts whatever its amplitude, so a real but small localized one-frame
defect now passes; a pop of 7 tiles or more with MAD above --verdict-min-mad still FAILs. The floor is a share of the
frame, so it is the same physical area on any grid, but it was only checked at 960x540 / tile 30. Another analysis size
or --tile changes how many tiles a given pop covers (tile 15 needs 28 tiles for the same 1.2%; a coarse grid of 72 tiles
counts a single tile) and the tile MAD it produces, and the false-positive behaviour was not measured there.
--verdict-min-area 0 restores the behaviour from before the floor.

Motion limit: smooth motion on ones (every frame is a new pose) is limited by the single-frame test, which has no
neighbourhood tolerance: a small object (radius 12 px, tile 30) FAILs from about 20 px per frame (0.67 tile), a large
one (radius 40 px) from about 30 px per frame (1 tile). Held content (holds of 2 and 3 frames, 3:2 pulldown) is
tolerated up to about 1.33 tiles per pose; false events start at about 1.5 tiles per pose. The 3x3 neighbourhood is
kept on purpose.

Blind spots: a flash longer than --max-flash-frames; a flash on the first or last frames of the clip (no frame to
compare with); a flash on the moving object itself or on its path may be missed (there is no motion compensation;
flashes in tiles next to the path were still found); slow drift; features much smaller than a tile only move the
tile mean slightly. Variable frame rate is not supported: frame numbers assume the container's constant rate.

Exit code: 0 = PASS or INFO, 1 = FAIL (more counted pop, flash or global-spike events than --max-events).
"""
from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from scipy import ndimage

from .common import (RESULT_FAIL, RESULT_INFO, RESULT_PASS, add_common_args, envelope, ffmpeg_version,
                     machine_record, utf8_stdout, write_json)
from .config import guard as _config_guard
from .frame_stream import DEFAULT_FPS, gray_frames, resolve_fps, source_kind, window
from .intended import (CUT_KINDS, FLICKER_KINDS, IntendedError, IntendedEvent, classify_span, load_intended,
                       parse_cut_frames, validate_coverage)

ZZ_SKIP = 0.5          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; zigzag two-step skip below half of smaller one-step change)
# threshold-source: S (provisional, agent-set at 3.0 inside the gap measured on 54 grainy x264 clips: clean grain max 1.84, heavy grain 2.55, flashes found >= 4.0; pending owner calibration per #159)
STRONG_SPIKE_MAD = 3.0
# threshold-source: S (provisional, agent-set on a synthetic 10-clip local suite; pending owner calibration per #159)
STRONG_SPIKE_MIN_AREA = 0.012


def zigzag(x: np.ndarray, z: float) -> np.ndarray:
    """Boolean mask (len-2 along axis 0) of samples that jump by more than z on both sides in opposite
    directions while the two-step change is small."""
    d1 = x[1:-1] - x[:-2]
    d2 = x[2:] - x[1:-1]
    skip = np.abs(x[2:] - x[:-2])
    mn = np.minimum(np.abs(d1), np.abs(d2))
    return (np.sign(d1) != np.sign(d2)) & (mn > z) & (skip < ZZ_SKIP * mn)


def tile_mean(a: np.ndarray, ts: int) -> np.ndarray:
    h, w = a.shape
    return a.reshape(h // ts, ts, w // ts, ts).mean(axis=(1, 3))


def tile_std(a: np.ndarray, ts: int) -> np.ndarray:
    h, w = a.shape
    return a.reshape(h // ts, ts, w // ts, ts).std(axis=(1, 3))


def _mad(x: np.ndarray, y: np.ndarray, tile: int) -> np.ndarray:
    return tile_mean(np.abs(x - y), tile)


def flash_hits(seq: list, nxt, k: int, tile: int, spike_min: float, spike_ratio: float):
    """Tiles that show a k-frame flash. `seq` ends with the frame after the flash (c); before it come the k flash
    frames, the frame before the flash (a) and, when there is one, the frame before that. `nxt` is the frame after c
    (None at the end of the clip). Returns (hit mask, per-tile strength) or None when there are too few frames.

    A tile is hit when
    - every flash frame differs from both a and c by more than spike_min (so a decaying flash counts, a held pose
      that matches a does not),
    - a and c agree: that difference (taken as the largest in the 3x3 tile neighbourhood, so an object that moved
      into the next tile is not a return) is much smaller than the flash. This tolerates about one tile of motion
      per distinct pose, so for k-frame holds or 3:2 content roughly 1/k tile per output frame,
    - the entry is abrupt (the step into a is small) and the exit is abrupt (the step out of c is small), which
      rejects ramps, fades and bumps with a moving top."""
    if len(seq) < k + 2:
        return None
    c, plateau, a = seq[-1], seq[-(k + 1):-1], seq[-(k + 2)]
    strength = np.minimum.reduce([np.minimum(_mad(p, a, tile), _mad(p, c, tile)) for p in plateau])
    back = ndimage.maximum_filter(_mad(a, c, tile), size=3, mode="nearest")
    hit = (strength > spike_min) & (strength / np.maximum(back, 0.05) > spike_ratio)
    if len(seq) >= k + 3:
        hit &= _mad(a, seq[-(k + 3)], tile) * spike_ratio < strength
    if nxt is not None:
        hit &= _mad(c, nxt, tile) * spike_ratio < strength
    return hit, strength, strength / np.maximum(back, 0.05)


def _flash_event(hit, strength, ratio, first_frame: int, k: int, tile: int) -> dict:
    ys, xs = np.nonzero(hit)
    return {
        "frame": first_frame, "length_frames": k, "tiles": int(hit.sum()),
        "area_fraction": round(float(hit.mean()), 5),
        "bbox_px": [int(xs.min()) * tile, int(ys.min()) * tile,
                    (int(xs.max()) + 1) * tile, (int(ys.max()) + 1) * tile],
        "max_mad": round(float(strength[hit].max()), 3), "max_ratio": round(float(ratio[hit].max()), 3),
    }


def scan(frames: Iterable[np.ndarray], *, tile: int = 30, fps: float = DEFAULT_FPS, frame_offset: int = 0,
         spike_min: float = 1.0, spike_ratio: float = 2.5, gspike_min: float = 0.5,
         shimmer_z: tuple[float, ...] = (0.75, 1.5), pop_z: float = 0.5, pop_fraction: float = 0.25,
         max_flash_frames: int = 3, verdict_min_mad: float = STRONG_SPIKE_MAD,
         verdict_min_area: float = STRONG_SPIKE_MIN_AREA, pre_roll: int = 0, window_frames: int | None = None,
         series: bool = False,
         intended: Sequence[IntendedEvent] | None = None,
         source_cuts: Sequence[IntendedEvent] | None = None) -> dict:
    """Analyse an iterable of grey frames (2-D arrays whose sides are multiples of `tile`).

    `frame_offset` is the number of the first frame of the analysis window. The first `pre_roll` decoded frames are
    context before the window and `window_frames` (default: all the rest) frames are the window; frames after it
    are context too. Events are reported only when they touch the window, and the statistics use window frames
    only, so a flash at the very start of a window still sees the frame before it."""
    if not math.isfinite(verdict_min_area) or verdict_min_area < 0.0 or verdict_min_area > 1.0:
        raise ValueError(f"verdict_min_area must be a finite number in [0, 1], got {verdict_min_area}")
    lum, tm, tsd, gd, static = [], [], [], [], []
    spikes: list[dict] = []
    flashes: list[dict] = []
    keep = max(max_flash_frames, 1) + 4
    ring: list[np.ndarray] = []
    shape = None
    base = frame_offset - pre_roll         # number of the first decoded frame
    n = 0
    for fr in frames:
        g = fr.astype(np.float32)
        if shape is None:
            shape = g.shape
            if shape[0] % tile or shape[1] % tile:
                raise ValueError(f"frame size {shape[1]}x{shape[0]} is not a multiple of the tile size {tile}")
        elif g.shape != shape:
            raise ValueError("frame size changed inside the stream")
        lum.append(float(g.mean()))
        tm.append(tile_mean(g, tile))
        tsd.append(tile_std(g, tile))
        ring.append(g)
        ring = ring[-keep:]
        if len(ring) >= 2:
            dp = np.abs(ring[-1] - ring[-2])
            gd.append(float(dp.mean()))
            static.append(float(np.percentile(tile_mean(dp, tile), 10)))
        else:
            gd.append(0.0)
            static.append(0.0)
        for k in range(2, max_flash_frames + 1):
            r = flash_hits(ring[:-1], ring[-1], k, tile, spike_min, spike_ratio)
            if r is not None and r[0].any():
                flashes.append(_flash_event(*r, base + n - 1 - k, k, tile))
        if len(ring) >= 3:
            a, b, c = ring[-3:]
            m = np.minimum(_mad(b, a, tile), _mad(c, b, tile))
            ratio = m / np.maximum(_mad(c, a, tile), 0.05)
            hit = (m > spike_min) & (ratio > spike_ratio)
            if hit.any():
                ys, xs = np.nonzero(hit)
                spikes.append({
                    "frame": base + n - 1,
                    "tiles": int(hit.sum()),
                    "area_fraction": round(float(hit.mean()), 5),
                    "bbox_px": [int(xs.min()) * tile, int(ys.min()) * tile,
                                (int(xs.max()) + 1) * tile, (int(ys.max()) + 1) * tile],
                    "max_mad": round(float(m[hit].max()), 3),
                    "max_ratio": round(float(ratio[hit].max()), 3),
                })
        n += 1
    for k in range(2, max_flash_frames + 1):          # a flash that ends on the last decoded frame
        r = flash_hits(ring, None, k, tile, spike_min, spike_ratio)
        if r is not None and r[0].any():
            flashes.append(_flash_event(*r, base + n - 1 - k, k, tile))
    i0 = min(pre_roll, n)
    i1 = n if window_frames is None else min(n, i0 + window_frames)
    nw = i1 - i0
    if nw < 3:
        raise ValueError(f"need at least 3 frames in the window, got {nw}")
    all_declared = list(intended or []) + list(source_cuts or [])
    if all_declared:
        validate_coverage(all_declared, nw, kinds=FLICKER_KINDS | CUT_KINDS, offset=frame_offset)
    lo, hi = frame_offset, frame_offset + nw - 1
    spikes = [s for s in spikes if lo <= s["frame"] <= hi]
    height, width = shape
    total_tiles = (height // tile) * (width // tile)
    for s in spikes:
        # A pop counts only above the MAD floor and at or above the area floor. The area test uses the exact tile
        # share, not the rounded area_fraction that is reported.
        s["counted"] = bool(s["max_mad"] > verdict_min_mad and s["tiles"] / total_tiles >= verdict_min_area)
    flashes = [s for s in flashes if s["frame"] <= hi and s["frame"] + s["length_frames"] - 1 >= lo]
    lum_a, tm_a, tsd_a = np.array(lum[i0:i1]), np.array(tm[i0:i1]), np.array(tsd[i0:i1])
    gd_a, st_a = np.array(gd[i0:i1]), np.array(static[i0:i1])
    seconds = nw / fps

    out: dict = {
        "frames": nw, "fps": fps, "seconds": round(seconds, 3), "frame_offset": frame_offset,
        "context_frames": {"before": i0, "after": n - i1},
        "analysis": {"width": width, "height": height, "tile_px": tile, "tiles": int(tsd_a.shape[1] * tsd_a.shape[2])},
        "thresholds": {"max_flash_frames": max_flash_frames, "verdict_min_spike_mad": verdict_min_mad,
                       "verdict_min_spike_area": verdict_min_area, "spike_min_mad": spike_min,
                       "spike_ratio": spike_ratio, "gspike_min_luma_step": gspike_min,
                       "shimmer_z": list(shimmer_z), "zigzag_skip": ZZ_SKIP},
    }
    gz = zigzag(lum_a, gspike_min)
    out["gspike_frames"] = [frame_offset + int(t) + 1 for t in np.nonzero(gz)[0]]
    out["spike_count"] = len(spikes)
    out["spike_strong"] = sum(1 for s in spikes if s["max_mad"] > STRONG_SPIKE_MAD)
    out["spike_counted"] = sum(1 for s in spikes if s["counted"])    # only these count in the verdict
    out["spikes_top"] = sorted(spikes, key=lambda s: (not s["counted"], -s["max_mad"], s["frame"]))[:20]
    out["spike_frames"] = [s["frame"] for s in spikes]
    out["flash_count"] = len(flashes)
    out["flashes_top"] = sorted(flashes, key=lambda s: (-s["max_mad"], s["frame"]))[:20]
    out["flash_frames"] = [[s["frame"], s["length_frames"]] for s in flashes]

    intended_hits: list[dict] = []
    source_cut_hits: list[dict] = []
    defect_count = 0

    def _record(source: str, start: int, end: int, ev: IntendedEvent, bucket: list[dict]) -> None:
        bucket.append({
            "source": source,
            "frames": [start, end],
            "kind": ev.kind,
            "reason": ev.reason,
            "id": ev.id,
        })

    for s in spikes:
        f = s["frame"]
        label, ev = classify_span(f, f, all_declared)
        if label == "intended" and ev is not None:
            _record("spike", f, f, ev, intended_hits)
        elif label == "source_cut" and ev is not None:
            _record("spike", f, f, ev, source_cut_hits)
        elif s["counted"]:
            defect_count += 1

    for fl in flashes:
        start = fl["frame"]
        end = fl["frame"] + fl["length_frames"] - 1
        label, ev = classify_span(start, end, all_declared)
        if label == "intended" and ev is not None:
            _record("flash", start, end, ev, intended_hits)
        elif label == "source_cut" and ev is not None:
            _record("flash", start, end, ev, source_cut_hits)
        else:
            defect_count += 1

    for gf in out["gspike_frames"]:
        label, ev = classify_span(gf, gf, all_declared)
        if label == "intended" and ev is not None:
            _record("gspike", gf, gf, ev, intended_hits)
        elif label == "source_cut" and ev is not None:
            _record("gspike", gf, gf, ev, source_cut_hits)
        else:
            defect_count += 1

    out["intended_events"] = intended_hits
    out["source_cut_events"] = source_cut_hits
    out["defect_count"] = defect_count

    shim = {}
    for name, arr in (("tile_std", tsd_a), ("tile_mean", tm_a)):
        per_z = {}
        for z in shimmer_z:
            mask = zigzag(arr, z)
            per = mask.reshape(mask.shape[0], -1).sum(1)
            top = np.argsort(-per, kind="stable")[:6]
            per_z[str(z)] = {
                "events": int(mask.sum()), "frames": int((per > 0).sum()),
                "per_min": round(float(mask.sum() / max(seconds / 60, 1e-6)), 3),
                "top_frames": [[frame_offset + int(t) + 1, int(per[t])] for t in top if per[t] > 0],
            }
        shim[name] = per_z
    out["shimmer"] = shim

    z5 = zigzag(tm_a, pop_z)
    frac = z5.reshape(z5.shape[0], -1).mean(1)
    out["pop_frames"] = [[frame_offset + int(t) + 1, round(float(frac[t]), 3)] for t in np.nonzero(frac > pop_fraction)[0]]

    body = gd_a[1:]
    st = st_a[1:]
    out["static"] = {"gd_median": round(float(np.median(body)), 4),
                     "floor_median": round(float(np.median(st)), 4),
                     "floor_p95": round(float(np.percentile(st, 95)), 4),
                     "floor_max": round(float(st.max()), 4),
                     "floor_max_frame": frame_offset + int(np.argmax(st)) + 1}
    if nw > 10:
        thr = float(np.percentile(body, 25))
        hold = body <= thr
        out["static"].update({"hold_gd_p25": round(thr, 4),
                              "hold_floor_median": round(float(np.median(st[hold])), 4),
                              "hold_floor_max": round(float(st[hold].max()), 4)})
    if series:
        out["series"] = {"mean_abs_diff": [round(float(x), 3) for x in gd_a],
                         "static_floor": [round(float(x), 3) for x in st_a]}
    return out


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="flicker-scan",
        description="Tile-based flicker scan of a video or an image directory: single-frame pops with their "
                    "extent, global luma zigzags, the static floor and tile shimmer.")
    ap.add_argument("source", help="video file, or a directory of consecutively numbered images")
    ap.add_argument("--start", type=float, default=0.0, help="start of the window, seconds")
    ap.add_argument("--duration", type=float, default=0.0, help="length of the window, seconds (0 = to the end)")
    ap.add_argument("--fps", type=float, help="frame rate (default: read from a video, 30 for image directories)")
    ap.add_argument("--width", type=int, default=960, help="analysis width in px (area downscale)")
    ap.add_argument("--height", type=int, default=540, help="analysis height in px")
    ap.add_argument("--tile", type=int, default=30, help="tile size in analysis px (must divide width and height)")
    ap.add_argument("--spike-min", type=float, default=1.0, help="tile MAD (grey levels) a pop must exceed")
    ap.add_argument("--spike-ratio", type=float, default=2.5,
                    help="a pop must exceed this multiple of the neighbour-to-neighbour MAD")
    ap.add_argument("--max-flash-frames", type=int, default=3,
                    help="longest flash (frames) to look for besides single-frame pops; 1 turns the search off")
    ap.add_argument("--gspike-min", type=float, default=0.5, help="mean-luma step a global zigzag must exceed")
    ap.add_argument("--shimmer-z", type=float, nargs="+", default=[0.75, 1.5], help="tile std/mean zigzag thresholds")
    ap.add_argument("--verdict-min-mad", type=float, default=STRONG_SPIKE_MAD,
                    help="a single-frame pop counts toward the verdict only above this tile MAD (grey levels); weaker "
                         "pops are listed in the result but are information only (grain in clean encodes reaches ~2)")
    ap.add_argument("--verdict-min-area", type=float, default=STRONG_SPIKE_MIN_AREA,
                    help="a single-frame pop counts toward the verdict only when its area fraction is at least this "
                         "value (in [0, 1]); smaller pops stay in the result as information only")
    ap.add_argument("--max-events", type=int, default=0,
                    help="PASS only when counted pops (above --verdict-min-mad) + flash events + global spike frames are at most this many")
    ap.add_argument("--info", action="store_true", help="report only: result INFO, exit 0 whatever is found")
    ap.add_argument("--series", action="store_true", help="include the per-frame diff and static-floor series")
    ap.add_argument("--intended", help="JSON file of declared intended events (schema intended-events/1)")
    ap.add_argument("--cuts", help="comma-separated frame indices of declared source cuts (e.g. 120,240)")
    add_common_args(ap)
    x = ap.parse_args(argv)

    if not math.isfinite(x.verdict_min_area) or x.verdict_min_area < 0.0 or x.verdict_min_area > 1.0:
        print(f"flicker-scan: --verdict-min-area must be between 0 and 1, got {x.verdict_min_area}", file=sys.stderr)
        return 2

    intended_events = None
    source_cuts = None
    try:
        if x.intended is not None:
            intended_events = load_intended(x.intended)
        if x.cuts is not None:
            source_cuts = parse_cut_frames(x.cuts)
    except IntendedError as e:
        print(f"flicker-scan: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"flicker-scan: cannot read --intended file: {e}", file=sys.stderr)
        return 2

    if x.width % x.tile or x.height % x.tile:
        raise SystemExit(f"--tile {x.tile} must divide --width {x.width} and --height {x.height}")
    kind = source_kind(x.source)
    if x.max_flash_frames < 1:
        raise SystemExit("--max-flash-frames must be at least 1")
    fps = resolve_fps(x.source, x.fps)
    roll = x.max_flash_frames + 4                     # context frames on each side of the window
    offset, ss, pre = window(x.source, fps, x.start, roll)
    wf = int(math.ceil(x.duration * fps - 1e-9)) if x.duration else None
    limit = (pre + wf + roll) if wf else 0
    try:
        data = scan((f for _, f in gray_frames(x.source, x.width, x.height, fps=fps, start_s=ss,
                                               max_frames=limit)),
                    tile=x.tile, fps=fps, frame_offset=offset, spike_min=x.spike_min, spike_ratio=x.spike_ratio,
                    gspike_min=x.gspike_min, max_flash_frames=x.max_flash_frames, verdict_min_mad=x.verdict_min_mad,
                    verdict_min_area=x.verdict_min_area, pre_roll=pre, window_frames=wf,
                    shimmer_z=tuple(x.shimmer_z), series=x.series,
                    intended=intended_events, source_cuts=source_cuts)
    except IntendedError as e:
        print(f"flicker-scan: {e}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"flicker-scan: {e}")
    data["source"] = {"kind": kind, "name": Path(x.source).name, "window_start_s": x.start, "first_frame": offset,
                      "window_duration_s": x.duration or None}
    data["ffmpeg"] = ffmpeg_version()

    events = int(data["defect_count"])
    if x.info:
        result = RESULT_INFO
    else:
        result = RESULT_PASS if events <= x.max_events else RESULT_FAIL
    worst = data["spikes_top"][0] if data["spikes_top"] else None
    declared_parts = []
    if data["intended_events"]:
        declared_parts.append(f"{len(data['intended_events'])} intended (INFO)")
    if data["source_cut_events"]:
        declared_parts.append(f"{len(data['source_cut_events'])} source cuts (INFO)")
    declared_suffix = ("; " + ", ".join(declared_parts)) if declared_parts else ""
    area_floor = f"{x.verdict_min_area * 100:g}% of the frame"
    # spikes_top lists counted pops first, so a pop that did not count is named only when none counted.
    worst_text = ("" if worst is None else
                  f", worst at frame {worst['frame']} on {worst['tiles']} tiles ({worst['area_fraction']:.1%} of the frame)"
                  + ("" if worst["counted"] else " (not counted)"))
    summary = (f"{data['frames']} frames: {data['spike_count']} single-frame pops "
               f"({data['spike_counted']} counted: above {x.verdict_min_mad} MAD and at least {area_floor})"
               + worst_text
               + f"; {data['flash_count']} flashes of 2-{x.max_flash_frames} frames; {len(data['gspike_frames'])} global luma zigzags; static floor max {data['static']['floor_max']}"
               + declared_suffix)
    z = envelope("flicker-scan", groups=x.group, result=result, summary=summary,
                 criterion=f"pops above {x.verdict_min_mad} MAD and at least {area_floor} + flash events + global spike frames <= {x.max_events}"
                           + (" (reported only, --info)" if x.info else ""),
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if result in (RESULT_PASS, RESULT_INFO) else 1


if __name__ == "__main__":
    sys.exit(main())
