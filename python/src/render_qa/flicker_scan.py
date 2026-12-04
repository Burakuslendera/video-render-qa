"""flicker-scan: tile-based flicker scanner for a video or an image sequence.

Frames are decoded by ffmpeg to grey, area-downscaled to an analysis size (default 960x540) and cut into
square tiles (default 30 px). Per tile and frame the scanner measures:

- spike: a single-frame pop. A tile is hit at frame t when min(MAD(t,t-1), MAD(t,t+1)) > spike_min and that is
  more than spike_ratio times MAD(t-1,t+1), i.e. frame t differs from both neighbours while the neighbours
  agree. Every event reports its extent: tiles hit, share of the frame, and the bounding box.
- flash: the same test for a flash of k = 2..--max-flash-frames frames (default 3): the tile jumps away from the
  frame before it, stays flat for k frames and returns, so the frames before and after agree, and the step into the frame before it was small. A ramp, a fade or a
  bump with a moving top is not a flash (its steps inside the plateau are as large as the jump).
- gspike: the global mean luma zigzags (|dL| > gspike_min on both sides, opposite signs, and the two-frame
  step smaller than half the smaller one-frame step).
- static floor: per frame the 10th percentile of the tile MAD against the previous frame (the quietest
  tiles). Animated grain shows up as a raised floor on hold frames.
- shimmer: the tile standard deviation (and mean) zigzags between consecutive frames, counted at each
  threshold in --shimmer-z.

Blind spots: a flash longer than --max-flash-frames is not found; slow drift is not flicker; the tiles are on the analysis grid, so features much smaller than a tile only move the
tile mean slightly.

Exit code: 0 = PASS or INFO, 1 = FAIL (more spike, flash or global-spike events than --max-events).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from .common import (RESULT_FAIL, RESULT_INFO, RESULT_PASS, add_common_args, envelope, ffmpeg_version,
                     machine_record, utf8_stdout, write_json)
from .config import guard as _config_guard
from .frame_stream import DEFAULT_FPS, gray_frames, source_kind, video_fps, window

ZZ_SKIP = 0.5          # zigzag: |x(t+1)-x(t-1)| must be below this share of the smaller one-step change
STRONG_SPIKE_MAD = 3.0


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


def scan(frames: Iterable[np.ndarray], *, tile: int = 30, fps: float = DEFAULT_FPS, frame_offset: int = 0,
         spike_min: float = 1.0, spike_ratio: float = 2.5, gspike_min: float = 0.5,
         shimmer_z: tuple[float, ...] = (0.75, 1.5), pop_z: float = 0.5, pop_fraction: float = 0.25,
         max_flash_frames: int = 3, series: bool = False) -> dict:
    """Analyse an iterable of grey frames (2-D arrays whose sides are multiples of `tile`).

    `frame_offset` is added to every reported frame index (the first analysed frame of a window)."""
    lum, tm, tsd, gd, static = [], [], [], [], []
    spikes: list[dict] = []
    flashes: list[dict] = []
    ring: list[np.ndarray] = []
    shape = None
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
        ring = ring[-(max(max_flash_frames, 1) + 3):]
        if len(ring) >= 2:
            dp = np.abs(ring[-1] - ring[-2])
            gd.append(float(dp.mean()))
            static.append(float(np.percentile(tile_mean(dp, tile), 10)))
        else:
            gd.append(0.0)
            static.append(0.0)
        for k in range(2, max_flash_frames + 1):
            if len(ring) < k + 2:
                break
            a, c = ring[-(k + 2)], ring[-1]
            plateau = ring[-(k + 1):-1]
            m = np.minimum(tile_mean(np.abs(plateau[0] - a), tile), tile_mean(np.abs(c - plateau[-1]), tile))
            inner = np.zeros_like(m)
            for p, q in zip(plateau[:-1], plateau[1:]):
                inner = np.maximum(inner, tile_mean(np.abs(q - p), tile))
            ratio = m / np.maximum(tile_mean(np.abs(c - a), tile), 0.05)
            # rises, holds flat, returns: a ramp, a fade or a bump with a moving top has inner steps as big as m
            hit = (m > spike_min) & (ratio > spike_ratio) & (inner * spike_ratio < m)
            if len(ring) >= k + 3:
                # the jump must be abrupt: the step into the frame before the flash is much smaller than the jump,
                # so the top of a slow bump (rise 10, 10, 10, flat, fall 10, 10, 10) is not a flash
                hit &= tile_mean(np.abs(a - ring[-(k + 3)]), tile) * spike_ratio < m
            if hit.any():
                ys, xs = np.nonzero(hit)
                flashes.append({
                    "frame": frame_offset + n - k, "length_frames": k, "tiles": int(hit.sum()),
                    "area_fraction": round(float(hit.mean()), 5),
                    "bbox_px": [int(xs.min()) * tile, int(ys.min()) * tile,
                                (int(xs.max()) + 1) * tile, (int(ys.max()) + 1) * tile],
                    "max_mad": round(float(m[hit].max()), 3), "max_ratio": round(float(ratio[hit].max()), 3),
                })
        if len(ring) >= 3:
            a, b, c = ring[-3:]
            m = np.minimum(tile_mean(np.abs(b - a), tile), tile_mean(np.abs(c - b), tile))
            ratio = m / np.maximum(tile_mean(np.abs(c - a), tile), 0.05)
            hit = (m > spike_min) & (ratio > spike_ratio)
            if hit.any():
                ys, xs = np.nonzero(hit)
                spikes.append({
                    "frame": frame_offset + n - 1,
                    "tiles": int(hit.sum()),
                    "area_fraction": round(float(hit.mean()), 5),
                    "bbox_px": [int(xs.min()) * tile, int(ys.min()) * tile,
                                (int(xs.max()) + 1) * tile, (int(ys.max()) + 1) * tile],
                    "max_mad": round(float(m[hit].max()), 3),
                    "max_ratio": round(float(ratio[hit].max()), 3),
                })
        n += 1
    if n < 3:
        raise ValueError(f"need at least 3 frames, got {n}")
    height, width = shape
    lum_a, tm_a, tsd_a = np.array(lum), np.array(tm), np.array(tsd)
    gd_a, st_a = np.array(gd), np.array(static)
    seconds = n / fps

    out: dict = {
        "frames": n, "fps": fps, "seconds": round(seconds, 3), "frame_offset": frame_offset,
        "analysis": {"width": width, "height": height, "tile_px": tile, "tiles": int(tsd_a.shape[1] * tsd_a.shape[2])},
        "thresholds": {"max_flash_frames": max_flash_frames, "spike_min_mad": spike_min, "spike_ratio": spike_ratio, "gspike_min_luma_step": gspike_min,
                       "shimmer_z": list(shimmer_z), "zigzag_skip": ZZ_SKIP},
    }
    gz = zigzag(lum_a, gspike_min)
    out["gspike_frames"] = [frame_offset + int(t) + 1 for t in np.nonzero(gz)[0]]
    out["spike_count"] = len(spikes)
    out["spike_strong"] = sum(1 for s in spikes if s["max_mad"] > STRONG_SPIKE_MAD)
    out["spikes_top"] = sorted(spikes, key=lambda s: (-s["max_mad"], s["frame"]))[:20]
    out["spike_frames"] = [s["frame"] for s in spikes]
    out["flash_count"] = len(flashes)
    out["flashes_top"] = sorted(flashes, key=lambda s: (-s["max_mad"], s["frame"]))[:20]
    out["flash_frames"] = [[s["frame"], s["length_frames"]] for s in flashes]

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
    if n > 10:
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
    ap.add_argument("--max-events", type=int, default=0,
                    help="PASS only when spike + flash events + global spike frames are at most this many")
    ap.add_argument("--info", action="store_true", help="report only: result INFO, exit 0 whatever is found")
    ap.add_argument("--series", action="store_true", help="include the per-frame diff and static-floor series")
    add_common_args(ap)
    x = ap.parse_args(argv)

    if x.width % x.tile or x.height % x.tile:
        raise SystemExit(f"--tile {x.tile} must divide --width {x.width} and --height {x.height}")
    kind = source_kind(x.source)
    fps = x.fps or (video_fps(x.source) if kind == "video" else None) or DEFAULT_FPS
    offset, ss = window(x.source, fps, x.start)
    try:
        data = scan((f for _, f in gray_frames(x.source, x.width, x.height, fps=fps, start_s=ss,
                                               duration_s=x.duration)),
                    tile=x.tile, fps=fps, frame_offset=offset, spike_min=x.spike_min, spike_ratio=x.spike_ratio,
                    gspike_min=x.gspike_min, max_flash_frames=x.max_flash_frames, shimmer_z=tuple(x.shimmer_z), series=x.series)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"flicker-scan: {e}")
    data["source"] = {"kind": kind, "name": Path(x.source).name, "window_start_s": x.start, "first_frame": offset,
                      "window_duration_s": x.duration or None}
    data["ffmpeg"] = ffmpeg_version()

    events = data["spike_count"] + data["flash_count"] + len(data["gspike_frames"])
    if x.info:
        result = RESULT_INFO
    else:
        result = RESULT_PASS if events <= x.max_events else RESULT_FAIL
    worst = data["spikes_top"][0] if data["spikes_top"] else None
    summary = (f"{data['frames']} frames: {data['spike_count']} single-frame pops ({data['spike_strong']} strong)"
               + (f", worst at frame {worst['frame']} on {worst['tiles']} tiles ({worst['area_fraction']:.1%} of the frame)"
                  if worst else "")
               + f"; {data['flash_count']} flashes of 2-{x.max_flash_frames} frames; {len(data['gspike_frames'])} global luma zigzags; static floor max {data['static']['floor_max']}")
    z = envelope("flicker-scan", groups=x.group, result=result, summary=summary,
                 criterion=f"spike + flash events + global spike frames <= {x.max_events}"
                           + (" (reported only, --info)" if x.info else ""),
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if result in (RESULT_PASS, RESULT_INFO) else 1


if __name__ == "__main__":
    sys.exit(main())
