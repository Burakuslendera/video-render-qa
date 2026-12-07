"""grid-shimmer: background shimmer of a ground (grid, paper) at several viewing resolutions.

The clip is decoded to grey and area-downscaled to 960x540, 1280x720 and 1920x1080 with 30, 40 and 60 px
tiles, so each tile covers the same 60x60 px of a 1080p frame. This says how the ground shimmers for a 540p
player, a 720p player and 1:1 viewing. Per resolution:

- a tile counts as background at frame t when its standard deviation is below --bg-std on t-1, t and t+1
  (no content moves through it);
- a shimmer event is a zigzag of that tile standard deviation (both one-frame steps larger than Z, opposite
  signs, and the two-frame step smaller than half the smaller one-frame step) on a background tile;
- the rate is events per 1000 background tile-frames. With no background tile the rate is null and the
  result is NOTM: nothing was measured, which is never a clean pass.

Blind spots: shimmer that moves the tile mean but not its spread is not counted; a ground that is covered by
content everywhere has no background tiles; tiles are fixed on the screen grid, so a grid line crossing a
tile border still changes both neighbours.

Exit code: 0 = INFO or PASS, 1 = FAIL (a rate above --max-rate, only when --max-rate is given) or NOTM.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from .common import (RESULT_FAIL, RESULT_INFO, RESULT_NOTM, RESULT_PASS, add_common_args, envelope, ffmpeg_version,
                     machine_record, utf8_stdout, write_json)
from .config import guard as _config_guard
from .flicker_scan import tile_std, zigzag
from .frame_stream import gray_frames, resolve_fps, source_kind, window

# (width, height, tile): each tile is 60x60 px of a 1080p frame
RESOLUTIONS = ((960, 540, 30), (1280, 720, 40), (1920, 1080, 60))
DEFAULT_BG_STD = 10.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; tile standard deviation below this counts as static background)
DEFAULT_Z_THRESHOLDS = (0.3, 0.6)  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default tile-std zigzag thresholds in grey levels)


def shimmer_rates(tile_stds: np.ndarray, zs: tuple[float, ...], bg_std: float, frame_offset: int = 0) -> dict:
    """Shimmer numbers from tile standard deviations of shape (frames, tiles_y, tiles_x)."""
    if len(tile_stds) < 3:
        raise ValueError(f"need at least 3 frames, got {len(tile_stds)}")
    bg = (tile_stds[:-2] < bg_std) & (tile_stds[1:-1] < bg_std) & (tile_stds[2:] < bg_std)
    bg_count = int(bg.sum())
    out: dict = {"frames": int(len(tile_stds)), "bg_tile_frames": bg_count, "by_z": {}}
    for z in zs:
        ev = zigzag(tile_stds, z) & bg
        per = ev.reshape(ev.shape[0], -1).sum(1)
        top = np.argsort(-per, kind="stable")[:8]
        out["by_z"][str(z)] = {
            "events": int(ev.sum()),
            "frames_with_events": int((per > 0).sum()),
            "rate_per_1k_bg_tile_frames": round(float(1000 * ev.sum() / bg_count), 3) if bg_count else None,
            "top_frames": [[frame_offset + int(t) + 1, int(per[t])] for t in top if per[t] > 0],
        }
    return out


def measure(source, *, fps: float, start_s: float, duration_s: float, zs: tuple[float, ...], bg_std: float,
            resolutions: Iterable[tuple[int, int, int]] = RESOLUTIONS) -> dict:
    offset, ss, _ = window(source, fps, start_s)
    out = {}
    for w, h, ts in resolutions:
        stds = np.array([tile_std(f.astype(np.float32), ts)
                         for _, f in gray_frames(source, w, h, fps=fps, start_s=ss, duration_s=duration_s)])
        if not len(stds):
            raise ValueError("no frames decoded")
        r = shimmer_rates(stds, zs, bg_std, offset)
        r["tile_px"] = ts
        out[f"{h}p"] = r
    return out


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="grid-shimmer",
        description="Background shimmer rate of a clip at 540p, 720p and 1080p viewing resolution "
                    "(events per 1000 background tile-frames).")
    ap.add_argument("source", help="video file, or a directory of consecutively numbered images")
    ap.add_argument("--start", type=float, default=0.0, help="start of the window, seconds")
    ap.add_argument("--duration", type=float, default=0.0, help="length of the window, seconds (0 = to the end)")
    ap.add_argument("--fps", type=float, help="frame rate (default: read from a video, 30 for image directories)")
    ap.add_argument("--z", type=float, nargs="+", default=list(DEFAULT_Z_THRESHOLDS),
                    help="tile-std zigzag thresholds, grey levels (the first is the headline rate)")
    ap.add_argument("--bg-std", type=float, default=DEFAULT_BG_STD, help="a tile is background below this standard deviation")
    ap.add_argument("--max-rate", type=float,
                    help="PASS only when the headline rate is at most this at every resolution (default: report only)")
    add_common_args(ap)
    x = ap.parse_args(argv)

    kind = source_kind(x.source)
    fps = resolve_fps(x.source, x.fps)
    zs = tuple(x.z)
    try:
        res = measure(x.source, fps=fps, start_s=x.start, duration_s=x.duration, zs=zs, bg_std=x.bg_std)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"grid-shimmer: {e}")
    head = str(zs[0])
    rates = {k: v["by_z"][head]["rate_per_1k_bg_tile_frames"] for k, v in res.items()}
    unmeasured = [k for k, v in rates.items() if v is None]
    data = {
        "source": {"kind": kind, "name": Path(x.source).name, "window_start_s": x.start, "first_frame": window(x.source, fps, x.start)[0],
                   "window_duration_s": x.duration or None},
        "fps": fps, "headline_z": zs[0], "bg_std": x.bg_std, "by_resolution": res,
        "headline_rate_per_1k": rates, "ffmpeg": ffmpeg_version(),
    }
    if unmeasured:
        result = RESULT_NOTM
    elif x.max_rate is None:
        result = RESULT_INFO
    else:
        result = RESULT_PASS if all(v <= x.max_rate for v in rates.values()) else RESULT_FAIL
    shown = ", ".join(f"{k} {'n/a' if v is None else v}" for k, v in rates.items())
    z = envelope("grid-shimmer", groups=x.group, result=result,
                 summary=f"shimmer events per 1000 background tile-frames (z {zs[0]}): {shown}"
                         + ("; no background tiles at " + ", ".join(unmeasured) if unmeasured else ""),
                 criterion=(f"headline rate <= {x.max_rate} at every resolution" if x.max_rate is not None
                            else "report only (no --max-rate); NOTM when a resolution has no background tile"),
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if result in (RESULT_PASS, RESULT_INFO) else 1


if __name__ == "__main__":
    sys.exit(main())
