"""change-rate: how often the picture changes, on a rendered video or image directory.

An INDICATOR, not a target and never a gate: the result is always INFO and the exit code is 0 whenever the clip
could be measured. A low or high rate is neither good nor bad; it is a number to read next to the stillness
figures of ``flicker-scan`` and ``screen-gates`` S01.

Method (one choice, no ffmpeg scene score): frames are decoded as grey, area-downscaled to ``--width`` x
``--height`` (320 x 180 by default; the downscale is deliberate, a composition change is a large-area event and
fine detail only adds noise). Per frame, the absolute difference to the previous frame is averaged per tile, and the
large-area change is the share of tiles whose mean difference exceeds ``--tile-level`` grey levels. A frame is a
change frame when that share exceeds ``--area``. Change frames closer than ``--merge-frames`` frames to the
previous one belong to the same event (a cross-fade is one change); an event is placed at its first frame.

Reported: events, events per minute (events / duration), the intervals between consecutive events (median, p10,
p90, in seconds) and the event frames (capped). Limits: a change between two shots of similar colour and layout
can stay under ``--area``; a large object that moves over most of the frame counts as a change.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .common import RESULT_INFO, add_common_args, envelope, machine_record, utf8_stdout, write_json
from .config import guard as _config_guard
from .frame_stream import gray_frames, resolve_fps, source_kind
from .pathscrub import safe_name, scrub_text

DEFAULT_WIDTH = 320       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; analysis width in px, area downscale)
DEFAULT_HEIGHT = 180      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; analysis height in px)
DEFAULT_TILE = 20         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; tile size in analysis px, gives 16 x 9 tiles)
DEFAULT_TILE_LEVEL = 8.0  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; mean grey-level difference a tile must exceed, well above encode noise of 1 to 2 levels)
DEFAULT_AREA = 0.25       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; share of tiles that must change for a picture change, above a small moving object)
DEFAULT_MERGE_FRAMES = 8  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; change frames closer than this are one event, so a cross-fade counts once)
MAX_LISTED_EVENTS = 200   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; output size cap, the count is always exact)


def tile_share(prev: np.ndarray, cur: np.ndarray, tile: int, level: float) -> float:
    """Share of tiles whose mean absolute difference between two grey frames exceeds ``level``."""
    h, w = cur.shape
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).astype(np.float32)
    tiles = d.reshape(h // tile, tile, w // tile, tile).mean(axis=(1, 3))
    return float((tiles > level).mean())


def merge_events(change_frames: list[int], merge: int) -> list[int]:
    """First frame of each event: a change frame within ``merge`` frames of the previous one joins its event."""
    events: list[int] = []
    last = None
    for f in change_frames:
        if last is None or f - last >= merge:
            events.append(f)
        last = f
    return events


def measure(source, *, fps: float, width: int, height: int, tile: int, level: float, area: float,
            merge: int) -> dict:
    prev, shares, n = None, [], 0
    for i, g in gray_frames(source, width, height, fps=fps):
        n = i + 1
        if prev is not None:
            shares.append(tile_share(prev, g, tile, level))
        prev = g
    if n < 2:
        raise ValueError("fewer than 2 frames: nothing to compare")
    change_frames = [i + 1 for i, s in enumerate(shares) if s > area]
    events = merge_events(change_frames, merge)
    duration = n / fps
    gaps_s = [(b - a) / fps for a, b in zip(events, events[1:])]
    iv = ({"median": float(np.median(gaps_s)), "p10": float(np.percentile(gaps_s, 10)),
           "p90": float(np.percentile(gaps_s, 90))} if gaps_s else {"median": None, "p10": None, "p90": None})
    return {"frames": n, "fps": fps, "duration_s": duration,
            "analysis": {"width": width, "height": height, "tile": tile, "downscale": "area, grey"},
            "params": {"tile_level": level, "area": area, "merge_frames": merge},
            "changes": len(events), "changes_per_minute": len(events) / (duration / 60.0),
            "interval_s": iv, "interval_count": len(gaps_s),
            "max_area_share": max(shares), "change_frames_before_merge": len(change_frames),
            "change_frames": events[:MAX_LISTED_EVENTS], "change_frames_truncated": len(events) > MAX_LISTED_EVENTS,
            "indicator": "INFO only: an indicator, not a target"}


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(prog="change-rate", description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="video file, or a directory of consecutively numbered images")
    ap.add_argument("--fps", type=float, help="frame rate (default: read from a video, 30 for image directories)")
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="analysis width in px (area downscale)")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="analysis height in px")
    ap.add_argument("--tile", type=int, default=DEFAULT_TILE, help="tile size in analysis px (must divide width and height)")
    ap.add_argument("--tile-level", type=float, default=DEFAULT_TILE_LEVEL,
                    help="mean grey-level difference a tile must exceed to count as changed")
    ap.add_argument("--area", type=float, default=DEFAULT_AREA,
                    help="share of changed tiles that makes a frame a picture change")
    ap.add_argument("--merge-frames", type=int, default=DEFAULT_MERGE_FRAMES,
                    help="change frames closer than this to the previous one belong to the same event")
    add_common_args(ap)
    x = ap.parse_args(argv)
    if (x.tile < 1 or x.width % x.tile or x.height % x.tile or x.merge_frames < 1 or not (0 <= x.area < 1)
            or x.tile_level < 0):
        print("change-rate: --tile must divide --width and --height, --merge-frames >= 1, --area in [0, 1), "
              "--tile-level >= 0", file=sys.stderr)
        return 2
    try:
        source_kind(x.source)
        fps = resolve_fps(x.source, x.fps)
        data = measure(x.source, fps=fps, width=x.width, height=x.height, tile=x.tile, level=x.tile_level,
                       area=x.area, merge=x.merge_frames)
    except (SystemExit, RuntimeError, ValueError, OSError) as e:
        print(scrub_text(f"change-rate: {e}"), file=sys.stderr)
        return 2
    data = {"input": safe_name(str(x.source)), **data}
    iv = data["interval_s"]
    summary = (f"{data['changes']} picture change(s) in {data['duration_s']:.1f} s, "
               f"{data['changes_per_minute']:.1f} per minute"
               + (f", median interval {iv['median']:.2f} s" if iv["median"] is not None else ""))
    z = envelope("change-rate", groups=x.group, result=RESULT_INFO, summary=summary,
                 criterion=f"indicator only (INFO): share of tiles changed by more than {x.tile_level} grey levels "
                           f"exceeds {x.area}",
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
