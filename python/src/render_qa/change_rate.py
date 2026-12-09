"""change-rate: how often the picture changes, on a rendered video or image directory.

An INDICATOR, not a target and never a gate: the result is always INFO and the exit code is 0 whenever the clip
could be measured (2 when it cannot). A low or high rate is neither good nor bad; it is a number to read next to
the stillness figures of ``flicker-scan`` and ``screen-gates`` S01.

Method (one choice, no ffmpeg scene score): frames are decoded as grey, area-downscaled to ``--width`` x
``--height`` (320 x 180 by default; the downscale is deliberate, a composition change is a large-area event and
fine detail only adds noise). The large-area change between two frames is the share of tiles whose mean absolute
difference exceeds ``--tile-level`` grey levels. Two comparisons run on every frame i:

- against frame i-1: a share above ``--area`` is a CUT frame. Cut frames that are adjacent form one run (a pan
  or a continuous scene change is one sustained run, not one event per frame); run starts closer than
  ``--merge-seconds`` to the START of the previous event join that event (it cannot chain past that window).
- against frame i-K (K = ``--slow-seconds`` in frames): a share above ``--area`` marks a SLOW change, which
  catches cross-fades and dissolves whose single step is below the tile level. Frames within K frames after a
  cut frame are skipped (they differ from i-K because of that cut); the rest form runs, each one event.

Each event has a kind (``cut``, ``sustained`` for a run of 3 or more adjacent cut frames, ``gradual``), its start
frame and its duration in frames. A continuous pan or zoom therefore shows up as one long ``sustained`` event, which
counts as a change. Reported: events, events per minute (events / duration), the intervals between consecutive event
starts (median, p10, p90, seconds) and the events (capped). Limits: a change between two shots of similar colour and
layout can stay under ``--area``; two cuts closer than ``--merge-seconds`` count once; a short clip gives a rate
extrapolated from few events (note ``short_clip``); a variable-frame-rate video is measured with its average rate
(note ``variable_frame_rate``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np

from .common import RESULT_INFO, ffprobe_path, add_common_args, envelope, machine_record, utf8_stdout, write_json
from .config import guard as _config_guard
from .frame_stream import gray_frames, resolve_fps, source_kind
from .pathscrub import safe_name, scrub_text

DEFAULT_WIDTH = 320       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; analysis width in px, area downscale)
DEFAULT_HEIGHT = 180      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; analysis height in px)
DEFAULT_TILE = 20         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; tile size in analysis px, gives 16 x 9 tiles)
DEFAULT_TILE_LEVEL = 8.0  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; mean grey-level difference a tile must exceed, well above encode noise of 1 to 2 levels)
DEFAULT_AREA = 0.25       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; share of tiles that must change for a picture change, above a small moving object)
DEFAULT_MERGE_SECONDS = 0.2  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; cut runs starting within this time of an event start join that event)
DEFAULT_SLOW_SECONDS = 0.5   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; comparison distance that lets a cross-fade accumulate to a visible change)
SUSTAINED_RUN_FRAMES = 3     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; adjacent cut frames from this length on are labelled sustained, not cut)
HARD_CUT_LEVEL = 32.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; mean grey-level difference of the changed tiles from which a single step is a hard change, far above the 10 levels of an eased 1 s fade)
ACTIVITY_LEVEL = 1.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; mean absolute step in grey levels above which a frame still counts as moving when the start and end of a gradual event are located)
SHORT_CLIP_SECONDS = 10.0    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; below this the per-minute rate is extrapolated from a short clip and noted)
VFR_RATE_TOLERANCE = 0.01    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; relative difference of r_frame_rate and avg_frame_rate that marks a variable-frame-rate video)
MAX_LISTED_EVENTS = 200   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; output size cap, the count is always exact)


def tile_stats(prev: np.ndarray, cur: np.ndarray, tile: int, level: float) -> tuple[float, float]:
    """(share of tiles whose mean absolute difference exceeds ``level``, mean difference of those tiles)."""
    h, w = cur.shape
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).astype(np.float32)
    tiles = d.reshape(h // tile, tile, w // tile, tile).mean(axis=(1, 3))
    over = tiles > level
    return float(over.mean()), (float(tiles[over].mean()) if over.any() else 0.0)


def tile_share(prev: np.ndarray, cur: np.ndarray, tile: int, level: float) -> float:
    """Share of tiles whose mean absolute difference between two grey frames exceeds ``level``."""
    return tile_stats(prev, cur, tile, level)[0]


def runs_of(frames: list[int]) -> list[tuple[int, int]]:
    """(first, last) of every run of adjacent frame numbers."""
    out: list[list[int]] = []
    for f in sorted(frames):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [(a, b) for a, b in out]


def build_events(cut_frames: list[int], slow_frames: list[int], *, merge: int, slow: int,
                 strength: dict[int, float] | None = None, activity: list[float] | None = None) -> list[dict]:
    """Events from the cut frames (vs the previous frame) and the slow-change frames (vs the frame ``slow`` back).

    A cut frame is HARD when the mean difference of its changed tiles reaches ``HARD_CUT_LEVEL`` (all of them when
    ``strength`` is not given), otherwise SOFT (one step of a fade or dissolve). Rules:

    - Hard cut frames form runs (adjacent frames); a run of ``SUSTAINED_RUN_FRAMES`` or more is ``sustained`` (a pan),
      shorter is ``cut``; a run starting within ``merge`` frames of the previous event's start joins that event.
    - Slow-change frames within ``slow`` frames after a hard cut frame are echoes of that cut and are dropped.
    - The remaining slow frames and all soft cut frames form runs; each run is ONE ``gradual`` event, so a fade
      whose middle steps are above the tile level (an eased fade) is still one event.
    - A hard cut that follows a fade closer than ``slow`` frames stays its own event: hard frames are never
      absorbed into a gradual one.
    - A gradual event is placed with ``activity`` (mean absolute step per frame, when given): its start is the first
      moving frame in the ``slow`` frames before the first flagged frame, its end the last moving frame in the
      ``slow`` frames before the last one, because a frame compared with the one ``slow`` back lags the change.
    """
    hard = [f for f in cut_frames if strength is None or strength.get(f, 0.0) >= HARD_CUT_LEVEL]
    soft = [f for f in cut_frames if f not in set(hard)]
    events: list[dict] = []
    for a, b in runs_of(hard):
        n = b - a + 1
        if events and a - events[-1]["frame"] < merge:          # relative to the event START: no endless chaining
            events[-1]["duration_frames"] = max(events[-1]["duration_frames"], b - events[-1]["frame"] + 1)
            continue
        events.append({"frame": a, "kind": "sustained" if n >= SUSTAINED_RUN_FRAMES else "cut",
                       "duration_frames": n})
    covered = set()
    for f in hard:
        covered.update(range(f, f + slow))
    flagged = {f for f in slow_frames if f not in covered} | set(soft)
    for a, b in runs_of(list(flagged)):
        start, end = a, b
        if activity is not None:
            lo = [k for k in range(max(1, a - slow), a + 1) if k < len(activity) and activity[k] > ACTIVITY_LEVEL]
            hi = [k for k in range(max(1, b - slow), b + 1) if k < len(activity) and activity[k] > ACTIVITY_LEVEL]
            if lo and hi:
                start = min(lo)
                end = max(hi) if max(hi) >= start else b
        events.append({"frame": start, "kind": "gradual", "duration_frames": end - start + 1})
    return sorted(events, key=lambda e: e["frame"])


def rate_note(r_rate: str | None, avg_rate: str | None) -> dict | None:
    """A note when r_frame_rate and avg_frame_rate differ (variable frame rate), with the average rate to use."""
    try:
        r, a = float(Fraction(r_rate)), float(Fraction(avg_rate))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if r > 0 and a > 0 and abs(r - a) > VFR_RATE_TOLERANCE * r:
        return {"note": "variable_frame_rate", "r_frame_rate": round(r, 4), "avg_frame_rate": round(a, 4),
                "used": "avg_frame_rate"}
    return None


def probe_rates(source) -> dict | None:
    """The VFR note of a video file, or None (also for image directories and unreadable probes)."""
    if source_kind(source) != "video":
        return None
    try:
        r = subprocess.run([ffprobe_path(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(source)],
                           capture_output=True, text=True, check=True)
        st = json.loads(r.stdout)["streams"][0]
    except (subprocess.SubprocessError, OSError, KeyError, IndexError, ValueError):
        return None
    note = rate_note(st.get("r_frame_rate"), st.get("avg_frame_rate"))
    if note:
        note["avg_fps"] = float(Fraction(st["avg_frame_rate"]))
    return note


def measure(source, *, fps: float, width: int, height: int, tile: int, level: float, area: float,
            merge_s: float, slow_s: float) -> dict:
    merge = max(1, round(merge_s * fps))
    slow = max(2, round(slow_s * fps))
    notes = []
    vfr = probe_rates(source)
    if vfr:
        notes.append({k: v for k, v in vfr.items() if k != "avg_fps"})
        fps = vfr["avg_fps"]
        merge, slow = max(1, round(merge_s * fps)), max(2, round(slow_s * fps))
    history: list[np.ndarray] = []
    cut_frames, slow_frames, max_share, max_slow, n = [], [], 0.0, 0.0, 0
    strength: dict[int, float] = {}
    activity: list[float] = [0.0]
    for i, g in gray_frames(source, width, height, fps=fps):
        n = i + 1
        if history:
            c, st = tile_stats(history[-1], g, tile, level)
            max_share = max(max_share, c)
            activity.append(float(np.abs(g.astype(np.int16) - history[-1].astype(np.int16)).mean()))
            if c > area:
                cut_frames.append(i)
                strength[i] = st
        if len(history) >= slow:
            sl = tile_share(history[-slow], g, tile, level)
            max_slow = max(max_slow, sl)
            if sl > area:
                slow_frames.append(i)
        history.append(g)
        if len(history) > slow:
            history.pop(0)
    if n < 2:
        raise ValueError("fewer than 2 frames: nothing to compare")
    events = build_events(cut_frames, slow_frames, merge=merge, slow=slow, strength=strength, activity=activity)
    duration = n / fps
    starts = [e["frame"] for e in events]
    gaps_s = [(b - a) / fps for a, b in zip(starts, starts[1:])]
    iv = ({"median": float(np.median(gaps_s)), "p10": float(np.percentile(gaps_s, 10)),
           "p90": float(np.percentile(gaps_s, 90))} if gaps_s else {"median": None, "p10": None, "p90": None})
    if duration < SHORT_CLIP_SECONDS:
        notes.append({"note": "short_clip", "duration_s": duration, "below_s": SHORT_CLIP_SECONDS})
    return {"frames": n, "fps": fps, "duration_s": duration,
            "analysis": {"width": width, "height": height, "tile": tile, "downscale": "area, grey"},
            "params": {"tile_level": level, "area": area, "merge_seconds": merge_s, "slow_seconds": slow_s,
                       "merge_frames": merge, "slow_frames": slow},
            "changes": len(events), "changes_per_minute": len(events) / (duration / 60.0),
            "by_kind": {k: sum(1 for e in events if e["kind"] == k) for k in ("cut", "sustained", "gradual")},
            "interval_s": iv, "interval_count": len(gaps_s),
            "max_area_share": max_share, "max_slow_area_share": max_slow,
            "change_frames": starts[:MAX_LISTED_EVENTS], "events": events[:MAX_LISTED_EVENTS],
            "change_frames_truncated": len(events) > MAX_LISTED_EVENTS, "notes": notes,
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
    ap.add_argument("--merge-seconds", type=float, default=DEFAULT_MERGE_SECONDS,
                    help="cut runs starting this close to an event's start join that event")
    ap.add_argument("--slow-seconds", type=float, default=DEFAULT_SLOW_SECONDS,
                    help="comparison distance for gradual changes (cross-fades)")
    add_common_args(ap)
    x = ap.parse_args(argv)
    if (x.tile < 1 or x.width < x.tile or x.height < x.tile or x.width % x.tile or x.height % x.tile
            or not (x.merge_seconds > 0) or not (x.slow_seconds > 0) or not (0 <= x.area < 1) or not (x.tile_level >= 0)):
        print("change-rate: --tile must be positive and divide --width and --height (each at least one tile), "
              "--merge-seconds and --slow-seconds > 0, --area in [0, 1), --tile-level >= 0", file=sys.stderr)
        return 2
    try:
        source_kind(x.source)
        fps = resolve_fps(x.source, x.fps)
        data = measure(x.source, fps=fps, width=x.width, height=x.height, tile=x.tile, level=x.tile_level,
                       area=x.area, merge_s=x.merge_seconds, slow_s=x.slow_seconds)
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
