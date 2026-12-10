"""timeline-jitter: pre-render scan of sampled element x property x frame tracks for velocity jitter.

An INDICATOR, never a gate: the result is always INFO and the exit code is 0 whenever the input could be
measured (2 for an unusable input). Nothing here decides that a motion is wrong; it points at spans a person
should look at.

Input (JSON, schema ``timeline-samples/1``)::

    {"schema": "timeline-samples/1", "fps": 30,
     "tracks": [{"element": "card", "property": "x", "frames": [0, 1, 2], "values": [0.0, 1.5, 3.1],
                 "unit": "px", "min_velocity": 0.5, "amplitude": 40, "source_amplitude": 40}]}

``unit`` (``px``, ``deg`` or ``ratio``) and ``min_velocity`` (finite, 0 or more) are optional per track.
``amplitude`` and ``source_amplitude`` are optional and must be given together: the amplitude the track is used
at and the amplitude the sampled table was built for. Unknown keys are rejected so a typo is not silently ignored.

Method, per track:

1. Velocity is the finite difference of consecutive samples divided by the frame distance, so a gap in the
   sampled frames gives the mean velocity across the gap. A velocity is attributed to the later frame.
2. Velocities with ``|v| <= max(deadband * scale, floor)`` are ignored. ``floor`` is an absolute velocity in
   value units per frame and depends on the unit of the track: the track's own ``min_velocity`` if given, else the
   default of its ``unit`` (``px`` and ``deg`` 0.5, ``ratio`` 0.002 for opacity or scale values around 0 to 1);
   a track without a unit uses the ``px`` default and gets the note ``unit_not_declared``. The command line
   ``--min-velocity`` overrides every track. The floor stops sub-pixel noise and rounding noise from being read as
   motion, wherever the track is. It also hides real sub-floor shimmer: an alternating +-0.2 px wobble (velocity
   0.4 px per frame) or +-0.2 degree rotation wobble stays under the 0.5 default and is not reported, although it
   can be visible on thin anti-aliased lines; +-0.3 px (velocity 0.6) is reported. For such tracks give the track a
   lower ``min_velocity`` (for example 0.1) or run with ``--min-velocity``. ``scale`` is the median ``|v|`` of the
   moving samples (those above the floor), a
   typical speed that one long slide or one outlier does not distort the way a range would; ``deadband`` is the
   share of it that is also ignored.
3. A flip is a sign change between two consecutive kept velocities, placed at the turning sample (the frame
   where the earlier velocity ends and the direction reverses).
4. A span is a run of flips with more than ``--max-flips`` flips inside ``--window`` frames (the review's rule:
   "more than twice in a short span"); overlapping spans are merged. The span is reported from its first to its
   last flip frame. Deliberate wiggles and bounces are reported too: this is an indicator for review, not a verdict.

A track whose frame spacing is so wide that ``max_flips`` flips cannot fit in one window cannot be detected; it
gets the note ``window_too_sparse``. A track with fewer than 3 samples gets ``too_few_samples``.

A track whose ``amplitude`` differs from its ``source_amplitude`` gets the note ``reused_at_other_amplitude``:
a table sampled at one amplitude and reused at another scales its quantisation noise with the ratio.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np

from .common import RESULT_INFO, add_common_args, envelope, machine_record, utf8_stdout, write_json
from .config import guard as _config_guard
from .pathscrub import safe_name, scrub_text

SCHEMA = "timeline-samples/1"
DEFAULT_WINDOW_FRAMES = 10   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; "short span" of the review in frames, about a third of a second at 30 fps)
DEFAULT_DEADBAND = 0.05      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; ignored velocity as a share of the track's typical speed, the median abs(v) of the samples above the floor, so sub-pixel noise on a long move is ignored)
MIN_VELOCITY_PX = 0.5        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; velocity floor in px per frame: half a pixel per frame is below what reads as motion, also the default of a track without a unit)
MIN_VELOCITY_DEG = 0.5       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; velocity floor in degrees per frame)
MIN_VELOCITY_RATIO = 0.002   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; velocity floor for ratio tracks (opacity, scale around 0 to 1) per frame)
MAX_ABS_VALUE = 1e150        # threshold-source: M (input contract: keeps differences and percentiles finite in float64)
DEFAULT_MAX_FLIPS = 2        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; the review's rule: more than twice within the window)
AMPLITUDE_RTOL = 1e-9        # threshold-source: M (floating-point equality tolerance of two amplitudes, not a quality bound)
MAX_SPANS_LISTED = 500       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; output size cap, the count is always exact)
MAX_TRACKS_LISTED = 500      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; output size cap for the per-track list, the counts are always exact)

_TRACK_KEYS = {"element", "property", "frames", "values", "amplitude", "source_amplitude", "unit", "min_velocity"}
UNIT_FLOORS = {"px": MIN_VELOCITY_PX, "deg": MIN_VELOCITY_DEG, "ratio": MIN_VELOCITY_RATIO}
_TOP_KEYS = {"schema", "fps", "tracks"}


class InputError(ValueError):
    """The input is not a valid ``timeline-samples/1`` document."""


def _is_num(v) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v) and abs(v) <= MAX_ABS_VALUE
    except OverflowError:       # an integer too large for a float
        return False


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate(doc) -> list[dict]:
    """The tracks of a valid document; raises InputError (with a path-free message) otherwise."""
    if not isinstance(doc, dict):
        raise InputError("the document must be a JSON object")
    extra = sorted(set(doc) - _TOP_KEYS)
    if extra:
        raise InputError(f"unknown top-level key(s): {', '.join(map(str, extra))}")
    if doc.get("schema") != SCHEMA:
        raise InputError(f"schema must be {SCHEMA!r}")
    if not _is_num(doc.get("fps")) or doc["fps"] <= 0:
        raise InputError("fps must be a finite number above 0")
    tracks = doc.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise InputError("tracks must be a non-empty list")
    seen = set()
    for n, t in enumerate(tracks):
        where = f"tracks[{n}]"
        if not isinstance(t, dict):
            raise InputError(f"{where} must be an object")
        extra = sorted(set(t) - _TRACK_KEYS)
        if extra:
            raise InputError(f"{where}: unknown key(s): {', '.join(map(str, extra))}")
        for k in ("element", "property"):
            if not isinstance(t.get(k), str) or not t[k]:
                raise InputError(f"{where}: {k} must be a non-empty string")
        key = (t["element"], t["property"])
        if key in seen:
            raise InputError(f"{where}: duplicate track {key[0]}/{key[1]}")
        seen.add(key)
        fr, va = t.get("frames"), t.get("values")
        if not isinstance(fr, list) or not isinstance(va, list):
            raise InputError(f"{where}: frames and values must be lists")
        if len(fr) != len(va):
            raise InputError(f"{where}: frames and values differ in length ({len(fr)} / {len(va)})")
        if not all(_is_int(f) and f >= 0 for f in fr):
            raise InputError(f"{where}: frames must be non-negative integers")
        if any(b <= a for a, b in zip(fr, fr[1:])):
            raise InputError(f"{where}: frames must be strictly increasing")
        if not all(_is_num(v) for v in va):
            raise InputError(f"{where}: values must be finite numbers of at most {MAX_ABS_VALUE:g} in size")
        if "unit" in t and t["unit"] not in UNIT_FLOORS:
            raise InputError(f"{where}: unit must be one of {', '.join(UNIT_FLOORS)}")
        if "min_velocity" in t and not (_is_num(t["min_velocity"]) and t["min_velocity"] >= 0):
            raise InputError(f"{where}: min_velocity must be a finite number of 0 or more")
        a, s = t.get("amplitude"), t.get("source_amplitude")
        if (a is None) != (s is None):
            raise InputError(f"{where}: amplitude and source_amplitude must be given together")
        if a is not None and not (_is_num(a) and _is_num(s) and a != 0 and s != 0):
            raise InputError(f"{where}: amplitude and source_amplitude must be finite and not 0")
    return tracks


def velocities(frames: list[int], values: list[float]) -> list[tuple[int, float]]:
    """(frame, velocity per frame) for each consecutive pair; the velocity belongs to the later frame and is
    divided by the frame distance, so a gap in the samples gives the mean velocity across the gap."""
    return [(f1, (v1 - v0) / (f1 - f0)) for f0, f1, v0, v1 in zip(frames, frames[1:], values, values[1:])]


def flip_frames(frames: list[int], values: list[float], deadband: float,
                floor: float) -> tuple[list[int], float, float, int]:
    """(turning-sample frames of the sign flips, absolute dead-band in value units per frame, typical speed of
    the moving samples, kept velocity count). The turning sample of a flip is the frame where the earlier kept velocity ends."""
    vel = velocities(frames, values)
    moving = [abs(v) for _, v in vel if abs(v) > floor]
    speed = float(np.median(moving)) if moving else 0.0
    db = max(deadband * speed, floor)
    kept = [(f, v) for f, v in vel if abs(v) > db]
    flips = [f0 for (f0, v0), (_, v1) in zip(kept, kept[1:]) if (v0 > 0) != (v1 > 0)]
    return flips, db, speed, len(kept)


def find_spans(flips: list[int], window: int, max_flips: int) -> list[tuple[int, int, int]]:
    """(first flip frame, last flip frame, flip count) of every merged span with more than ``max_flips`` flips
    inside ``window`` frames (two flips are inside one window when their frames differ by less than ``window``)."""
    need = max_flips + 1
    raw: list[tuple[int, int]] = []
    for i in range(len(flips) - need + 1):
        j = bisect.bisect_left(flips, flips[i] + window) - 1   # last flip inside the window that starts at flips[i]
        if j - i + 1 >= need:
            raw.append((flips[i], flips[j]))
    merged: list[list[int]] = []
    for a, b in raw:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b, bisect.bisect_right(flips, b) - bisect.bisect_left(flips, a)) for a, b in merged]


def analyse(tracks: list[dict], *, window: int, deadband: float, max_flips: int,
            min_velocity: float | None = None) -> dict:
    spans, notes, stats = [], [], []
    total_spans = 0
    for t in tracks:
        fr, va = t["frames"], t["values"]
        unit = t.get("unit")
        floor = (min_velocity if min_velocity is not None
                 else t["min_velocity"] if "min_velocity" in t else UNIT_FLOORS[unit or "px"])
        flips, db, speed, kept = flip_frames(fr, va, deadband, floor)
        found = find_spans(flips, window, max_flips)
        steps = [b - a for a, b in zip(fr, fr[1:])]
        gaps = sum(1 for d in steps if d > 1)
        med = float(np.median(steps)) if steps else None
        total_spans += len(found)
        for a, b, n in found:
            spans.append({"element": t["element"], "property": t["property"], "frame_start": a, "frame_end": b,
                          "flips": n})
        stats.append({"element": t["element"], "property": t["property"], "samples": len(fr), "gaps": gaps,
                      "median_spacing_frames": med, "unit": unit, "floor": floor, "typical_speed": speed, "deadband_abs": db,
                      "kept_velocities": kept, "flips": len(flips), "spans": len(found)})
        base = {"element": t["element"], "property": t["property"]}
        if unit is None and min_velocity is None and "min_velocity" not in t:
            notes.append({**base, "note": "unit_not_declared", "assumed": "px", "floor": floor})
        if len(fr) < 3:
            notes.append({**base, "note": "too_few_samples", "samples": len(fr)})
        elif med is not None and max_flips * med >= window:
            notes.append({**base, "note": "window_too_sparse", "median_spacing_frames": med,
                          "window_frames": window, "max_flips": max_flips})
        a, s = t.get("amplitude"), t.get("source_amplitude")
        if a is not None and not math.isclose(abs(a), abs(s), rel_tol=AMPLITUDE_RTOL, abs_tol=0.0):
            notes.append({**base, "note": "reused_at_other_amplitude", "amplitude": a, "source_amplitude": s,
                          "ratio": abs(a) / abs(s)})
    spans.sort(key=lambda d: (d["frame_start"], d["element"], d["property"]))
    ordered = sorted(stats, key=lambda d: (-d["spans"], d["element"], d["property"]))
    return {"spans": spans[:MAX_SPANS_LISTED], "spans_truncated": len(spans) > MAX_SPANS_LISTED,
            "notes": notes, "track_stats": ordered[:MAX_TRACKS_LISTED],
            "track_stats_truncated": len(ordered) > MAX_TRACKS_LISTED,
            "counts": {"tracks": len(tracks), "tracks_with_spans": sum(1 for d in stats if d["spans"]),
                       "spans": total_spans,
                       "reused_at_other_amplitude": sum(1 for n in notes if n["note"] == "reused_at_other_amplitude"),
                       "unit_not_declared": sum(1 for n in notes if n["note"] == "unit_not_declared"),
                       "not_detectable": sum(1 for n in notes if n["note"] in ("window_too_sparse", "too_few_samples"))}}


def run(path, *, window: int, deadband: float, max_flips: int, min_velocity: float | None) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError:
        raise InputError("the input file cannot be read") from None
    except ValueError:
        raise InputError("the input is not valid JSON") from None
    tracks = validate(doc)
    out = analyse(tracks, window=window, deadband=deadband, max_flips=max_flips, min_velocity=min_velocity)
    return {"input": safe_name(str(path)), "schema": SCHEMA, "fps": doc["fps"],
            "params": {"window_frames": window, "deadband": deadband, "min_velocity": min_velocity,
                       "max_flips": max_flips},
            "indicator": "INFO only: spans point at motion worth a look, they are not a verdict", **out}


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(prog="timeline-jitter", description=__doc__.split("\n\n")[0])
    ap.add_argument("samples", help="timeline-samples/1 JSON file")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW_FRAMES, help="window in frames")
    ap.add_argument("--deadband", type=float, default=DEFAULT_DEADBAND,
                    help="ignored velocity as a share of the track's typical speed (median |v| of the samples "
                         "above the velocity floor)")
    ap.add_argument("--min-velocity", type=float, default=None,
                    help="ignored velocity floor in value units per frame for every track (default: per track "
                         "min_velocity, else the default of its unit; 0 disables; the 0.5 px default hides an "
                         "alternating +-0.2 px shimmer, use 0.1 for thin anti-aliased lines)")
    ap.add_argument("--max-flips", type=int, default=DEFAULT_MAX_FLIPS,
                    help="a span has more than this many sign flips inside the window")
    add_common_args(ap)
    x = ap.parse_args(argv)
    if x.window < 2 or x.max_flips < 1 or not (0 <= x.deadband < 1) or not (x.min_velocity is None or x.min_velocity >= 0):
        print("timeline-jitter: --window must be >= 2, --max-flips >= 1 and --deadband in [0, 1) and --min-velocity >= 0", file=sys.stderr)
        return 2
    try:
        data = run(x.samples, window=x.window, deadband=x.deadband, max_flips=x.max_flips,
                   min_velocity=x.min_velocity)
    except InputError as e:
        print(scrub_text(f"timeline-jitter: {e}"), file=sys.stderr)
        return 2
    c = data["counts"]
    summary = (f"{c['spans']} jitter span(s) on {c['tracks_with_spans']} of {c['tracks']} track(s)"
               + (f"; {c['reused_at_other_amplitude']} table(s) reused at another amplitude"
                  if c["reused_at_other_amplitude"] else "")
               + (f"; {c['not_detectable']} track(s) too sparse to judge" if c["not_detectable"] else ""))
    z = envelope("timeline-jitter", groups=x.group, result=RESULT_INFO, summary=summary,
                 criterion="indicator only (INFO): sign flips of velocity above the dead-band, more than "
                           f"{x.max_flips} within {x.window} frames",
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
