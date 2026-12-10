"""change-rate: how often the picture changes, on a rendered video or image directory.

An INDICATOR, not a target and never a gate: the result is always INFO and the exit code is 0 whenever the clip
could be measured (2 when it cannot). A low or high rate is neither good nor bad; it is a number to read next to
the stillness figures of ``flicker-scan`` and ``screen-gates`` S01.

Measure (no ffmpeg scene score): frames are decoded as grey, area-downscaled to ``--width`` x ``--height`` (320 x
180 by default; a composition change is a large-area event and fine detail only adds noise) and cut into tiles of
``--tile`` px. The large-area difference of two frames is the tile level that ``--area`` of the tiles exceed (the
mean absolute difference of the tile at that rank); it is above ``--tile-level`` exactly when more than ``--area`` of
the tiles changed by more than ``--tile-level`` grey levels. Three values per frame i:

- ``step``: frame i against frame i-1;
- ``residual``: the same after the best global shift of frame i-1 (phase correlation, the three strongest non-zero
  peaks are tried), the part of the step that camera motion does not explain;
- ``window``: frame i against frame i-K (K = ``--slow-seconds`` in frames), the change accumulated over K frames.

Events, after the twin-comparison method of shot-boundary detection (a high threshold for cuts, a low one that opens
a candidate gradual transition, the accumulated difference against the frame before the candidate decides):

1. Noise floor: median and MAD of the quiet steps, those that camera motion does not explain and whose change does
   not accumulate (the ``window`` value is at most ``NOISE_ACCUMULATION`` times the step: noise stays the same size
   over K frames, a fade grows), so a long fade cannot raise the floor above its own steps; the low threshold
   (``activity level``) is the median plus the larger of ``NOISE_MARGIN`` grey levels and ``NOISE_MAD_SIGMAS`` robust sigmas.
   Frames whose step is above it are active. Start and end of an event are the first and last active frame, so they
   do not drift into the noise of a grainy clip. With fewer than K quiet frames the floor is not measured (note
   ``noise_floor_unmeasured``, reason ``short_clip`` for a clip of fewer than K steps, ``few_quiet_frames`` for a
   clip that pans or changes all the time) and the activity level is ``NOISE_MARGIN``; when the
   activity level reaches ``--tile-level`` the clip is too noisy to see gradual changes (note
   ``noise_above_tile_level``). The global shift comes from phase correlation regularised by
   ``PHASE_REGULARISATION`` of the strongest cross-power bin.
2. Cut: a step above ``--tile-level`` that a global shift does not explain by more than half (residual at least
   ``CUT_EXPLAINED_MAX`` of the step) and whose residual is at least ``CUT_RATIO`` times every residual within ``CUT_WINDOW_FRAMES`` frames on
   either side (and the activity level). The shape decides, not the size: a 4-frame eased fade has steps up to 97
   levels and a cut between two similar greys (100 to 120) a single step of 20, but the cut stands alone, so it is a
   ``cut`` however small its step.
3. The other active frames form runs (up to ``GAP_FRAMES`` quiet frames inside a run are allowed; a cut ends a run).
   A run is a change when its accumulated difference exceeds ``--tile-level``: the ``window`` value from the frame
   before the run to a frame after it; for runs longer than K the largest of the K-frame windows inside the run and
   the tile-mean difference between the frame before the run and its last frame (so a slow fade that changes less
   than the tile level per K frames still counts; a dissolve between two textures of equal tile means that slow is
   missed). A run whose picture
   comes back (a flash) is still one change when one of its steps exceeds ``--tile-level``: a ``cut`` when it is no
   longer than ``--merge-seconds``. Runs below both are noise and dropped.
4. Kind: ``cut`` (a cut, a flash, a 1-frame run, or a run no longer than ``--merge-seconds`` whose net change is
   less than ``NET_PATH_RATIO`` of the sum of its steps: two cuts 1 or 2 frames apart count once; a fade's net change
   equals its path), ``sustained`` when most active frames of the run are explained by
   a global shift (residual below ``MOTION_RATIO`` of the step: a pan or a scroll), else ``gradual`` (fade,
   dissolve, a change that no shift explains). A continuous pan is therefore one long ``sustained`` event, which counts
   as a change. Cuts starting within ``--merge-seconds`` of the previous cut's START join it (no chaining).

Reported: events, events per minute (events / duration), the intervals between consecutive event starts (median,
p10, p90, seconds), the noise floor and activity level, and the events (capped). Limits: a change between two shots
of similar colour and layout can stay under ``--area``; two cuts closer than ``--merge-seconds`` count once, and two
cuts 1 or 2 frames apart that move the picture monotonically (30, 120, 230 grey) read as one ``gradual`` ramp; two gradual changes fewer than ``GAP_FRAMES`` quiet frames apart join; a cut directly next to a fade shorter than about 6 frames, or a cut
inside a pan whose shift the phase correlation misses, joins that run; zooms and rotations are not explained by a
shift and are labelled ``gradual``; a very slow pan (well under 1 px per frame at the analysis size) may be labelled
``gradual``; a short clip gives a rate extrapolated from few events (note ``short_clip``); a variable-frame-rate video
is measured with its average rate (note ``variable_frame_rate``).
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
DEFAULT_MERGE_SECONDS = 0.2  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; cuts starting within this time of a cut start join it, and a flash up to this long is one cut)
DEFAULT_SLOW_SECONDS = 0.5   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; comparison distance that lets a cross-fade accumulate to a visible change)
CUT_RATIO = 5.0              # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; scenario matrix 2026-12-10: largest residual-to-neighbour ratio inside a fade 1.87, a 4-frame eased fade; smallest for a cut 15.9, a cut right after a fade at crf 28; 5 is near the geometric middle, the sweep gives zero errors from 2 to 10)
CUT_EXPLAINED_MAX = 0.5      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a step that a global shift explains by more than half is not a cut; round 4: pan frames that stand out from their neighbours reach 0.21 at crf 18, cuts between unrelated textures at least 0.825)
CUT_WINDOW_FRAMES = 2        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; neighbours on each side a cut must stand out from, so a 2-frame flash is one event and not two cuts)
GAP_FRAMES = 6               # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; quiet frames allowed inside a run: the middle of a 2-frame flash, the zero steps of a slow 8-bit fade; scenario matrix round 4 2026-12-10: a 2 s dim fade (0.5 level per frame) encoded at crf 18 and 28 has runs of 3 zero steps and splits at 0 to 2; zero errors from 3 to 12, 6 near the geometric middle)
NOISE_MARGIN = 0.25          # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; least distance in grey levels of the activity level above the noise floor; scenario-matrix sweep 2026-12-10: zero errors from 0.1 to 0.5, at 1.0 the start of a crf-28 dissolve whose first steps are 0.8 to 1.0 levels moves 6 frames late)
NOISE_ACCUMULATION = 3.0     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; scenario matrix round 4 2026-12-10: window-to-step ratio of noise frames at most 1.12, of fade and dissolve frames at least 8, 3 is near the geometric middle)
NET_PATH_RATIO = 0.7         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; scenario matrix round 4 2026-12-10: net-to-path ratio of two cuts 1 or 2 frames apart 0.29 to 0.46, of 2- to 8-frame fades and dissolves 1.00)
NOISE_MAD_SIGMAS = 3.0       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; robust sigmas, 1.4826 x MAD, of the activity level above the noise floor)
MOTION_RATIO = 0.8           # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; scenario matrix 2026-12-10, round 4: residual-to-step ratio of pan frames at most 0.76 at p90 (crf 28), of cuts between 90 pairs of unrelated textures at least 0.825 (best of 3 shifts lowers it by chance), of fades and dissolves at least 0.99; 0.8 lies between)
MOTION_FRACTION = 0.5        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; share of active frames explained by a shift from which a run is sustained, a majority)
MAX_SHIFT_SHARE = 0.25       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; largest global shift tried, as a share of the analysis height and width)
PHASE_REGULARISATION = 0.01  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; scenario matrix 2026-12-10: pure phase correlation, 0 here, misses 3 % of the frames of a crf-8 stripe pan because whitening lifts codec noise in empty frequency bins; 0.001 to 0.1 and plain cross-correlation explain 100 % of pan frames and 0 % of fade frames)
SHIFT_PEAKS = 3              # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; phase-correlation peaks tried for the shift; scenario matrix 2026-12-10 gives zero errors with 1 and with 3, so it is not constrained; 3 is a cheap guard against a periodic or codec-noise peak outranking the true shift, an inference)
SHORT_CLIP_SECONDS = 10.0    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; below this the per-minute rate is extrapolated from a short clip and noted)
VFR_RATE_TOLERANCE = 0.01    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; relative difference of r_frame_rate and avg_frame_rate that marks a variable-frame-rate video)
MAX_LISTED_EVENTS = 200   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; output size cap, the count is always exact)


def tile_means(diff: np.ndarray, tile: int) -> np.ndarray:
    h, w = diff.shape
    return diff.reshape(h // tile, tile, w // tile, tile).mean(axis=(1, 3)).ravel()


def area_level(tiles: np.ndarray, area: float) -> float:
    """The tile difference that more than ``area`` of the tiles reach: above ``level`` exactly when the share of
    tiles above ``level`` is above ``area``."""
    k = min(tiles.size, int(np.floor(area * tiles.size)) + 1)
    return float(np.partition(tiles, tiles.size - k)[tiles.size - k])


def tile_share(prev: np.ndarray, cur: np.ndarray, tile: int, level: float) -> float:
    """Share of tiles whose mean absolute difference between two grey frames exceeds ``level``."""
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)).astype(np.float32)
    return float((tile_means(d, tile) > level).mean())


_HANN: dict[tuple[int, int], np.ndarray] = {}


def _spectrum(g: np.ndarray) -> np.ndarray:
    win = _HANN.get(g.shape)
    if win is None:
        win = _HANN[g.shape] = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    x = g.astype(np.float32)
    return np.fft.rfft2((x - x.mean()) * win)


def _shifted_level(prev: np.ndarray, cur: np.ndarray, dy: int, dx: int, tile: int, area: float) -> float | None:
    """Large-area level of ``cur`` against ``prev`` moved by (dy, dx), over the tiles the moved frame fully covers
    (None when it covers none). Uncovered border tiles are left out, not counted as unchanged: counting them as
    unchanged lowered the level of any shift and made a cut between unrelated textures look 12 to 19 % explained."""
    h, w = cur.shape
    ys, yp = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xp = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    r0, r1 = -(-ys.start // tile), ys.stop // tile          # tile rows and columns inside the covered region
    c0, c1 = -(-xs.start // tile), xs.stop // tile
    if r1 <= r0 or c1 <= c0:
        return None
    d = np.zeros(cur.shape, np.float32)
    d[ys, xs] = np.abs(cur[ys, xs].astype(np.int16) - prev[yp, xp].astype(np.int16))
    t = d.reshape(h // tile, tile, w // tile, tile).mean(axis=(1, 3))[r0:r1, c0:c1]
    return area_level(t.ravel(), area)


def motion_residual(prev: np.ndarray, cur: np.ndarray, f_prev: np.ndarray, f_cur: np.ndarray, *, tile: int,
                    area: float) -> float | None:
    """Smallest large-area level after a global shift of ``prev`` (phase correlation peaks), None when no shift
    within ``MAX_SHIFT_SHARE`` of the size is found."""
    r = f_cur * np.conj(f_prev)
    mag = np.abs(r)
    r /= mag + PHASE_REGULARISATION * float(mag.max()) + 1e-12
    corr = np.fft.irfft2(r, s=cur.shape)
    corr[0, 0] = -np.inf
    h, w = cur.shape
    best = None
    flat = corr.ravel()
    top = np.argpartition(flat, -SHIFT_PEAKS)[-SHIFT_PEAKS:]
    for idx in top[np.argsort(flat[top])[::-1]]:
        dy, dx = (int(v) for v in np.unravel_index(int(idx), corr.shape))
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dy) > MAX_SHIFT_SHARE * h or abs(dx) > MAX_SHIFT_SHARE * w:
            continue
        q = _shifted_level(prev, cur, dy, dx, tile, area)
        if q is not None:
            best = q if best is None else min(best, q)
    return best


def scan(frames, *, tile: int, level: float, area: float, slow: int) -> dict:
    """Per-frame ``step``, ``residual`` and ``window`` levels (index = frame, frame 0 holds 0) of grey frames, and
    the tile means of every frame (``means``, 4 bytes per tile and frame)."""
    step, resid, window, means = [0.0], [0.0], [0.0], []
    max_share = max_slow = 0.0
    history: list[np.ndarray] = []
    spec_prev = None
    n = 0
    for i, g in frames:
        n = i + 1
        spec_cur = None
        means.append(tile_means(g.astype(np.float32), tile))
        if history:
            prev = history[-1]
            t = tile_means(np.abs(g.astype(np.int16) - prev.astype(np.int16)).astype(np.float32), tile)
            q = area_level(t, area)
            max_share = max(max_share, float((t > level).mean()))
            res = q
            if q > 0:
                spec_cur = _spectrum(g)
                if spec_prev is None:
                    spec_prev = _spectrum(prev)
                m = motion_residual(prev, g, spec_prev, spec_cur, tile=tile, area=area)
                res = q if m is None else min(q, m)
            ref = history[-slow] if len(history) >= slow else history[0]
            tw = tile_means(np.abs(g.astype(np.int16) - ref.astype(np.int16)).astype(np.float32), tile)
            max_slow = max(max_slow, float((tw > level).mean()))
            step.append(q)
            resid.append(res)
            window.append(area_level(tw, area))
        spec_prev = spec_cur
        history.append(g)
        if len(history) > slow:
            history.pop(0)
    return {"frames": n, "step": step, "residual": resid, "window": window, "means": means,
            "max_area_share": max_share, "max_slow_area_share": max_slow}


def noise_level(step, resid, window, *, level: float, min_samples: int) -> tuple[float | None, float, str | None]:
    """(noise floor, activity level, reason the floor is not measured) from the quiet steps: steps that a global
    shift does not explain and whose change does not accumulate (the ``window`` value, K frames back, is at most
    ``NOISE_ACCUMULATION`` times the step plus ``NOISE_MARGIN``; noise stays the same size over K frames, a fade or
    dissolve grows; a cut candidate, a step above ``level`` that stands alone, is never quiet, and within
    ``min_samples`` frames after one the window measures that cut, so the accumulation test is skipped there). With fewer than ``min_samples`` quiet steps the floor is not measured: None, the activity level
    is ``NOISE_MARGIN`` and the reason is ``short_clip`` (fewer steps than that in the whole clip) or
    ``few_quiet_frames`` (a clip that pans or changes all the time)."""
    s, r, w = (np.asarray(x[1:], float) for x in (step, resid, window))
    moving = (s > 0) & (r < MOTION_RATIO * s)
    # a large step in the last K frames makes the window value measure that step, not accumulation: then the
    # step alone decides (quiet when it stays under the tile level)
    n = s.size
    cand = np.zeros(n, bool)                   # cut candidates: a step above the level that stands alone
    for i in np.flatnonzero(s > level):
        nb = np.concatenate([s[max(0, i - CUT_WINDOW_FRAMES):i], s[i + 1:i + 1 + CUT_WINDOW_FRAMES]])
        cand[i] = s[i] >= CUT_RATIO * (nb.max() if nb.size else 0.0)
    recent = np.convolve(cand.astype(float), np.ones(min_samples), "full")[:n] > 0
    quiet = ~moving & ~cand & (recent | (w <= NOISE_ACCUMULATION * s + NOISE_MARGIN))
    sample = s[quiet]
    if sample.size < max(1, min_samples):
        return None, NOISE_MARGIN, ("short_clip" if s.size < max(1, min_samples) else "few_quiet_frames")
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    return med, med + max(NOISE_MARGIN, NOISE_MAD_SIGMAS * 1.4826 * mad), None


def build_events(step, resid, window, *, level: float, merge: int, slow: int, area: float,
                 means: list | None = None) -> tuple[list[dict], dict]:
    """Events (frame, kind, duration_frames) from the per-frame levels of ``scan``, see the module text."""
    n = len(step)
    floor, act, why = noise_level(step, resid, window, level=level, min_samples=slow)
    active = [i for i in range(1, n) if step[i] > act]
    cuts = set()
    for i in active:
        nb = [resid[j] for j in range(max(1, i - CUT_WINDOW_FRAMES), min(n, i + CUT_WINDOW_FRAMES + 1)) if j != i]
        if step[i] > level and resid[i] >= CUT_EXPLAINED_MAX * step[i] and resid[i] >= CUT_RATIO * max([act, *nb]):
            cuts.add(i)
    runs: list[list[int]] = []
    for i in active:
        if i in cuts:
            continue
        if runs and i - runs[-1][-1] <= GAP_FRAMES + 1 and not any(c in cuts for c in range(runs[-1][-1], i)):
            runs[-1].append(i)
        else:
            runs.append([i])
    items = sorted([(c, c, None) for c in cuts] + [(r[0], r[-1], r) for r in runs])
    events: list[dict] = []
    for k, (s, e, run) in enumerate(items):
        if run is None:
            events.append({"frame": s, "kind": "cut", "duration_frames": 1})
            continue
        prev_end = items[k - 1][1] if k else 0
        nxt = items[k + 1][0] if k + 1 < len(items) else n
        if e <= s - 1 + slow:      # short run: the frame before it against frames after it
            cand = [i for i in range(e, min(s - 1 + slow, nxt - 1, n - 1) + 1) if max(0, i - slow) >= prev_end]
        else:                      # long run: K-frame windows inside it
            cand = list(range(s - 1 + slow, e + 1))
        acc = max((window[i] for i in cand), default=None)
        if means is not None and e > s - 1 + slow:      # the whole run, before against after (tile means)
            whole = area_level(np.abs(means[e] - means[s - 1]), area)
            acc = whole if acc is None else max(acc, whole)
        peak = max(step[i] for i in run)
        changed = acc > level if acc is not None else peak > level
        if not changed and peak <= level:
            continue                                   # below the tile level both ways: noise
        moving = sum(1 for i in run if resid[i] < MOTION_RATIO * step[i]) / len(run)
        path = sum(step[i] for i in run)
        if e == s or (e - s + 1 <= merge and (not changed or (acc is not None and acc < NET_PATH_RATIO * path))):
            kind = "cut"        # a 1-frame change, a flash that comes back, or two cuts within merge frames
        else:
            kind = "sustained" if moving >= MOTION_FRACTION else "gradual"
        events.append({"frame": s, "kind": kind, "duration_frames": e - s + 1})
    merged: list[dict] = []
    for ev in events:
        last = merged[-1] if merged else None
        if last and ev["kind"] == "cut" and last["kind"] == "cut" and ev["frame"] - last["frame"] < merge:
            last["duration_frames"] = max(last["duration_frames"], ev["frame"] + ev["duration_frames"] - last["frame"])
            continue
        merged.append(ev)
    return merged, {"noise_floor": floor, "activity_level": act, "noise_floor_unmeasured": why}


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
    st = scan(gray_frames(source, width, height, fps=fps), tile=tile, level=level, area=area, slow=slow)
    n = st["frames"]
    if n < 2:
        raise ValueError("fewer than 2 frames: nothing to compare")
    events, lv = build_events(st["step"], st["residual"], st["window"], level=level, merge=merge, slow=slow,
                              area=area, means=st["means"])
    duration = n / fps
    starts = [e["frame"] for e in events]
    gaps_s = [(b - a) / fps for a, b in zip(starts, starts[1:])]
    iv = ({"median": float(np.median(gaps_s)), "p10": float(np.percentile(gaps_s, 10)),
           "p90": float(np.percentile(gaps_s, 90))} if gaps_s else {"median": None, "p10": None, "p90": None})
    if lv["noise_floor"] is None:              # too short, or nearly every step moves or accumulates: no quiet frames
        notes.append({"note": "noise_floor_unmeasured", "reason": lv["noise_floor_unmeasured"],
                      "activity_level": lv["activity_level"]})
    if lv["activity_level"] >= level:          # the noise alone reaches the tile level: gradual changes are not seen
        notes.append({"note": "noise_above_tile_level", "activity_level": round(lv["activity_level"], 3),
                      "tile_level": level})
    if duration < SHORT_CLIP_SECONDS:
        notes.append({"note": "short_clip", "duration_s": duration, "below_s": SHORT_CLIP_SECONDS})
    return {"frames": n, "fps": fps, "duration_s": duration,
            "analysis": {"width": width, "height": height, "tile": tile, "downscale": "area, grey"},
            "params": {"tile_level": level, "area": area, "merge_seconds": merge_s, "slow_seconds": slow_s,
                       "merge_frames": merge, "slow_frames": slow},
            "changes": len(events), "changes_per_minute": len(events) / (duration / 60.0),
            "by_kind": {k: sum(1 for e in events if e["kind"] == k) for k in ("cut", "sustained", "gradual")},
            "interval_s": iv, "interval_count": len(gaps_s),
            "max_area_share": st["max_area_share"], "max_slow_area_share": st["max_slow_area_share"],
            "noise_floor": None if lv["noise_floor"] is None else round(lv["noise_floor"], 3),
            "activity_level": round(lv["activity_level"], 3),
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
