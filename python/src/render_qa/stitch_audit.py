"""stitch-audit: checks for clips that were rendered in sections and joined (gate-result/1, namespace ST).

  ST01  per-section frame contract     exact frame count of every section vs --expected-frames (M, FAIL)
  ST02  freeze at a join               concat FILTER (settb/setpts per input) -> freezedetect; freezes touching a join
  ST03  duplicate frames               full-frame and per-cell duplicates at native size, runs of 2-4 duplicates
                                       inside real motion (the "mid-motion stop"); a join transition (where a keyframe
                                       step hides a repeat from the frame-level test) is judged against the scene
                                       around it: relative to the neighbouring motion on the moving 8x8 blocks, or by
                                       block SSIM when nothing moves
  ST04  outlier runs                   1-5 frames that differ from the frame before and after the run (which agree
                                       with each other) and are self-similar inside the run; --intended excludes
                                       declared flash/pop/glitch/cut events
  ST05  source clip                    r_frame_rate vs avg_frame_rate vs the composition fps; duplicate ratio of the
                                       untrimmed clip; a regular duplicate pattern (for example a 24/25 fps clip held
                                       to 30, or animation on twos), reported with the native rate it implies
  ST06  seam lightness                 mean CIELAB L* of the last frame of section i vs the first of section i+1
                                       (measurement only, PASS whenever it could be measured)

Measurements are taken on the encodes you give, at their native size (nothing is downscaled). An encode with a
visible quantisation floor hides small differences: measure a low-crf (about 15) native-size encode of the same
sections when a result is borderline. This tool never re-encodes anything.

Defaults never FAIL on a style threshold: ST02-ST05 report WARN, and only `--strict` turns a finding into FAIL. The
one exception is ST01, an exact contract. ST02 uses its own freeze noise floor (-45 dB): the -60 dB of final-mux is
below the keyframe step every section starts with, so it splits a freeze at the join into two halves too short to report.

  python -m render_qa.stitch_audit --sections a.mp4,b.mp4 --expected-frames 90,120 [--input final.mp4]
         [--source clip.mp4 ...] [--fps 30] [--grid 12x8] [--intended events.json] [--strict] [--only ST01,...]
         [-o result.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import gates as G
from .common import decode_filter, ffmpeg_path, ffprobe_path, read_video_frames, srgb_to_lab, video_info
from .config import guard as _config_guard
from .final_mux import DEFAULT_FREEZE_MIN_DURATION_S, probe_media
from .frame_stream import _stream, rgb_frames
from .intended import CUT_KINDS, FLICKER_KINDS, HOLD_KINDS, IntendedError, IntendedEvent, classify_span, load_intended
from .pathscrub import safe_name, scrub_text

TOOL = "render_qa.stitch_audit"
TOOL_VERSION = "0.1.0"
LESSON = "#157"
ALL_GATES = ("ST01", "ST02", "ST03", "ST04", "ST05", "ST06")

MEASUREMENT_NOTE = (
    "measured at native size on the encode given; an encode with a quantisation floor can hide or invent small "
    "differences, so measure a low-crf (about 15) native-size encode of the same sections for a borderline result"
)

# ---- thresholds (every one is provisional unless it is an exact contract)
DUP_EPS_LEVELS = 0.25                  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a frame counts as a full duplicate when its mean absolute difference to the previous frame is at most this many 8-bit levels, measured 0.03 on a crf 8 encode of an identical frame while real motion gave 13 or more)
CELL_DUP_EPS_LEVELS = 4.0              # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a grid cell counts as a duplicate at or below this mean absolute difference, looser than the frame value because encoder noise concentrates in a few cells: up to 2.1 measured in a cell copied from the previous frame while a moving cell gave 21 or more)
DUP_RUN_MIN_FRAMES = 2                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; shortest run of consecutive duplicate frames reported as a mid-motion stop, a single duplicate is the normal fps-conversion footprint)
DUP_RUN_MAX_FRAMES = 4                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; longest run still read as a stop inside motion, longer runs are holds)
CELL_ACTIVE_MAX_DUP_RATIO = 0.5        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a grid cell is moving content when it is a duplicate in fewer than this share of transitions, static cells are not counted as cell-only duplicates)
OUTLIER_MAX_RUN_FRAMES = 5             # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; longest outlier run searched, from the review item 1-5 stray frames)
OUTLIER_MIN_DIFF_LEVELS = 2.0          # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; every run frame must differ from both neighbours by at least this mean absolute difference in 8-bit levels)
OUTLIER_NEIGHBOUR_RATIO = 0.5          # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; the frames before and after the run must agree with each other within this fraction of the smallest run-to-neighbour difference, so a hard cut or fast pan is not an outlier)
OUTLIER_SELF_RATIO = 0.5               # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; frames inside the run must differ from each other by less than this fraction of the jump into and out of the run)
JOIN_MARGIN_FRAMES = 2                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a freeze touches a join when its first or last frozen frame lies within this many frames of the join, counted the same on both sides)
STITCH_FREEZE_NOISE_DB = -45.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; freezedetect noise floor for ST02, 1.4 levels of 255: every section starts on a keyframe whose first frame differs from the frame before by more than the 0.255 levels of -60 dB, which splits a freeze at the join into two halves shorter than the minimum duration; measured detecting a 24-frame freeze across the join at crf 8, 18 and 23)
JOIN_BLOCK_PX = 8                      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; side of the square blocks the join test works on, the 8x8 block of ffmpeg mpdecimate: fine enough that a 6x6 cursor is not averaged away as it is in a 12x8 grid cell, measured in the join matrix of issue #189)
JOIN_MOVING_HI_LEVELS = 12.0           # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a transition next to a join is real motion when one block changes by more than this mean absolute difference, ffmpeg mpdecimate's default hi=768 per 8x8 block; with the low-level count below, encoder settling of a still frame (frame mean 0.28-0.31 levels at crf 18-28) was not classed as motion in the join matrix of issue #189 and every moving scene, a 6x6 cursor and a 1 px/frame scroll included, was)
JOIN_MOVING_LO_LEVELS = 5.0            # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; ... or when more blocks than JOIN_MOVING_LO_FRAC of (width/16)*(height/16) change by more than this, ffmpeg mpdecimate's default lo=320 per 8x8 block and its block count limit, which catches a slow full-frame scroll without a block above the high level)
JOIN_MOVING_LO_FRAC = 0.33             # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; ffmpeg mpdecimate's default frac, used with its (width/16)*(height/16) count limit)
JOIN_REPEAT_RATIO = 0.65               # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; relative test next to motion: the join is a repeated frame when its mean difference over the moving blocks (those moving in a neighbouring transition, plus those the join changes by more than the high level) is at most this fraction of the larger moving neighbour's mean there; join matrix of issue #189, crf 8-28 at 320x180 and 192x108: clean joins 0.74 or more (the lowest a strong ease-out), repeated frames 0.00-0.65 except motion of about 1 px per frame at crf 23-28 (0.69-0.92), where the keyframe step is as large as the motion and the repeat is missed)
JOIN_STATIC_MIN_SSIM = 0.5             # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; static test when neither neighbouring transition moves: the join is a repeated frame when every 8x8 luma block of the two join frames has a structural similarity (SSIM, Wang et al. 2004) of at least this; join matrix of issue #189: a held or repeated frame across the keyframe step 0.77 or more up to crf 28, a cut between two still shots or a local content change -0.15 or less)
MOTION_MIN_ACTIVE_CELLS = 2            # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a transition is real motion only when at least this many grid cells changed by more than the cell duplicate level, so 8-bit rounding steps of a slow fade, which change no cell by that much, are not motion)
SOURCE_FPS_REL_TOL = 1e-3              # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; relative tolerance when comparing two frame rates)
PATTERN_MIN_DUPS = 4                   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; fewest duplicates (three gaps) needed to call a duplicate pattern regular)
PATTERN_GAP_SHARE_MIN = 0.8            # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; share of gaps between duplicates within one frame of the median gap for the pattern to count as regular)
PATTERN_MIN_PERIOD = 2                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a median gap of 1 is a hold, not a rate conversion)
DEFAULT_GRID = (12, 8)                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; columns x rows of the per-cell duplicate grid, from the review item)
MAX_EVENTS = 50                        # threshold-source: M (report size cap only, never changes a status)


# ------------------------------------------------------------------ small helpers

def _fps(raw: object) -> float | None:
    try:
        f = Fraction(str(raw).strip())
        return float(f) if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def parse_grid(raw: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", raw or "")
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < 1:
        raise ValueError(f"--grid must be CxR with positive integers (columns x rows), got {raw!r}")
    return int(m.group(1)), int(m.group(2))


def _int_list(raw: str, what: str) -> list[int]:
    out = []
    for part in raw.split(","):
        tok = part.strip()
        try:
            n = int(tok)
        except ValueError:
            raise ValueError(f"{what}: {tok!r} is not an integer") from None
        if n <= 0:
            raise ValueError(f"{what}: {n} must be > 0")
        out.append(n)
    return out


def _paths(raw: str) -> list[Path]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"empty entry in --sections {raw!r}")
    return [Path(p) for p in parts]


def _status(strict: bool, found: bool) -> str:
    if not found:
        return G.PASS
    return G.FAIL if strict else G.WARN


def _joins_unknown_status(status: str) -> str:
    """Joins that were asked for but could not be located: the result is not a clean PASS (never FAIL on its own)."""
    return G.WARN if status == G.PASS else status


def edges(n: int, parts: int) -> list[int]:
    """Start offsets of `parts` cells over `n` pixels; the remainder is included in the last cell."""
    step = n // parts
    return [i * step for i in range(parts)]


# ------------------------------------------------------------------ frame sources

def _probe(path: Path) -> dict:
    cmd = [ffprobe_path(), "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,r_frame_rate,avg_frame_rate", "-of", "json", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return json.loads(r.stdout)["streams"][0]


def concat_frames(paths: Sequence[Path]) -> Iterator[tuple[int, np.ndarray]]:
    """RGB frames of the sections joined with the concat FILTER (settb/setpts per input), native size.
    The caller has checked that all sections share one size."""
    if len(paths) == 1:
        yield from rgb_frames(paths[0])
        return
    info = video_info(paths[0])
    w, h = int(info["width"]), int(info["height"])
    flt, _ = decode_filter(info)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin"]
    for p in paths:
        cmd += ["-i", str(p)]
    chains = [f"[{i}:v:0]settb=AVTB,setpts=PTS-STARTPTS[v{i}]" for i in range(len(paths))]
    joined = "".join(f"[v{i}]" for i in range(len(paths)))
    graph = ";".join(chains + [f"{joined}concat=n={len(paths)}:v=1:a=0[c]", f"[c]{flt}[o]"])
    cmd += ["-filter_complex", graph, "-map", "[o]", "-fps_mode", "passthrough", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-"]
    for i, buf in enumerate(_stream(cmd, w * h * 3)):
        yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


# ------------------------------------------------------------------ duplicate + outlier scan (one pass)

@dataclass
class ScanResult:
    frames: int = 0
    width: int = 0
    height: int = 0
    grid: tuple[int, int] = (1, 1)
    full_dup: list[bool] = field(default_factory=list)       # index t-1 = transition between frame t-1 and t
    cell_dup: list[np.ndarray] = field(default_factory=list)  # per transition, rows x cols bool
    outliers: list[dict] = field(default_factory=list)
    diffs: list[float] = field(default_factory=list)          # mean absolute difference per transition
    active_cells: list[int] = field(default_factory=list)     # cells above the cell duplicate level per transition
    joins: list[dict] = field(default_factory=list)           # one record per join transition
    joins_unknown: str | None = None                          # why the joins could not be located, when asked for

    @property
    def transitions(self) -> int:
        return len(self.full_dup)


def scan_frames(frames: Iterator[tuple[int, np.ndarray]], grid: tuple[int, int], *, outliers: bool = True,
                joins: Sequence[int] = ()) -> ScanResult:
    """One pass over the frames. `joins` are the frame indices of the first frame of every section after the first;
    the transition into such a frame is a join transition. Every section starts on a keyframe, so the frame-level test
    sees a step at a join even when the content repeats: a join is judged by `_judge_join` instead, on the frames
    around it."""
    cols, rows = grid
    res = ScanResult(grid=grid)
    join_at = {int(j): i for i, j in enumerate(joins)}
    pending: list[int] = []
    ring: deque[tuple[int, np.ndarray]] = deque(maxlen=OUTLIER_MAX_RUN_FRAMES + 3)
    d: list[float] = []                  # d[t-1] = mean abs difference between frame t-1 and t (all pixels)
    prev: np.ndarray | None = None
    re_ = ce = None
    denom = None
    seen: set[tuple[int, int]] = set()
    for t, cur in frames:
        if prev is None:
            res.height, res.width = cur.shape[:2]
            if res.height < rows or res.width < cols:
                raise ValueError(f"grid {cols}x{rows} is larger than the {res.width}x{res.height} frame")
            re_, ce = edges(res.height, rows), edges(res.width, cols)
            rsz = np.diff(re_ + [res.height])
            csz = np.diff(ce + [res.width])
            denom = np.outer(rsz, csz).astype(np.float64) * cur.shape[2]
        else:
            diff = np.abs(cur.astype(np.int16) - prev.astype(np.int16))
            per = diff.sum(axis=2, dtype=np.int32)
            cells = np.add.reduceat(np.add.reduceat(per, re_, axis=0), ce, axis=1) / denom
            cd = cells <= CELL_DUP_EPS_LEVELS
            mean = float(per.sum() / (per.size * cur.shape[2]))
            res.cell_dup.append(cd)
            dup = bool(cd.all() and mean <= DUP_EPS_LEVELS)
            if t in join_at:
                pending.append(t)      # judged once the frame after it has arrived
            res.full_dup.append(dup)
            res.diffs.append(mean)
            res.active_cells.append(int((~cd).sum()))
            d.append(mean)
        ring.append((t, cur))
        prev = cur
        res.frames = t + 1
        if pending and pending[0] == t - 1:
            j = pending.pop(0)
            _judge_join(res, j, join_at[j] + 1, dict(ring))
        if outliers and len(d) >= 2:
            _check_outlier(res, d, ring, t, seen)
    for j in pending:                  # a join on the last frame: no transition after it
        _judge_join(res, j, join_at[j] + 1, dict(ring))
    return res


def _block_diffs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean absolute difference (8-bit levels, all channels) of every JOIN_BLOCK_PX square block; the remainder
    rows and columns go to the last block."""
    per = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(axis=2, dtype=np.int32)
    h, w = per.shape
    re_, ce = edges(h, max(1, h // JOIN_BLOCK_PX)), edges(w, max(1, w // JOIN_BLOCK_PX))
    area = np.outer(np.diff(re_ + [h]), np.diff(ce + [w])).astype(np.float64) * a.shape[2]
    return np.add.reduceat(np.add.reduceat(per, re_, axis=0), ce, axis=1) / area


def _moving(blocks: np.ndarray, w: int, h: int) -> bool:
    """mpdecimate-style: the transition is not a near-duplicate (one block above the high level, or more blocks above
    the low level than mpdecimate's count limit)."""
    limit = JOIN_MOVING_LO_FRAC * max(1, w // 16) * max(1, h // 16)
    return bool((blocks > JOIN_MOVING_HI_LEVELS).any() or int((blocks > JOIN_MOVING_LO_LEVELS).sum()) > limit)


_SSIM_C1, _SSIM_C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2   # threshold-source: M (the SSIM stabilising constants K1=0.01, K2=0.03 of Wang et al. 2004 for 8-bit data)


def _block_ssim_min(a: np.ndarray, b: np.ndarray) -> float:
    """Lowest SSIM over the non-overlapping JOIN_BLOCK_PX blocks of the BT.709 luma of two RGB frames."""
    bs = max(1, min(JOIN_BLOCK_PX, a.shape[0], a.shape[1]))
    coef = np.array([0.2126, 0.7152, 0.0722])
    x, y = a.astype(np.float64) @ coef, b.astype(np.float64) @ coef
    h, w = (x.shape[0] // bs) * bs, (x.shape[1] // bs) * bs

    def blocks(z):
        return z[:h, :w].reshape(h // bs, bs, w // bs, bs).swapaxes(1, 2).reshape(h // bs, w // bs, -1)
    x, y = blocks(x), blocks(y)
    mx, my = x.mean(-1), y.mean(-1)
    cov = ((x - mx[..., None]) * (y - my[..., None])).mean(-1)
    s = ((2 * mx * my + _SSIM_C1) * (2 * cov + _SSIM_C2)) / ((mx ** 2 + my ** 2 + _SSIM_C1) * (x.var(-1) + y.var(-1) + _SSIM_C2))
    return float(s.min())


def _judge_join(res: ScanResult, t: int, number: int, frames: dict[int, np.ndarray]) -> None:
    """Is the transition into frame `t` (a join) a repeated frame? The section after the join starts on a keyframe,
    so even a repeated frame differs from the frame before by the keyframe step; the step is judged against the
    scene around it (issue #189 join matrix):
      - relative test, when the transition before or after the join is real motion (mpdecimate-style): over the blocks
        that move in those transitions, the join's mean difference is at most JOIN_REPEAT_RATIO of the larger
        neighbour's (a sliding-window ratio test as in shot-boundary detection, applied the other way round);
      - static test, when neither moves (a hold, or a change below the block floor such as grain or a slow fade):
        every 8x8 luma block of the two join frames keeps an SSIM of at least JOIN_STATIC_MIN_SSIM (a re-encoded
        repeat keeps its structure, a cut or a local content change does not)."""
    jt = t - 1
    cd = res.cell_dup[jt]
    active = np.zeros(cd.shape, bool)
    for k in (jt - 1, jt + 1):
        if 0 <= k < len(res.cell_dup):
            active |= ~res.cell_dup[k]
    rec: dict = {"join": number, "first_frame": t, "mean_difference": round(res.diffs[jt], 4),
                 "duplicate_cells": int(cd.sum()), "cells": int(cd.size), "active_cells": int(active.sum())}
    f_prev, f_join = frames[t - 1], frames[t]
    h, w = f_join.shape[:2]
    bj = _block_diffs(f_prev, f_join)
    refs = []
    for a, b in ((t - 2, t - 1), (t, t + 1)):
        if a in frames and b in frames:
            blk = _block_diffs(frames[a], frames[b])
            if _moving(blk, w, h):
                refs.append(blk)
    region = np.zeros(bj.shape, bool)
    for blk in refs:
        region |= blk > CELL_DUP_EPS_LEVELS
    if region.any():
        # plus the blocks the join itself changes strongly: with one moving neighbour only, an object that moves on
        # at the join leaves that neighbour's blocks (a clean join read 0.67 on the neighbour's blocks alone)
        region |= bj > JOIN_MOVING_HI_LEVELS
        ref = max(float(blk[region].mean()) for blk in refs)
        join = float(bj[region].mean())
        ratio = join / ref if ref > 0 else float("inf")
        dup = ratio <= JOIN_REPEAT_RATIO
        rec.update(test="relative", moving_blocks=int(region.sum()), blocks=int(bj.size),
                   join_block_difference=round(join, 3), neighbour_block_difference=round(ref, 3),
                   ratio=round(ratio, 4))
    else:
        ssim = _block_ssim_min(f_prev, f_join)
        dup = ssim >= JOIN_STATIC_MIN_SSIM
        rec.update(test="static", min_block_ssim=round(ssim, 4),
                   note="no moving transition on either side (static scene, or a change below the block floor such "
                        "as grain or a slow fade): judged by the structural similarity of the two join frames")
    rec["duplicate"] = bool(dup)
    res.full_dup[jt] = bool(dup)
    res.joins.append(rec)


def _check_outlier(res: ScanResult, d: list[float], ring: deque, t: int, seen: set) -> None:
    """Frame `t` is the first frame after a candidate run; the run is the k frames before it."""
    frames = dict(ring)
    for k in range(1, OUTLIER_MAX_RUN_FRAMES + 1):
        s, p = t - k, t - k - 1
        if p < 0 or p not in frames or (s, t - 1) in seen:
            continue
        d_in, d_out = d[s - 1], d[t - 1]
        if min(d_in, d_out) <= OUTLIER_MIN_DIFF_LEVELS:
            continue
        inner = [d[j - 1] for j in range(s + 1, t)]
        if inner and max(inner) > OUTLIER_SELF_RATIO * min(d_in, d_out):
            continue
        q = frames[t]
        dpq = _mad(frames[p], q)
        per_frame = [(min(_mad(frames[p], frames[j]), _mad(frames[j], q))) for j in range(s, t)]
        if min(per_frame) <= OUTLIER_MIN_DIFF_LEVELS or dpq > OUTLIER_NEIGHBOUR_RATIO * min(per_frame):
            continue
        seen.add((s, t - 1))
        res.outliers.append({"first_frame": s, "length": k, "jump_in": round(d_in, 3), "jump_out": round(d_out, 3),
                             "neighbour_difference": round(dpq, 3)})


def runs_of_true(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """(first transition index, length) of every run of True."""
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and flags[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def duplicate_summary(res: ScanResult) -> dict:
    """Counts of full-frame duplicates, runs, mid-motion stops and per-cell duplicates."""
    n = res.transitions
    dup_count = sum(res.full_dup)
    hist: dict[str, int] = {}
    stops: list[dict] = []
    for i, length in runs_of_true(res.full_dup):
        hist[str(length)] = hist.get(str(length), 0) + 1
        # real motion before and after the run: enough cells changed, not just an 8-bit rounding step of a slow fade
        inside = (i > 0 and i + length < n and res.active_cells[i - 1] >= MOTION_MIN_ACTIVE_CELLS
                  and res.active_cells[i + length] >= MOTION_MIN_ACTIVE_CELLS)
        if inside and DUP_RUN_MIN_FRAMES <= length <= DUP_RUN_MAX_FRAMES:
            stops.append({"first_frame": i, "last_frame": i + length, "duplicate_frames": length})
    cols, rows = res.grid
    if n:
        stack = np.stack(res.cell_dup)                    # transitions x rows x cols
        per_cell = stack.sum(axis=0)
        ratio = per_cell / n
        active = ratio < CELL_ACTIVE_MAX_DUP_RATIO
        not_full = ~np.array(res.full_dup)
        for j in res.joins:                                   # a keyframe step is not a cell-only duplicate
            not_full[j["first_frame"] - 1] = False
        only = (stack & active[None] & not_full[:, None, None])
        cell_only_total = int(only.sum())
        event_t = np.nonzero(only.reshape(n, -1).any(axis=1))[0]
        events = [{"frame": int(t) + 1, "cells": int(only[t].sum())} for t in event_t[:MAX_EVENTS]]
        cell_counts = per_cell.tolist()
        active_cells = int(active.sum())
    else:
        cell_only_total, events, cell_counts, active_cells = 0, [], [[0] * cols for _ in range(rows)], 0
    return {
        "frames": res.frames, "transitions": n, "size": [res.width, res.height], "grid": f"{cols}x{rows}",
        "full_frame_duplicates": dup_count,
        "full_frame_duplicate_ratio": round(dup_count / n, 5) if n else None,
        "run_length_histogram": hist, "mid_motion_stops": stops[:MAX_EVENTS], "mid_motion_stop_count": len(stops),
        "cell_duplicate_counts": cell_counts, "active_cells": active_cells,
        "cell_only_duplicates": cell_only_total, "cell_only_events": events, "joins": res.joins,
        "note": MEASUREMENT_NOTE,
    }


def regular_pattern(dup_transitions: Sequence[int]) -> dict:
    """Is the duplicate positions' spacing regular (a fixed repeat cadence) rather than random or a hold?"""
    if len(dup_transitions) < PATTERN_MIN_DUPS:
        return {"regular": False, "dups": len(dup_transitions)}
    gaps = np.diff(np.asarray(dup_transitions))
    med = float(np.median(gaps))
    share = float((np.abs(gaps - med) <= 1).mean())
    return {"regular": bool(share >= PATTERN_GAP_SHARE_MIN and med >= PATTERN_MIN_PERIOD),
            "dups": len(dup_transitions), "median_gap_frames": med, "gap_share_within_one": round(share, 3)}


# ------------------------------------------------------------------ gates

def gate_st01(paths: Sequence[Path], expected: Sequence[int] | None) -> dict:
    name = "per-section frame contract"
    thr = "each section frame count == its expected count (exact contract)"
    if not expected:
        return G.make_gate("ST01", name, G.NOTM, None, thr, LESSON, {"reason": "no --expected-frames"})
    rows, bad, unreadable = [], [], False
    for p, exp in zip(paths, expected):
        try:
            n = probe_media(p).video_frames
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError):
            n = None
        rows.append({"section": safe_name(p), "expected": exp, "frames": n})
        if n is None:
            unreadable = True
        elif n != exp:
            bad.append(safe_name(p))
    if bad:
        status = G.FAIL
    elif unreadable:
        status = G.NOTM
    else:
        status = G.PASS
    return G.make_gate("ST01", name, status, len(bad), thr, LESSON,
                       {"sections": rows, "mismatched": bad,
                        "tag": "M (frame counts are an exact contract)"})


def _uniform_sections(paths: Sequence[Path]) -> tuple[dict | None, str | None]:
    """(size/fps info of the first section, reason when the sections cannot be joined without scaling)."""
    first = None
    for p in paths:
        try:
            s = _probe(p)
            key = (int(s["width"]), int(s["height"]), _fps(s.get("r_frame_rate")))
        except (IndexError, KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError, json.JSONDecodeError):
            return None, f"section {safe_name(p)} has no readable video stream"
        if first is None:
            first = key
        elif key[:2] != first[:2]:
            return None, f"sections differ in size ({first[0]}x{first[1]} vs {key[0]}x{key[1]}); not scaled silently"
        elif key[2] != first[2]:
            return None, "sections differ in frame rate; not resampled silently"
    return {"width": first[0], "height": first[1], "fps": first[2]}, None


def parse_freezes(stderr: str, total_s: float) -> list[tuple[float, float]]:
    """(start, end) of every freeze in the order ffmpeg reported it; a freeze open at the end runs to `total_s`."""
    starts = [float(x) for x in re.findall(r"lavfi\.freezedetect\.freeze_start:\s*([0-9.]+)", stderr)]
    durs = [float(x) for x in re.findall(r"lavfi\.freezedetect\.freeze_duration:\s*([0-9.]+)", stderr)]
    out = [(s, s + du) for s, du in zip(starts, durs)]
    if len(starts) > len(durs):
        out.append((starts[-1], max(total_s, starts[-1])))
    return out


def gate_st02(paths: Sequence[Path], noise_db: float, min_duration_s: float, strict: bool,
              intended: Sequence[IntendedEvent] = ()) -> dict:
    name = "freeze at a join"
    thr = (f"no freeze (freezedetect n={noise_db}dB d={min_duration_s}s) with a frozen frame within "
           f"{JOIN_MARGIN_FRAMES} frames of a join")
    if len(paths) < 2:
        return G.make_gate("ST02", name, G.SKIP, None, thr, LESSON, {"reason": "fewer than two sections"})
    info, why = _uniform_sections(paths)
    if info is None or not info["fps"]:
        return G.make_gate("ST02", name, G.NOTM, None, thr, LESSON, {"reason": why or "frame rate unreadable"})
    try:
        counts = [probe_media(p).video_frames for p in paths]
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError):
        counts = [None]
    if any(not c for c in counts):
        return G.make_gate("ST02", name, G.NOTM, None, thr, LESSON, {"reason": "section frame count unreadable"})
    fps = info["fps"]
    join_frames, acc = [], 0
    for c in counts[:-1]:
        acc += c
        join_frames.append(acc)
    joins = [j / fps for j in join_frames]
    total = sum(counts) / fps
    cmd = [ffmpeg_path(), "-hide_banner", "-nostats", "-nostdin"]
    for p in paths:
        cmd += ["-i", str(p)]
    chains = [f"[{i}:v:0]settb=AVTB,setpts=PTS-STARTPTS[v{i}]" for i in range(len(paths))]
    joined = "".join(f"[v{i}]" for i in range(len(paths)))
    graph = ";".join(chains + [f"{joined}concat=n={len(paths)}:v=1:a=0[c]",
                                f"[c]freezedetect=n={noise_db}dB:d={min_duration_s}[o]"])
    cmd += ["-filter_complex", graph, "-map", "[o]", "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if r.returncode != 0:
        return G.make_gate("ST02", name, G.NOTM, None, thr, LESSON,
                           {"reason": scrub_text(f"ffmpeg concat/freezedetect failed (rc={r.returncode}): "
                                                 f"{r.stderr.strip()}")[-300:]})
    freezes = parse_freezes(r.stderr, total)
    touching, other, declared = [], [], []
    for s, e in freezes:
        # frame indices: the first frozen frame and the last one (the freeze ends at the first moving frame); a join
        # is touched when a frozen frame lies in the JOIN_MARGIN_FRAMES frames before it or after it, counted alike
        first_f, last_f = round(s * fps), round(e * fps) - 1
        hit = [i for i, jf in enumerate(join_frames)
               if last_f >= jf - JOIN_MARGIN_FRAMES and first_f <= jf + JOIN_MARGIN_FRAMES - 1]
        row = {"start_s": round(s, 4), "end_s": round(e, 4), "joins": hit}
        kind, ev = classify_span(first_f, last_f, intended, intended_kinds=HOLD_KINDS, cut_kinds=frozenset())
        if hit and ev is not None:               # a declared hold covering the whole freeze
            declared.append({**row, "event_kind": ev.kind, "event_frames": [ev.start, ev.end]})
            continue
        (touching if hit else other).append(row)
    detail = {"joins_s": [round(j, 4) for j in joins], "freezes_at_joins": touching[:MAX_EVENTS],
              "declared_holds": declared[:MAX_EVENTS],
              "freezes_elsewhere": len(other), "margin_frames": JOIN_MARGIN_FRAMES, "note": MEASUREMENT_NOTE}
    return G.make_gate("ST02", name, _status(strict, bool(touching)), len(touching), thr, LESSON, detail)


def gate_st03(res: ScanResult, strict: bool) -> dict:
    name = "duplicate frames"
    thr = (f"no mid-motion stop ({DUP_RUN_MIN_FRAMES}-{DUP_RUN_MAX_FRAMES} duplicates between transitions that change "
           f">= {MOTION_MIN_ACTIVE_CELLS} grid cells); duplicate = frame mean abs difference <= {DUP_EPS_LEVELS} levels, "
           f"cell <= {CELL_DUP_EPS_LEVELS}; a join transition is a duplicate when its difference over the moving blocks "
           f"is <= {JOIN_REPEAT_RATIO} of the neighbouring motion, or with no motion around it when every 8x8 block keeps "
           f"SSIM >= {JOIN_STATIC_MIN_SSIM}; the duplicate counts are reported either way")
    det = duplicate_summary(res)
    found = det["mid_motion_stop_count"] > 0
    status = _status(strict, found)
    if res.joins_unknown:
        det["joins_unknown"] = res.joins_unknown
        status = _joins_unknown_status(status)
    return G.make_gate("ST03", name, status, det["full_frame_duplicate_ratio"], thr, LESSON, det)


def gate_st04(res: ScanResult, strict: bool, intended: Sequence[IntendedEvent] = ()) -> dict:
    name = "outlier runs"
    thr = (f"no run of 1-{OUTLIER_MAX_RUN_FRAMES} frames that differs from the frames before and after it "
           f"(by >= {OUTLIER_MIN_DIFF_LEVELS} levels) while those two agree; runs inside a declared "
           "flash/pop/glitch/cut event (--intended) are excluded")
    defects, declared = [], []
    for o in res.outliers:
        kind, ev = classify_span(o["first_frame"], o["first_frame"] + o["length"] - 1, intended,
                                 intended_kinds=FLICKER_KINDS, cut_kinds=CUT_KINDS)
        if ev is None:
            defects.append(o)
        else:
            declared.append({**o, "event_kind": ev.kind, "event_frames": [ev.start, ev.end]})
    det = {"outlier_runs": defects[:MAX_EVENTS], "declared_runs": declared[:MAX_EVENTS], "frames": res.frames,
           "note": MEASUREMENT_NOTE}
    status = _status(strict, bool(defects))
    if res.joins_unknown:                 # ST04 does not use the joins: a note, never a status change
        det["joins_unknown"] = res.joins_unknown
        det["joins_unknown_note"] = "outlier runs do not depend on the joins; the status is unchanged"
    return G.make_gate("ST04", name, status, len(defects), thr, LESSON, det)


def gate_st05(sources: Sequence[Path], comp_fps: float | None, strict: bool) -> dict:
    name = "source clip frame rate and duplicates"
    thr = ("r_frame_rate == avg_frame_rate == composition fps (rel. tol "
           f"{SOURCE_FPS_REL_TOL}); no regular duplicate pattern")
    rows, flagged, failed = [], 0, None
    for p in sources:
        try:
            s = _probe(p)
            r_fps, a_fps = _fps(s.get("r_frame_rate")), _fps(s.get("avg_frame_rate"))
            res = scan_frames(rgb_frames(p), (1, 1), outliers=False)
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, RuntimeError, ValueError, SystemExit) as e:
            failed = scrub_text(f"{type(e).__name__}: {e}")
            rows.append({"source": safe_name(p), "error": failed})
            continue
        dup_idx = [i for i, f in enumerate(res.full_dup) if f]
        pat = regular_pattern(dup_idx)
        issues = []
        ratio = len(dup_idx) / res.transitions if res.transitions else None
        native = round(r_fps * (1.0 - ratio), 3) if pat["regular"] and r_fps and ratio is not None else None

        def differ(a, b):
            return a is not None and b is not None and abs(a - b) > SOURCE_FPS_REL_TOL * max(a, b)
        if differ(r_fps, a_fps):
            issues.append("r_frame_rate differs from avg_frame_rate (variable frame rate)")
        if comp_fps is not None and differ(r_fps, comp_fps):
            issues.append("r_frame_rate differs from the composition fps")
        if pat["regular"]:
            issues.append("regular duplicate pattern" + (f" (native rate about {native:g} fps)" if native else ""))
        row = {"source": safe_name(p), "r_frame_rate": r_fps, "avg_frame_rate": a_fps, "composition_fps": comp_fps,
               "frames": res.frames, "duplicate_frames": len(dup_idx),
               "duplicate_ratio": round(ratio, 5) if ratio is not None else None, "pattern": pat, "issues": issues}
        if native is not None:
            row["estimated_native_fps"] = native
        rows.append(row)
        flagged += bool(issues)
    # a source that could not be read is not measured: NOTM whatever the other sources show
    status = G.NOTM if failed else _status(strict, flagged > 0)
    return G.make_gate("ST05", name, status, flagged, thr, LESSON, {"sources": rows, "note": MEASUREMENT_NOTE})


def gate_st06(paths: Sequence[Path]) -> dict:
    name = "seam lightness"
    thr = "measurement only: PASS when every seam could be measured, never WARN or FAIL"
    if len(paths) < 2:
        return G.make_gate("ST06", name, G.SKIP, None, thr, LESSON, {"reason": "fewer than two sections"})
    lstar, joins = [], []
    for p in paths:
        try:
            info = video_info(p)
            n = probe_media(p).video_frames
            if not n:
                raise ValueError("no frames")
            flt, _ = decode_filter(info)
            got = read_video_frames(p, [0, n - 1], flt)
            lstar.append((float(srgb_to_lab(got[0])[..., 0].mean()), float(srgb_to_lab(got[n - 1])[..., 0].mean())))
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, KeyError, IndexError, ValueError,
                RuntimeError, SystemExit):
            return G.make_gate("ST06", name, G.NOTM, None, thr, LESSON,
                               {"reason": f"section {safe_name(p)} has no readable video frames"})
    for i in range(len(paths) - 1):
        last, first = lstar[i][1], lstar[i + 1][0]
        joins.append({"join": i + 1, "last_frame_L": round(last, 3), "next_first_frame_L": round(first, 3),
                      "delta_L": round(first - last, 3)})
    worst = max(abs(j["delta_L"]) for j in joins)
    return G.make_gate("ST06", name, G.PASS, round(worst, 3), thr, LESSON,
                       {"joins": joins, "unit": "CIELAB L* (0-100)", "informational": True, "note": MEASUREMENT_NOTE})


# ------------------------------------------------------------------ driver

def _join_frames(sections: Sequence[Path], input_path: Path | None) -> tuple[list[int], str | None]:
    """(frame index of the first frame of every section after the first, why they are unknown or None). With a joined
    `--input` the section frame counts must add up to the input's, otherwise the joins cannot be located."""
    if len(sections) < 2:
        return [], None
    try:
        counts = [probe_media(p).video_frames for p in sections]
        if any(not c for c in counts):
            return [], "joins unknown: a section frame count is unreadable"
        if input_path is not None:
            n_in = probe_media(input_path).video_frames
            if n_in != sum(counts):
                return [], f"joins unknown: input has {n_in} frames, sections sum to {sum(counts)}"
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, ValueError):
        return [], "joins unknown: a frame count could not be read"
    out, acc = [], 0
    for c in counts[:-1]:
        acc += c
        out.append(acc)
    return out, None

def run(*, sections: Sequence[Path] = (), expected_frames: Sequence[int] | None = None, input_path: Path | None = None,
        sources: Sequence[Path] = (), fps: float | None = None, grid: tuple[int, int] = DEFAULT_GRID,
        strict: bool = False, only: set[str] | None = None, freeze_noise_db: float = STITCH_FREEZE_NOISE_DB,
        freeze_min_duration_s: float = DEFAULT_FREEZE_MIN_DURATION_S,
        intended: Sequence[IntendedEvent] = ()) -> dict:
    if not (sections or input_path or sources):
        raise ValueError("give --sections, --input and/or --source")
    if expected_frames is not None and len(expected_frames) != len(sections):
        raise ValueError(f"--expected-frames has {len(expected_frames)} entries, --sections has {len(sections)}")
    if only is not None:
        unknown = only - set(ALL_GATES)
        if not only or unknown:
            raise ValueError(f"unknown gate ids: {sorted(unknown)}")
    want = lambda g: only is None or g in only  # noqa: E731

    inputs: dict[str, str] = {}
    for label, p in [(f"section{i + 1}", p) for i, p in enumerate(sections)] + \
                    ([("input", input_path)] if input_path else []) + \
                    [(f"source{i + 1}", p) for i, p in enumerate(sources)]:
        inputs[f"{label}:{safe_name(p)}"] = G.sha256_file(p)

    out: list[dict] = []
    if sections and want("ST01"):
        out.append(gate_st01(sections, expected_frames))
    if sections and want("ST02"):
        out.append(gate_st02(sections, freeze_noise_db, freeze_min_duration_s, strict, intended))
    scan_inputs = [input_path] if input_path else list(sections)
    if scan_inputs and (want("ST03") or want("ST04")):
        why = None
        if not input_path and len(scan_inputs) > 1:
            _, why = _uniform_sections(scan_inputs)
        res = None
        if why is None:
            try:
                join_frames, unknown = _join_frames(sections, input_path)
                res = scan_frames(concat_frames(scan_inputs), grid, outliers=want("ST04"),
                                  joins=join_frames)
                res.joins_unknown = unknown
            except (RuntimeError, ValueError, subprocess.CalledProcessError) as e:
                why = scrub_text(str(e))
        for gid, fn, nm in (("ST03", gate_st03, "duplicate frames"), ("ST04", gate_st04, "outlier runs")):
            if not want(gid):
                continue
            if res is None:
                out.append(G.make_gate(gid, nm, G.NOTM, None, None, LESSON, {"reason": why}))
            else:
                out.append(fn(res, strict, intended) if gid == "ST04" else fn(res, strict))
    if sources and want("ST05"):
        out.append(gate_st05(sources, fps, strict))
    if len(sections) >= 2 and want("ST06"):
        out.append(gate_st06(sections))
    out.sort(key=lambda g: g["id"])
    return G.make_result(TOOL, TOOL_VERSION, out, inputs)


def _parse_only(raw: str) -> set[str]:
    out = {p.strip() for p in raw.split(",") if p.strip()}
    if not out:
        raise ValueError("--only must not be empty")
    return out


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stitch-audit", description="Stitching checks ST01-ST06 for sectioned renders.")
    ap.add_argument("--sections", default=None, help="comma-separated section videos in join order")
    ap.add_argument("--expected-frames", default=None,
                    help="comma-separated exact frame count of each section (same length as --sections)")
    ap.add_argument("--input", default=None, help="one joined video for ST03/ST04 (default: the sections concatenated)")
    ap.add_argument("--source", action="append", default=[], help="source clip for ST05 (repeatable)")
    ap.add_argument("--fps", type=float, default=None, help="composition frame rate for ST05")
    ap.add_argument("--grid", default="12x8", help="per-cell duplicate grid, columns x rows (default 12x8)")
    ap.add_argument("--freeze-noise-db", type=float, default=STITCH_FREEZE_NOISE_DB,
                    help="ST02 freezedetect noise floor in dB (default -45: the -60 dB of final-mux is below the "
                         "keyframe step at a join and misses a freeze there)")
    ap.add_argument("--intended", default=None,
                    help="JSON file of declared intended events (intended-events/1); ST04 excludes outlier runs inside a "
                         "declared flash, pop, glitch or cut (frame indices of the scanned stream)")
    ap.add_argument("--freeze-min-duration-s", type=float, default=DEFAULT_FREEZE_MIN_DURATION_S,
                    help="ST02 freezedetect minimum duration")
    ap.add_argument("--strict", action="store_true", help="a finding in ST02-ST05 is FAIL instead of WARN")
    ap.add_argument("--only", default=None, help="comma-separated gate ids from ST01..ST06")
    ap.add_argument("-o", "--output", default=None, help="JSON output file (stdout if omitted)")
    x = ap.parse_args(argv)
    try:
        sections = _paths(x.sections) if x.sections else []
        intended = load_intended(x.intended) if x.intended else []
        expected = _int_list(x.expected_frames, "--expected-frames") if x.expected_frames else None
        doc = run(sections=sections, expected_frames=expected, input_path=Path(x.input) if x.input else None,
                  sources=[Path(s) for s in x.source], fps=x.fps, grid=parse_grid(x.grid), strict=x.strict,
                  only=_parse_only(x.only) if x.only else None, freeze_noise_db=x.freeze_noise_db,
                  freeze_min_duration_s=x.freeze_min_duration_s, intended=intended)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(scrub_text(f"io error: {type(e).__name__}: {e}"), file=sys.stderr)
        return G.EXIT_IO
    except (ValueError, IntendedError) as e:
        print(f"usage error: {scrub_text(str(e))}", file=sys.stderr)
        return G.EXIT_USAGE
    except Exception as e:  # noqa: BLE001 - exit-code contract: internal errors are 4, never FAIL
        print(scrub_text(f"internal error: {type(e).__name__}: {e}"), file=sys.stderr)
        return G.EXIT_INTERNAL
    if x.output:
        try:
            G.write(x.output, doc)
        except OSError as e:
            print(scrub_text(f"io error: {type(e).__name__}: {e}"), file=sys.stderr)
            return G.EXIT_IO
    else:
        print(G.dumps(doc))
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
