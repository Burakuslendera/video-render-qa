"""voice-cut-audit: speech-cut candidates in a narration or mix WAV, with listening clips (REPORT-ONLY).

The tool ranks candidates and writes short clips so that an ear can decide; it never FAILs. Gate ids (namespace ``VA``):

  VA00  audio analysed       always PASS: sample rate, channels, duration, peak
  VA01  digital zero         runs of exact-zero samples (|x| < 1 LSB, all channels) inside speech-level audio
  VA02  level jump           permanent step of the 400 ms RMS level (all pieces of the 2 s before vs the 2 s after)
  VA03  clipping             runs of >= 3 consecutive samples at the file's peak magnitude, near full scale
  VA04  plosive burst        10-50 ms burst of 85-385 Hz band energy above the local median (butter band-pass)
  VA05  word-timing snap     (--words) each word edge moved to the nearest envelope rise/fall within +-200 ms
  VA06  changed ranges       (--previous) candidates are kept only where the audio differs from the previous file

Integrated loudness and true peak are not measured here: ``final-mux`` FM03 does that on the encoded deliverable.
Only the sample-clipping count is new.

Without candidates a gate is PASS; with candidates it is INFO (WARN only with ``--warn``). Nothing is FAIL. ``VA00``
("audio analysed") is always PASS: ``gates.overall`` ignores INFO, so without it a document whose every gate carries
candidates would read NOTM to other tools. The CLI exits 0 whenever the audit ran; 2: unusable input; 3: unreadable
or missing file; 4: internal error.
Insufficient data (a file shorter than the analysis spans) is INFO with ``detail.reason``, not NOTM, so that a short
clip never turns a report-only run into exit 1.

  python -m render_qa.voice_cut_audit --audio mix.wav [--words words.json] [--words-out fixed.json]
         [--previous old.wav | old-report.json] [--clips-dir clips/] [--max-clips 20] [--warn] [-o result.json]

Inputs: WAV read with the stdlib ``wave`` module: 8/16/24/32-bit integer PCM. 32-bit float WAV is not readable by
``wave`` (unknown format 3) and ends with a usage error (exit 2). Channels: digital zero needs every channel to be
zero, clipping is measured per channel, everything else uses the channel mean.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from . import gates as G
from .config import guard as _config_guard
from .pathscrub import safe_name, scrub_text
from .word_timings import WordTiming, WordTimingsError, load_word_timings

TOOL = "render_qa.voice_cut_audit"
TOOL_VERSION = "0.1.0"
LESSON = None  # no lesson id is registered for the audio audit yet
CLIP_SECONDS = 3.0  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; listening clip length centred on the candidate)
EPS_DB = -120.0     # threshold-source: M (numeric floor of a dB conversion, below any 24-bit level; not a detector bound)
KINDS = ("digital_zero", "level_jump", "clipping", "plosive")
GATE_OF = {"digital_zero": "VA01", "level_jump": "VA02", "clipping": "VA03", "plosive": "VA04"}
GATE_NAME = {"VA00": "audio analysed", "VA01": "digital-zero runs in speech", "VA02": "permanent level jump", "VA03": "sample clipping",
             "VA04": "plosive burst (85-385 Hz)", "VA05": "word-timing snap", "VA06": "changed ranges"}
CLIP_PREFIX = {"digital_zero": "zero", "level_jump": "jump", "clipping": "clip", "plosive": "plosive"}


class AudioError(ValueError):
    """The audio (or a companion file) cannot be analysed; a usage error, exit 2."""


@dataclass
class Thresholds:
    # --- VA01 digital zero
    min_zero_ms: float = 2.0            # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; shortest all-channel exact-zero run reported, speech never holds 2 ms of exact zeros at 48 kHz)
    flank_ms: float = 100.0             # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; length of the RMS window on each side of a zero run)
    speech_floor_dbfs: float = -45.0    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; both flanks at or above this RMS make the run inside speech, a -75 dBFS room tone is below it)
    # --- VA02 level jump
    jump_window_s: float = 0.4          # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; momentary-loudness window, as in BS.1770 / EBU R128 momentary)
    jump_hop_s: float = 0.1             # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; hop of the level series, sets the step position resolution)
    jump_db: float = 3.0                # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; gap between the closest pieces on the two sides, about 1.5 dB below the median step, so a 6 dB join reads 4.3-4.5)
    jump_persist_s: float = 2.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; each side must hold its level this long, a 0.7 s word at +12 dB is not a step)
    jump_parts: int = 4                 # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; pieces per side that must all agree, a loud word cannot fill four)
    jump_gate_dbfs: float = -60.0       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; level windows below this are pauses and are left out of the medians)
    jump_min_active: float = 0.5        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; fraction of the persist span that must be above the gate to judge a side)
    # --- VA03 clipping
    clip_run: int = 3                   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; consecutive samples at the peak magnitude that make a clipped run)
    clip_lsb: float = 1.0               # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a sample within this many 16-bit LSBs of the channel peak counts as at the peak)
    clip_near_fs_dbfs: float = -1.0     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; clipping is only reported when the channel peak is at or above this level)
    clip_merge_ms: float = 50.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; clipped runs closer than this are one candidate)
    # --- VA04 plosive
    plosive_lo_hz: float = 85.0         # threshold-source: M (plosive pop band 85-385 Hz as named in the issue and the usual 'pop' range of broadcast audio guides)
    plosive_hi_hz: float = 385.0        # threshold-source: M (upper edge of the 85-385 Hz plosive band)
    plosive_frame_ms: float = 10.0      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; band-energy frame length)
    plosive_hop_ms: float = 5.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; band-energy hop)
    plosive_median_s: float = 0.5       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; half-width of the local median of the band level of the speech frames)
    plosive_burst_db: float = 12.0      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; band level above the local median that starts a burst)
    plosive_min_ms: float = 10.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; shortest burst, shorter is a click)
    plosive_max_ms: float = 50.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; longest burst, longer is voiced speech and not a pop)
    plosive_band_fraction: float = 0.5  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; share of the frame energy inside the band, a pop is low-frequency dominated)
    plosive_min_active: int = 5         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; speech frames needed in the median window, else the reference is the floor)
    plosive_floor_dbfs: float = -50.0   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a frame whose mean-square level is below this is not speech and a band level below it is never a burst)
    edge_guard_ms: float = 20.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a zero run that starts or ends this close to a file edge is not inside speech)
    # --- VA05 word snap
    snap_frame_ms: float = 10.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope frame of the word snap)
    snap_hop_ms: float = 5.0            # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope hop of the word snap, sets the edge resolution)
    snap_moved_ms: float = 0.05         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; an edge that moved by more than this counts as moved)
    snap_window_s: float = 0.2          # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a word edge moves to an envelope edge at most this far)
    snap_gap_close_ms: float = 60.0     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; inactive gaps shorter than this inside a word are closed, syllable dips)
    snap_min_active_ms: float = 40.0    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; shorter active runs are blips, not words)
    snap_activity_frac: float = 0.5     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; activity level between the 10th and 90th percentile of the dB envelope)
    snap_min_range_db: float = 12.0     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; the envelope needs this dB spread (p90 - p10), else there are no pauses to snap to)
    snap_min_word_ms: float = 20.0      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a snapped word keeps at least this length)
    snap_report_ms: float = 40.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a word edge moved by more than this is reported as a finding)
    # --- VA06 changed ranges
    align_max_offset_s: float = 2.0     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; largest start offset between the two files searched)
    align_coarse_hz: float = 200.0      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope rate of the coarse alignment)
    align_coarse_smooth_ms: float = 20.0  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope smoothing of the coarse alignment)
    align_fine_hz: float = 1000.0       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope rate of the refinement, sets the offset resolution to about 1 ms)
    align_fine_smooth_ms: float = 8.0   # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope smoothing of the refinement, longer than a pitch period)
    align_refine_ms: float = 15.0       # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; the refinement searches this far around the coarse lag)
    align_min_score: float = 0.5        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; normalised envelope correlation needed to trust the alignment)
    diff_frame_ms: float = 20.0         # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; envelope frame of the comparison)
    diff_db: float = 3.0                # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; level difference of a frame that counts as changed)
    diff_merge_ms: float = 100.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; changed frames closer than this are one range)
    diff_min_ms: float = 50.0           # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; shortest changed range reported, unless a frame differs by diff_strong_db)
    diff_strong_db: float = 12.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a range shorter than diff_min_ms is kept when a frame differs by this much, a 20 ms digital-zero edit reads 100 dB)
    diff_unmatched_ms: float = 100.0    # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; material present in only one file (head or tail) is a changed range when longer than this)
    report_match_ms: float = 100.0      # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; with a previous report, a candidate of the same kind this close to an old one is not new)
    diff_margin_ms: float = 50.0        # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; a candidate within this of a changed range counts as overlapping it)
    # --- reporting
    max_candidates: int = 200           # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; candidates stored per gate, the rest is counted)


# ------------------------------------------------------------------------------------------------ reading

@dataclass
class Audio:
    sr: int
    x: np.ndarray        # (frames, channels) float64 in [-1, 1)
    bits: int            # container sample width in bits

    @property
    def n(self) -> int:
        return int(self.x.shape[0])

    @property
    def duration(self) -> float:
        return self.n / self.sr

    @property
    def mono(self) -> np.ndarray:
        return self.x.mean(axis=1) if self.x.shape[1] > 1 else self.x[:, 0]

    @property
    def lsb(self) -> float:
        return 1.0 / float(2 ** (self.bits - 1))


def read_wav(path: str | Path) -> Audio:
    """Read an integer-PCM WAV with the stdlib ``wave`` module. ``AudioError`` for anything else."""
    try:
        with wave.open(str(path), "rb") as w:
            ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        text = str(e)
        if "unknown format" in text:
            text += " (32-bit float and other non-PCM WAV files are not readable by the stdlib wave module; convert to 16/24-bit PCM)"
        raise AudioError(scrub_text(f"not a readable PCM WAV: {text}")) from e
    if n == 0 or ch < 1 or sr <= 0:
        raise AudioError("the WAV holds no audio frames")
    if width == 1:
        v = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        v = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        i = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        i = np.where(i & 0x800000, i - 0x1000000, i)
        v = i.astype(np.float64) / 8388608.0
    elif width == 4:
        v = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise AudioError(f"unsupported sample width {width} bytes")
    return Audio(sr, v.reshape(-1, ch), width * 8)


def write_clip(path: Path, a: Audio, start: int, stop: int) -> None:
    """16-bit PCM WAV of ``a.x[start:stop]`` (rounded, clipped to the 16-bit range), stdlib ``wave`` only."""
    seg = np.clip(np.round(a.x[start:stop] * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.x.shape[1])
        w.setsampwidth(2)
        w.setframerate(a.sr)
        w.writeframes(seg.tobytes())


# ------------------------------------------------------------------------------------------------ helpers

def _db(p: np.ndarray | float) -> np.ndarray | float:
    """10 log10 of a power, floored at EPS_DB."""
    return np.maximum(10.0 * np.log10(np.maximum(p, 1e-30)), EPS_DB)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of the runs of True."""
    if mask.size == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _window_power(x2: np.ndarray, start: int, stop: int) -> float:
    start, stop = max(0, start), min(len(x2), stop)
    return float(x2[start:stop].mean()) if stop > start else 0.0


def _frame_power(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Mean power of every full frame (cumulative sum, so any length is cheap)."""
    if len(x) < frame:
        return np.empty(0)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(0, len(x) - frame + 1, hop)
    return (c[starts + frame] - c[starts]) / frame


def _cand(kind: str, start_s: float, end_s: float, value: float, unit: str, **extra: Any) -> dict:
    d = {"kind": kind, "start_s": round(float(start_s), 4), "end_s": round(float(end_s), 4),
         "value": round(float(value), 3), "unit": unit}
    d.update(extra)
    return d


# ------------------------------------------------------------------------------------------------ VA01 digital zero

def digital_zero(a: Audio, th: Thresholds) -> tuple[list[dict], dict]:
    z = np.all(np.abs(a.x) < a.lsb, axis=1)
    min_n = max(1, int(round(th.min_zero_ms * a.sr / 1000.0)))
    flank = max(1, int(round(th.flank_ms * a.sr / 1000.0)))
    guard = int(round(th.edge_guard_ms * a.sr / 1000.0))
    x2 = a.mono ** 2
    out: list[dict] = []
    runs_seen = 0
    for s, e in _runs(z):
        if e - s < min_n:
            continue
        runs_seen += 1
        if s < guard or e > a.n - guard:  # at the very start or end: not inside speech
            continue
        before = _db(_window_power(x2, s - flank, s))
        after = _db(_window_power(x2, e, e + flank))
        if min(before, after) < th.speech_floor_dbfs:
            continue
        out.append(_cand("digital_zero", s / a.sr, e / a.sr, (e - s) * 1000.0 / a.sr, "ms",
                         flank_before_dbfs=round(float(before), 1), flank_after_dbfs=round(float(after), 1)))
    return out, {"zero_runs_total": runs_seen, "min_zero_ms": th.min_zero_ms}


# ------------------------------------------------------------------------------------------------ VA02 level jump

def level_series(a: Audio, th: Thresholds) -> np.ndarray:
    w = int(round(th.jump_window_s * a.sr))
    h = int(round(th.jump_hop_s * a.sr))
    return _db(_frame_power(a.mono, w, h)) if a.n >= w else np.empty(0)


def level_jump_curve(L: np.ndarray, th: Thresholds) -> np.ndarray:
    """Conservative step size at every hop-grid boundary b (time b * hop), NaN where a side lacks data.

    The ``jump_persist_s`` span before the boundary and the same span after it are each cut into ``jump_parts``
    pieces; the median level of the active windows (above the gate) of every piece is taken. If all pieces after the
    boundary are above all pieces before it (or all below), the value is the gap between the closest two (positive:
    louder after), otherwise 0. A short loud word fills only part of a span, so some piece stays at the old level
    and the gap closes; a permanent step moves every piece."""
    n = int(round(th.jump_persist_s / th.jump_hop_s))
    q = max(1, n // th.jump_parts)
    straddle = int(math.ceil(th.jump_window_s / th.jump_hop_s)) - 1  # windows that cross the boundary are skipped
    nb = len(L)
    out = np.full(nb, np.nan)
    for b in range(n + straddle, nb - n + 1):
        left = L[b - straddle - n:b - straddle]
        right = L[b:b + n]
        lm, rm = [], []
        for p in range(th.jump_parts):
            lo, hi = left[p * q:(p + 1) * q], right[p * q:(p + 1) * q]
            lo, hi = lo[lo >= th.jump_gate_dbfs], hi[hi >= th.jump_gate_dbfs]
            if len(lo):
                lm.append(float(np.median(lo)))
            if len(hi):
                rm.append(float(np.median(hi)))
        if len(lm) < th.jump_parts - 1 or len(rm) < th.jump_parts - 1:  # a pause may swallow one piece, not more
            continue
        if min(rm) > max(lm):
            out[b] = min(rm) - max(lm)
        elif max(rm) < min(lm):
            out[b] = max(rm) - min(lm)
        else:
            out[b] = 0.0
    return out


def _step_time(L: np.ndarray, b: int, th: Thresholds) -> tuple[float, float]:
    """Least-squares single change point of the active level windows around boundary ``b``: (time_s, median step dB)."""
    n = int(round(th.jump_persist_s / th.jump_hop_s))
    lo, hi = max(0, b - n), min(len(L), b + n)
    idx = np.arange(lo, hi)
    keep = L[lo:hi] >= th.jump_gate_dbfs
    idx, v = idx[keep], L[lo:hi][keep]
    if len(v) < 4:
        return b * th.jump_hop_s, 0.0
    best, best_s = 1, np.inf
    c1, c2 = np.cumsum(v), np.cumsum(v * v)
    for k in range(2, len(v) - 1):
        sl = c2[k - 1] - c1[k - 1] ** 2 / k
        m = len(v) - k
        sr = (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / m
        if sl + sr < best_s:
            best, best_s = k, sl + sr
    step = float(np.median(v[best:]) - np.median(v[:best]))
    return float(idx[best]) * th.jump_hop_s, step


def level_jumps(a: Audio, th: Thresholds) -> tuple[list[dict], dict]:
    L = level_series(a, th)
    n = int(round(th.jump_persist_s / th.jump_hop_s))
    straddle = int(math.ceil(th.jump_window_s / th.jump_hop_s)) - 1
    if len(L) < 2 * n + straddle + 1:
        return [], {"reason": f"audio shorter than {2 * th.jump_persist_s + th.jump_window_s:.1f} s", "max_abs_jump_db": None}
    curve = level_jump_curve(L, th)
    absj = np.abs(np.nan_to_num(curve, nan=0.0))
    out: list[dict] = []
    work = absj.copy()
    while True:
        b = int(np.argmax(work))
        if work[b] < th.jump_db:
            break
        t, step = _step_time(L, b, th)
        out.append(_cand("level_jump", t - th.jump_hop_s, t + th.jump_window_s, curve[b], "dB", at_s=round(t, 3),
                         median_step_db=round(step, 2)))
        work[max(0, b - n):b + n + 1] = 0.0
    out.sort(key=lambda c: c["start_s"])
    return out, {"max_abs_jump_db": round(float(absj.max()), 2) if len(absj) else None}


# ------------------------------------------------------------------------------------------------ VA03 clipping

def clipping(a: Audio, th: Thresholds) -> tuple[list[dict], dict]:
    near_fs = 10.0 ** (th.clip_near_fs_dbfs / 20.0)
    tol = th.clip_lsb / 32768.0
    merge = int(round(th.clip_merge_ms * a.sr / 1000.0))
    runs: list[tuple[int, int, int]] = []  # (start, stop, channel)
    peaks = []
    for c in range(a.x.shape[1]):
        ch = a.x[:, c]
        pk = float(np.max(np.abs(ch)))
        peaks.append(pk)
        if pk < near_fs:
            continue
        hit = np.abs(ch) >= pk - tol
        pos, neg = hit & (ch > 0), hit & (ch < 0)  # a run never spans both polarities
        for m in (pos, neg):
            runs.extend((s, e, c) for s, e in _runs(m) if e - s >= th.clip_run)
    runs.sort()
    groups: list[list[tuple[int, int, int]]] = []
    for r in runs:
        if groups and r[0] - groups[-1][-1][1] <= merge:
            groups[-1].append(r)
        else:
            groups.append([r])
    out = []
    for g in groups:
        clipped = sum(e - s for s, e, _ in g)
        out.append(_cand("clipping", g[0][0] / a.sr, g[-1][1] / a.sr, clipped, "samples", runs=len(g),
                         longest_run=max(e - s for s, e, _ in g), channels=sorted({c for _, _, c in g})))
    peak_db = float(20.0 * math.log10(max(max(peaks), 1e-12)))
    return out, {"peak_dbfs": round(peak_db, 2), "peak_near_full_scale": bool(max(peaks) >= near_fs)}


# ------------------------------------------------------------------------------------------------ VA04 plosive

def _band(a: Audio, th: Thresholds) -> np.ndarray:
    hi = min(th.plosive_hi_hz, a.sr / 2 * 0.9)
    if hi <= th.plosive_lo_hz:
        raise AudioError(f"sample rate {a.sr} Hz is too low for the {th.plosive_lo_hz:g}-{th.plosive_hi_hz:g} Hz band")
    sos = signal.butter(4, [th.plosive_lo_hz, hi], btype="bandpass", fs=a.sr, output="sos")
    return signal.sosfiltfilt(sos, a.mono)


def _active_median(values: np.ndarray, active: np.ndarray, size: int, fallback: float, min_active: int) -> np.ndarray:
    """Sliding median of ``values`` over the ``active`` frames only (centred window of ``size`` frames); where fewer
    than ``min_active`` frames of the window are active the result is ``fallback``."""
    half = size // 2
    v = np.where(active, values, np.nan)
    padded = np.concatenate([np.full(half, np.nan), v, np.full(half, np.nan)])
    view = np.lib.stride_tricks.sliding_window_view(padded, size)
    out = np.empty(len(values))
    for i0 in range(0, len(values), 2048):  # chunks keep the window matrix small on long files
        w = view[i0:i0 + 2048]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN window: handled by the count below
            med = np.nanmedian(w, axis=1)
        out[i0:i0 + 2048] = np.where(np.sum(~np.isnan(w), axis=1) >= min_active, med, fallback)
    return out


def plosive_frames(a: Audio, th: Thresholds) -> dict:
    """Per-frame band level, local median of the speech frames, excess and band fraction (shared by the detector
    and the matrix script). Levels are 10 log10 of the mean square (dB re full-scale square wave)."""
    frame = max(2, int(round(th.plosive_frame_ms * a.sr / 1000.0)))
    hop = max(1, int(round(th.plosive_hop_ms * a.sr / 1000.0)))
    band = _frame_power(_band(a, th), frame, hop)
    total = _frame_power(a.mono, frame, hop)
    if len(band) == 0:
        return {"frame": frame, "hop": hop, "band_db": band, "excess_db": band, "fraction": band}
    band_db = _db(band)
    size = max(3, 2 * int(round(th.plosive_median_s * a.sr / hop)) + 1)
    med = _active_median(band_db, _db(total) >= th.plosive_floor_dbfs, size, th.plosive_floor_dbfs,
                         th.plosive_min_active)
    frac = np.where(total > 1e-30, band / np.maximum(total, 1e-30), 0.0)
    return {"frame": frame, "hop": hop, "band_db": band_db, "median_db": med, "excess_db": band_db - med,
            "fraction": frac}


def plosives(a: Audio, th: Thresholds) -> tuple[list[dict], dict]:
    f = plosive_frames(a, th)
    if len(f["band_db"]) == 0:
        return [], {"reason": "audio shorter than one analysis frame", "max_excess_db": None}
    hop_ms = f["hop"] * 1000.0 / a.sr
    frame_ms = f["frame"] * 1000.0 / a.sr
    mask = (f["excess_db"] >= th.plosive_burst_db) & (f["band_db"] >= th.plosive_floor_dbfs)
    out = []
    for s, e in _runs(mask):
        dur = (e - s - 1) * hop_ms + frame_ms
        if not (th.plosive_min_ms <= dur <= th.plosive_max_ms):
            continue
        seg = slice(s, e)
        if float(np.mean(f["fraction"][seg])) < th.plosive_band_fraction:
            continue
        k = s + int(np.argmax(f["excess_db"][seg]))
        t0 = s * f["hop"] / a.sr
        out.append(_cand("plosive", t0, t0 + dur / 1000.0, float(f["excess_db"][k]), "dB", duration_ms=round(dur, 1),
                         band_fraction=round(float(np.mean(f["fraction"][seg])), 2),
                         band_db=round(float(f["band_db"][k]), 1)))
    return out, {"max_excess_db": round(float(np.max(f["excess_db"])), 2)}


# ------------------------------------------------------------------------------------------------ VA05 word snap

def activity_edges(a: Audio, th: Thresholds) -> dict:
    """Rising and falling edges of the speech activity of the dB envelope (``snap_frame_ms`` frames, ``snap_hop_ms`` hop)."""
    frame = max(2, int(round(th.snap_frame_ms * a.sr / 1000.0)))
    hop = max(1, int(round(th.snap_hop_ms * a.sr / 1000.0)))
    p = _frame_power(a.mono, frame, hop)
    if len(p) < 4:
        return {"reason": "audio shorter than the envelope frame", "rise": [], "fall": []}
    env = _db(p)
    lo, hi = float(np.percentile(env, 10)), float(np.percentile(env, 90))
    if hi - lo < th.snap_min_range_db:
        return {"reason": f"envelope spread {hi - lo:.1f} dB is below {th.snap_min_range_db:g} dB: no pauses to snap to",
                "rise": [], "fall": [], "spread_db": round(hi - lo, 1)}
    active = env >= lo + th.snap_activity_frac * (hi - lo)
    hop_s = hop / a.sr
    close = int(round(th.snap_gap_close_ms / 1000.0 / hop_s))
    runs = _runs(active)
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] < close:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_run = int(round(th.snap_min_active_ms / 1000.0 / hop_s))
    merged = [m for m in merged if m[1] - m[0] >= min_run]
    half = frame / a.sr / 2.0  # frame centre
    rise = [m[0] * hop_s + half - hop_s / 2 for m in merged]
    fall = [(m[1] - 1) * hop_s + half + hop_s / 2 for m in merged]
    return {"rise": rise, "fall": fall, "threshold_db": round(lo + th.snap_activity_frac * (hi - lo), 1),
            "spread_db": round(hi - lo, 1)}


def _nearest(t: float, edges: Sequence[float], window: float) -> float | None:
    best, bd = None, window + 1e-12
    for e in edges:
        d = abs(e - t)
        if d <= bd:
            best, bd = e, d
    return best


def snap_words(words: Sequence[WordTiming], edges: dict, th: Thresholds, duration_s: float) -> list[tuple[float, float]]:
    """New (start, end) of every word (``words`` sorted by start). Each edge moves to the nearest rise (start) or
    fall (end) within the snap window. A final invariant pass undoes any snap that would break one of: a word keeps at
    least ``snap_min_word_ms``; starts stay in order; two words that did not overlap on input do not overlap after.
    Undoing moves the edges back to their input values, so the pass ends after at most one undo per edge."""
    n = len(words)
    starts = [w.start_s for w in words]
    ends = [w.end_s for w in words]
    ns, ne = list(starts), list(ends)
    for i in range(n):
        r = _nearest(starts[i], edges["rise"], th.snap_window_s)
        f = _nearest(ends[i], edges["fall"], th.snap_window_s)
        if r is not None:
            ns[i] = min(max(0.0, r), duration_s)
        if f is not None:
            ne[i] = min(max(0.0, f), duration_s)
    min_len = th.snap_min_word_ms / 1000.0
    for _ in range(4 * n + 4):
        fixed = False
        for i in range(n):
            moved = (ns[i], ne[i]) != (starts[i], ends[i])
            if moved and ne[i] - ns[i] < min_len:
                ns[i], ne[i] = starts[i], ends[i]
                fixed = True
        for i in range(n - 1):
            if ns[i] > ns[i + 1]:
                ns[i], ns[i + 1] = starts[i], starts[i + 1]
                fixed = True
            if ends[i] <= starts[i + 1] and ne[i] > ns[i + 1]:
                ne[i], ns[i + 1] = ends[i], starts[i + 1]
                fixed = True
        if not fixed:
            break
    return list(zip(ns, ne))


# ------------------------------------------------------------------------------------------------ VA06 alignment

def _env_series(a: Audio, rate: float, smooth_ms: float) -> tuple[np.ndarray, float]:
    """dB envelope sampled about ``rate`` times a second; returns (env, actual_rate)."""
    step = max(1, int(round(a.sr / rate)))
    smooth = max(1, int(round(smooth_ms * a.sr / 1000.0)))
    p = uniform_filter1d(a.mono ** 2, size=smooth, mode="nearest")[::step]
    return np.asarray(_db(p)), a.sr / step


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag l (b[t] ~ a[t + l], so b starts l samples after a) and normalised score within +-max_lag."""
    a = a - a.mean()
    b = b - b.mean()
    na, nb = float(np.sqrt(np.sum(a * a))), float(np.sqrt(np.sum(b * b)))
    if na < 1e-9 or nb < 1e-9:
        return 0, 0.0
    c = signal.correlate(b, a, mode="full", method="fft")
    lags = signal.correlation_lags(len(b), len(a), mode="full")
    sel = np.abs(lags) <= max_lag
    c, lags = c[sel], lags[sel]
    k = int(np.argmax(c))
    return int(lags[k]), float(c[k] / (na * nb))


def align_offset(old: Audio, new: Audio, th: Thresholds) -> tuple[float, float]:
    """Offset in seconds such that ``new[t] ~ old[t - offset]`` and the normalised correlation score.
    Coarse on a ``align_coarse_hz`` envelope, refined on a ``align_fine_hz`` envelope within ``align_refine_ms`` of the coarse lag."""
    ea, ra = _env_series(old, th.align_coarse_hz, th.align_coarse_smooth_ms)
    eb, rb = _env_series(new, th.align_coarse_hz, th.align_coarse_smooth_ms)
    lag, score = _xcorr_lag(ea, eb, int(round(th.align_max_offset_s * ra)))
    coarse = lag / ra
    fa, rfa = _env_series(old, th.align_fine_hz, th.align_fine_smooth_ms)
    fb, rfb = _env_series(new, th.align_fine_hz, th.align_fine_smooth_ms)
    centre = int(round(coarse * rfa))
    best, best_s = centre, -2.0
    na = fa - fa.mean()
    nbv = fb - fb.mean()
    reach = int(round(th.align_refine_ms * rfa / 1000.0))
    for l in range(centre - reach, centre + reach + 1):
        i0, j0 = max(0, -l), max(0, l)  # fb[j] vs fa[j - l]
        m = min(len(fa) - i0, len(fb) - j0)
        if m < 50:  # fewer than 50 envelope frames overlap: no meaningful correlation
            continue
        x, y = na[i0:i0 + m], nbv[j0:j0 + m]
        d = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
        s = float(np.sum(x * y) / d) if d > 1e-9 else 0.0
        if s > best_s:
            best, best_s = l, s
    return best / rfa, max(score, 0.0)


def changed_ranges(old: Audio, new: Audio, offset_s: float, th: Thresholds) -> list[dict]:
    """Ranges (new-file time) where the short-time level of ``new`` differs from the aligned ``old``."""
    shift = int(round(offset_s * new.sr))
    frame = max(2, int(round(th.diff_frame_ms * new.sr / 1000.0)))
    hop = max(1, frame // 2)  # half-overlapping frames: a short edit always fills one frame by at least 3/4
    nm, om = new.mono, old.mono
    pn = _frame_power(nm, frame, hop)
    # old samples aligned to the new timeline: new[t] ~ old[t - shift]
    aligned = np.zeros_like(nm)
    src0, dst0 = max(0, -shift), max(0, shift)
    m = min(len(om) - src0, len(nm) - dst0)
    if m > 0:
        aligned[dst0:dst0 + m] = om[src0:src0 + m]
    po = _frame_power(aligned, frame, hop)
    k = min(len(pn), len(po))
    d = np.abs(_db(pn[:k]) - _db(po[:k]))
    differ = d >= th.diff_db
    # frames outside the other file's extent are not compared here; long ones are reported below
    t0 = np.arange(k) * hop / new.sr
    overlap = (t0 >= dst0 / new.sr) & (t0 + frame / new.sr <= (dst0 + max(m, 0)) / new.sr)
    differ &= overlap
    gap = int(round(th.diff_merge_ms * new.sr / 1000.0 / hop))
    runs = _runs(differ)
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        dur = ((e - 1 - s) * hop + frame) / new.sr
        if dur * 1000.0 >= th.diff_min_ms or float(d[s:e].max()) >= th.diff_strong_db:
            out.append({"start_s": round(s * hop / new.sr, 3), "end_s": round(((e - 1) * hop + frame) / new.sr, 3),
                        "max_diff_db": round(float(d[s:e].max()), 1)})
    # material that exists in only one of the files (a head or tail longer than ``diff_unmatched_ms``)
    if dst0 / new.sr > th.diff_unmatched_ms / 1000.0:
        out.insert(0, {"start_s": 0.0, "end_s": round(dst0 / new.sr, 3), "max_diff_db": None})
    tail_start = (dst0 + max(m, 0)) / new.sr
    if new.duration - tail_start > th.diff_unmatched_ms / 1000.0:
        out.append({"start_s": round(tail_start, 3), "end_s": round(new.duration, 3), "max_diff_db": None})
    return out


# ------------------------------------------------------------------------------------------------ run

def _status(n: int, warn: bool) -> str:
    return G.PASS if n == 0 else (G.WARN if warn else G.INFO)


def _rank_and_cap(cands: list[dict], th: Thresholds) -> tuple[list[dict], int]:
    """Rank within the kind by value (severity, largest first); keep the first ``max_candidates``."""
    order = sorted(range(len(cands)), key=lambda i: -abs(cands[i]["value"]))
    for r, i in enumerate(order, 1):
        cands[i]["rank"] = r
    cands.sort(key=lambda c: c["start_s"])
    for i, c in enumerate(cands, 1):
        c["id"] = f"{CLIP_PREFIX[c['kind']]}-{i:03d}"
    kept = [c for c in cands if c["rank"] <= th.max_candidates]
    return kept, len(cands) - len(kept)


def _overlaps(c: dict, ranges: Sequence[dict], margin: float) -> bool:
    return any(c["start_s"] <= r["end_s"] + margin and c["end_s"] >= r["start_s"] - margin for r in ranges)


def load_previous_report(path: str | Path) -> list[dict]:
    """Candidates of an earlier voice-cut-audit result."""
    try:
        doc = G.read(path)
    except (G.GateError, json.JSONDecodeError, UnicodeDecodeError) as e:
        raise AudioError(scrub_text(f"previous report is not a readable gate-result: {type(e).__name__}")) from e
    if doc.get("tool") != TOOL:
        raise AudioError("previous report was not written by voice-cut-audit")
    out = []
    for g in doc["gates"]:
        for c in g.get("detail", {}).get("candidates", []):
            if isinstance(c, dict) and c.get("kind") in KINDS:
                out.append(c)
    return out


def _is_wav(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"RIFF"
    except OSError:
        return False


def run(audio: str | Path, words: str | Path | Sequence[WordTiming] | None = None,
        words_out: str | Path | None = None, previous: str | Path | None = None, clips_dir: str | Path | None = None,
        max_clips: int = 20,  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; clip count cap)
        warn: bool = False, th: Thresholds | None = None) -> dict:
    """Run the audit. ``AudioError`` / ``WordTimingsError`` (both ValueError) for unusable input, OSError for I/O."""
    th = th or Thresholds()
    if max_clips < 0:
        raise ValueError("--max-clips must not be negative")
    if isinstance(words, (str, Path)) and not str(words).strip():
        raise ValueError("--words needs a file path (got an empty value)")
    if previous is not None and not str(previous).strip():
        raise ValueError("--previous needs a file path (got an empty value)")
    inputs: dict[str, str] = {}
    for p in (audio, words if isinstance(words, (str, Path)) else None, previous):
        if p:
            inputs[Path(p).name] = G.sha256_file(p)  # OSError when missing
    word_list = None
    if isinstance(words, (str, Path)):
        word_list = load_word_timings(words)
    elif words is not None:
        word_list = load_word_timings(list(words)) if not all(isinstance(w, WordTiming) for w in words) else list(words)
    if word_list is not None:
        word_list.sort(key=lambda w: (w.start_s, w.end_s))
    a = read_wav(audio)

    gates: list[dict] = [G.make_gate(
        "VA00", "audio analysed", G.PASS, round(a.duration, 3), "WAV read and analysed", LESSON,
        {"sample_rate": a.sr, "channels": int(a.x.shape[1]), "bits": a.bits, "duration_s": round(a.duration, 3),
         "peak_dbfs": round(float(20.0 * math.log10(max(float(np.max(np.abs(a.x))), 1e-12))), 2)})]
    all_cands: list[dict] = []
    details: dict[str, dict] = {}
    for kind, fn in (("digital_zero", digital_zero), ("level_jump", level_jumps), ("clipping", clipping),
                     ("plosive", plosives)):
        cands, info = fn(a, th)
        details[kind] = info
        details[kind]["_cands"] = cands

    # changed ranges
    ranges: list[dict] | None = None
    va06: dict | None = None
    if previous is not None:
        prev_path = Path(previous)
        if _is_wav(prev_path):
            old = read_wav(prev_path)
            if old.sr != a.sr:
                raise AudioError(f"previous WAV is {old.sr} Hz but the audio is {a.sr} Hz; resample one of them")
            offset, score = align_offset(old, a, th)
            aligned = score >= th.align_min_score
            va06 = {"mode": "audio", "offset_s": round(offset, 4), "offset_ms": round(offset * 1000.0, 1),
                    "alignment_score": round(score, 3), "aligned": bool(aligned)}
            if aligned:
                ranges = changed_ranges(old, a, offset, th)
                va06["changed_range_count"] = len(ranges)
                va06["changed_ranges"] = ranges[:th.max_candidates]
            else:
                va06["reason"] = (f"alignment score {score:.2f} is below {th.align_min_score:g}: the files do not "
                                  "look like versions of each other; candidates are not filtered")
        else:
            prev = load_previous_report(prev_path)
            va06 = {"mode": "report", "aligned": None,
                    "note": "no previous audio: candidate times are compared as they are, no offset is measured"}
            for kind in KINDS:
                new_c = details[kind]["_cands"]
                old_c = [c for c in prev if c["kind"] == kind]
                details[kind]["_cands"] = [c for c in new_c if not any(abs(c["start_s"] - o["start_s"]) <= th.report_match_ms / 1000.0
                                                                         for o in old_c)]
            va06["changed_range_count"] = None

    clip_pool: list[dict] = []
    for kind in KINDS:
        gid = GATE_OF[kind]
        cands = details[kind].pop("_cands")
        total = len(cands)
        if ranges is not None:
            cands = [c for c in cands if _overlaps(c, ranges, th.diff_margin_ms / 1000.0)]
        kept, truncated = _rank_and_cap(cands, th)
        clip_pool.extend(kept)
        info = details[kind]
        detail = {**info, "candidate_count": len(cands), "candidates_before_filter": total,
                  "candidates": kept, "candidates_not_listed": truncated, "threshold_source": "S",
                  "sample_rate": a.sr, "channels": int(a.x.shape[1]), "duration_s": round(a.duration, 3)}
        status = G.INFO if "reason" in info and not cands else _status(len(cands), warn)
        gates.append(G.make_gate(gid, GATE_NAME[gid], status, len(cands), _threshold_text(kind, th), LESSON, detail))

    # word snap
    if word_list is not None:
        gates.append(_va05(a, word_list, words_out, th, warn, words if isinstance(words, (str, Path)) else None))
    elif words_out is not None:
        raise ValueError("--words-out needs --words")
    if va06 is not None:
        n = va06.get("changed_range_count")
        gates.append(G.make_gate("VA06", GATE_NAME["VA06"], G.INFO if (n or va06["mode"] == "report" or not va06["aligned"])
                                 else G.PASS, n, f"alignment score >= {th.align_min_score:g}, frame diff >= {th.diff_db:g} dB",
                                 LESSON, {**va06, "threshold_source": "S"}))

    # listening clips
    if clips_dir is not None and max_clips > 0:
        _write_clips(a, clips_dir, clip_pool, max_clips)
        for g in gates:
            if g["id"] in GATE_OF.values():
                g["detail"]["clips_written"] = sum(1 for c in g["detail"]["candidates"] if c.get("clip"))
    return G.make_result(TOOL, TOOL_VERSION, gates, inputs)


def _threshold_text(kind: str, th: Thresholds) -> str:
    return {
        "digital_zero": f"zero run >= {th.min_zero_ms:g} ms with both {th.flank_ms:g} ms flanks >= {th.speech_floor_dbfs:g} dBFS",
        "level_jump": f"median level step >= {th.jump_db:g} dB held {th.jump_persist_s:g} s on both sides",
        "clipping": f">= {th.clip_run} consecutive samples at the channel peak (peak >= {th.clip_near_fs_dbfs:g} dBFS)",
        "plosive": f"{th.plosive_lo_hz:g}-{th.plosive_hi_hz:g} Hz burst {th.plosive_min_ms:g}-{th.plosive_max_ms:g} ms, "
                   f">= {th.plosive_burst_db:g} dB above the local median",
    }[kind]


def _va05(a: Audio, words: Sequence[WordTiming], words_out: str | Path | None, th: Thresholds, warn: bool,
          words_path: str | Path | None) -> dict:
    edges = activity_edges(a, th)
    detail: dict[str, Any] = {"words_input": safe_name(words_path) if words_path is not None else None,
                              "words_count": len(words), "threshold_source": "S"}
    if "reason" in edges:
        detail["reason"] = edges["reason"]
        return G.make_gate("VA05", GATE_NAME["VA05"], G.INFO, None, f"snap window +-{th.snap_window_s * 1000:g} ms", LESSON,
                           detail)
    new = snap_words(words, edges, th, a.duration)
    shifts = []
    for i, (w, (s, e)) in enumerate(zip(words, new)):
        shifts.append({"index": i, "start_shift_ms": round((s - w.start_s) * 1000.0, 1),
                       "end_shift_ms": round((e - w.end_s) * 1000.0, 1)})
    moved = [x for x in shifts if abs(x["start_shift_ms"]) > th.snap_moved_ms or abs(x["end_shift_ms"]) > th.snap_moved_ms]
    big = [x for x in shifts if max(abs(x["start_shift_ms"]), abs(x["end_shift_ms"])) > th.snap_report_ms]
    allshift = [abs(v) for x in shifts for v in (x["start_shift_ms"], x["end_shift_ms"])]
    detail.update({"words_moved": len(moved), "words_over_report_threshold": len(big),
                   "edges_found": {"rise": len(edges["rise"]), "fall": len(edges["fall"])},
                   "activity_threshold_db": edges["threshold_db"],
                   "median_abs_shift_ms": round(float(np.median(allshift)), 1) if allshift else None,
                   "max_abs_shift_ms": round(float(max(allshift)), 1) if allshift else None,
                   "shifts": moved[:th.max_candidates], "shifts_not_listed": max(0, len(moved) - th.max_candidates)})
    if words_out is not None:
        doc = {"schema": "word-timings/1",
               "words": [{"start_s": round(s, 4), "end_s": round(e, 4), "word": w.word}
                         for w, (s, e) in zip(words, new)]}
        Path(words_out).parent.mkdir(parents=True, exist_ok=True)
        Path(words_out).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        detail["words_out"] = safe_name(words_out)
    return G.make_gate("VA05", GATE_NAME["VA05"], _status(len(big), warn), len(big),
                       f"word edge moved more than {th.snap_report_ms:g} ms (snap window +-{th.snap_window_s * 1000:g} ms)",
                       LESSON, detail)


def _write_clips(a: Audio, clips_dir: str | Path, pool: list[dict], max_clips: int) -> int:
    """3 s WAVs, one per candidate, round-robin over the kinds in rank order; names are the candidate ids."""
    d = Path(clips_dir)
    d.mkdir(parents=True, exist_ok=True)
    pool = sorted(pool, key=lambda c: (c["rank"], KINDS.index(c["kind"])))[:max_clips]
    length = int(round(CLIP_SECONDS * a.sr))
    for c in pool:
        centre = int(round((c["start_s"] + c["end_s"]) / 2.0 * a.sr))
        start = max(0, min(centre - length // 2, a.n - length))
        stop = min(a.n, start + length)
        name = f"{c['id']}.wav"  # ids are kind prefix + counter: no input text reaches a file name
        write_clip(d / name, a, start, stop)
        c["clip"] = name
        c["clip_start_s"] = round(start / a.sr, 3)
    return len(pool)


# ------------------------------------------------------------------------------------------------ CLI

@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voice-cut-audit", description="Report-only speech-cut audit with listening clips.")
    ap.add_argument("--audio", required=True, help="WAV to audit (8/16/24/32-bit integer PCM)")
    ap.add_argument("--words", help="word timings JSON (word-timings/1): adds VA05, the word-edge snap")
    ap.add_argument("--words-out", help="write the snapped word timings here (needs --words)")
    ap.add_argument("--previous", help="earlier WAV (aligned by cross-correlation) or earlier voice-cut-audit report JSON: "
                                       "only candidates in changed ranges are kept")
    ap.add_argument("--clips-dir", help="write one 3 s listening clip (16-bit WAV) per candidate here")
    ap.add_argument("--max-clips", type=int, default=20,  # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; clip count cap)
                    help="most clips written (default 20)")
    ap.add_argument("--warn", action="store_true", help="candidates are WARN instead of INFO (exit stays 0)")
    ap.add_argument("-o", "--output")
    x = ap.parse_args(argv)
    try:
        doc = run(x.audio, x.words, x.words_out, x.previous, x.clips_dir, x.max_clips, x.warn)
    except (ValueError, WordTimingsError) as e:
        print(scrub_text(f"usage error: {e}"), file=sys.stderr)
        return G.EXIT_USAGE
    except OSError as e:
        print(scrub_text(f"io error: {type(e).__name__}: {e}"), file=sys.stderr)
        return G.EXIT_IO
    except Exception as e:  # noqa: BLE001 - the exit-code contract: internal errors are 4, never a FAIL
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
    return G.exit_code(doc)  # VA00 is always PASS, so INFO-only candidate gates still read PASS overall: exit 0


if __name__ == "__main__":
    sys.exit(main())
