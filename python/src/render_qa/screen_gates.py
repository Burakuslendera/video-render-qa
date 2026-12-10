"""Screen content gates S01, S02, S03, S05, S07 (gate-result/1 ids; S04 and S06 are reserved).

  S01  blank or static window      ffmpeg tblend (difference) + signalstats on the video
  S02  ball and players in frame   projection of a camera dump (docs/CAMERA_DUMP.md), not image detection
  S03  minimum ball radius in px   same projection
  S05  tone mapping consistency    scene meta (dump or CLI) vs the render log, rule based
  S07  cut jump                    color and edge-shift excess at declared cuts vs the neighbouring steps

All thresholds are starting values [T] and can be overridden (``Thresholds`` / CLI flags). A gate that
could not be measured is NOTM, never PASS.

  python -m render_qa.screen_gates --video clip.mp4 [--dump cam.json] [--log render.log] [--cuts 120,240]
         [--auto-cuts] [--intended events.json] [--words words.json] [--only S01,S05,S07] [-o result.json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .pathscrub import safe_name, scrub_text
from . import gates as G
from .common import (ciede2000, decode_filter, ffmpeg_path, read_video_frames, srgb_to_lab, video_frame_count,
                     video_info)
from .config import guard as _config_guard
from .word_timings import WordTiming, load_word_timings, overlap_mask, speech_intervals, speech_mask
from .intended import (HOLD_KINDS, OFFSCREEN_KINDS, IntendedError, IntendedEvent, covered_mask, load_intended,
                       validate_coverage)

TOOL = "render_qa.screen_gates"
TOOL_VERSION = "0.1.0"
LESSON = "RQ-01"
DUMP_SCHEMA = "camera-dump/1"
ALL_GATES = ("S01", "S02", "S03", "S05", "S07")


@dataclass
class Thresholds:
    window_s: float = 1.0          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S01 window length that must contain motion)
    motion_min: float = 0.05       # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S01 mean tblend luma diff below this is static)
    flat_range: float = 4.0        # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S01 YMAX-YMIN at or below this is blank)
    in_frame_ratio: float = 0.95   # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S02 minimum fraction of frames with subject in frame)
    max_gap_s: float = 0.5         # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S02 longest continuous gap without ball or players)
    ball_radius_m: float = 0.0335  # threshold-source: M (ITF tennis ball radius)
    min_ball_px: float = 3.0       # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S03 minimum visible ball radius in pixels)
    exposure_tol: float = 1e-6     # threshold-source: M (exact exposure contract)
    cut_color_excess: float = 2.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S07 dE00 excess over neighbouring-step median)
    cut_shift_excess: float = 1.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S07 edge-shift px excess over neighbouring-step median)
    cut_context: int = 5           # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S07 baseline steps on each side of cut)
    scene_cut_score: float = 0.3   # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; S07 ffmpeg auto-cuts scene score)
    speech_pad_s: float = 0.15     # threshold-source: S (provisional, agent-set 2026-12-10, pending owner label; S01 with --words: padding around each word before a static window counts as under speech)
    strict_style: bool = False


# ------------------------------------------------------------------ ffmpeg statistics (S01)

_KEY = re.compile(r"lavfi\.signalstats\.(\w+)=(-?[0-9.eE+-]+)")


def _signalstats(video: str | Path, pre: str = "") -> dict[str, list[float]]:
    """Per-frame signalstats of the decoded video (after the optional filter chain ``pre``)."""
    vf = (pre + "," if pre else "") + "signalstats,metadata=print:file=-"
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", vf,
           "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(scrub_text("ffmpeg failed: " + r.stderr.strip()[-300:]))
    out: dict[str, list[float]] = {}
    for line in r.stdout.splitlines():
        m = _KEY.search(line)
        if m:
            out.setdefault(m.group(1), []).append(float(m.group(2)))
    return out


def video_fps(path: str | Path) -> float:
    n, _, d = str(video_info(path).get("r_frame_rate", "30/1")).partition("/")
    return float(n) / float(d or 1)


def motion_series(video: str | Path) -> tuple[list[float], list[float]]:
    """(per-step mean luma difference between consecutive frames, per-frame luma range YMAX-YMIN).

    The range uses the true extremes: the 10th/90th percentile spread (YHIGH-YLOW) marks any frame that is
    mostly one shade as blank, which a legitimate frame with a plain background is."""
    diff = _signalstats(video, "tblend=all_mode=difference").get("YAVG", [])
    st = _signalstats(video)
    spread = [h - l for h, l in zip(st.get("YMAX", []), st.get("YMIN", []))]
    return diff, spread


def _window_means(x: Sequence[float], w: int) -> np.ndarray:
    a = np.asarray(x, float)
    if len(a) < w:
        return np.empty(0)
    c = np.concatenate([[0.0], np.cumsum(a)])
    return (c[w:] - c[:-w]) / w


def _longest_run(mask: Sequence[bool]) -> tuple[int, int]:
    """(length, start index) of the longest run of True."""
    best = (0, -1)
    cur = 0
    for i, v in enumerate(mask):
        cur = cur + 1 if v else 0
        if cur > best[0]:
            best = (cur, i - cur + 1)
    return best


def _merge_spans(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


_UNDER_SPEECH_CAP = 50


def _segments(x: tuple) -> list[tuple[float, float]]:
    """Display spans of one violating window: its optional sixth element splits it at held frames."""
    return list(x[5]) if len(x) > 5 else [(x[0], x[1])]


def _split_at_holds(idx: Sequence[int], fps: float) -> list[tuple[float, float]]:
    """Spans of the runs of consecutive step indices ``idx`` (held steps are the gaps between runs)."""
    out: list[tuple[float, float]] = []
    start = prev = None
    for j in idx:
        if prev is not None and j != prev + 1:
            out.append((start / fps, (prev + 1) / fps))
            start = j
        elif start is None:
            start = j
        prev = j
    if start is not None:
        out.append((start / fps, (prev + 1) / fps))
    return out


def _span_list(spans: Sequence[tuple[float, float]]) -> list[dict]:
    return [{"start_s": round(float(a), 3), "end_s": round(float(b), 3)} for a, b in spans[:_UNDER_SPEECH_CAP]]


def _words_info(words: Sequence[WordTiming] | None, words_name: str | None) -> dict:
    return {} if words is None else {"words_input": words_name, "words_count": len(words)}


def _words_verdict(detail: dict, th: Thresholds, words: Sequence[WordTiming], words_name: str | None, fps: float,
                   ivs: Sequence[tuple[float, float]],
                   static_wins: Sequence[tuple[float, float, bool, float, float | None]],
                   flat_wins: Sequence[tuple[float, float, bool]],
                   min_mean: float, win_start_s: float | None) -> tuple[bool, float | None, float | None]:
    """Split the violating static windows ``(start_s, end_s, under_speech, mean, report_start_s)`` and flat windows
    ``(start_s, end_s, under_speech)`` into silent (violations) and under speech (informational), record both in
    ``detail`` and return ``(violation, min_mean, win_start_s)``. With at least one silent window the reported
    minimum, window start and longest flat run describe the silent windows, so a violation points at the silence."""
    s_silent = [x for x in static_wins if not x[2]]
    f_silent = [x for x in flat_wins if not x[2]]
    f_runs = _merge_spans([(x[0], x[1]) for x in f_silent])
    under = _merge_spans([sp for x in static_wins if x[2] for sp in _segments(x)]
                         + [(x[0], x[1]) for x in flat_wins if x[2]])
    silent = _merge_spans([sp for x in s_silent for sp in _segments(x)] + [(x[0], x[1]) for x in f_silent])
    detail["words_input"] = words_name
    detail["words_count"] = len(words)
    detail["speech_intervals"] = len(ivs)
    detail["speech_pad_s"] = th.speech_pad_s
    detail["static_windows_silent"] = len(s_silent)
    detail["flat_runs_silent"] = len(f_runs)
    detail["static_windows_under_speech"] = sum(1 for x in static_wins if x[2])
    detail["static_under_speech_count"] = len(under)
    detail["static_under_speech"] = _span_list(under)
    detail["static_silent_count"] = len(silent)
    detail["static_silent"] = _span_list(silent)
    if s_silent:
        low = min(s_silent, key=lambda x: x[3])
        min_mean, win_start_s = low[3], (round(low[4], 3) if low[4] is not None else None)
        detail["min_window_mean"] = round(min_mean, 4)
        detail["window_start_s"] = win_start_s
    elif f_silent:
        # the violation is a silent flat run and no silent static window exists: the minimum window (a spoken static
        # window, or a window that is not static at all) is not where the violation is, so it is not reported
        min_mean, win_start_s = None, None
        detail["min_window_mean"] = None
        detail["window_start_s"] = None
    if f_runs:
        a, b = max(f_runs, key=lambda r: r[1] - r[0])
        detail["longest_flat_run_frames"] = int(round((b - a) * fps))
        detail["longest_flat_run_start_s"] = round(float(a), 3)
    else:  # with --words only a silent flat run is reported; a flat run under speech is not a blank-frame violation
        detail["longest_flat_run_frames"] = None
        detail["longest_flat_run_start_s"] = None
    return bool(s_silent or f_silent), min_mean, win_start_s


def _flat_window_spans(flat: Sequence[bool], w: int, fps: float) -> list[tuple[float, float]]:
    """Spans of every w-frame window whose frames are all flat."""
    if len(flat) < w:
        return []
    c = np.concatenate([[0], np.cumsum(np.asarray(flat, dtype=np.int64))])
    full = np.flatnonzero(c[w:] - c[:-w] == w)
    return [(i / fps, (i + w) / fps) for i in full]


def _flat_windows(flat: Sequence[bool], w: int, fps: float, ivs) -> list[tuple[float, float, bool]]:
    spans = _flat_window_spans(flat, w, fps)
    if not spans:
        return []
    sp = np.asarray(spans, float)
    hit = overlap_mask(sp[:, 0], sp[:, 1], ivs)
    return [(a, b, bool(h)) for (a, b), h in zip(spans, hit)]


def gate_s01(diff: Sequence[float], spread: Sequence[float], fps: float, th: Thresholds | None = None,
             intended: Sequence[IntendedEvent] | None = None, words: Sequence[WordTiming] | None = None,
             words_name: str | None = None) -> dict:
    th = th or Thresholds()
    name = "blank or static frames"
    viol = G.FAIL if th.strict_style else G.WARN
    thr_text = f"window mean >= {th.motion_min} and flat run < {{w}} frames"
    if words is not None:
        thr_text += "; static windows under speech are info"
    ivs = speech_intervals(words, th.speech_pad_s) if words is not None else []  # validates the padding
    winfo = _words_info(words, words_name)
    w = max(2, int(round(th.window_s * fps)))
    means = _window_means(diff, w)
    if len(means) == 0:
        return G.make_gate("S01", name, G.NOTM, None, f"window mean >= {th.motion_min}", LESSON,
                           {"reason": f"clip shorter than the {th.window_s} s window", "steps": len(diff),
                            "threshold_source": "S", **winfo})
    flat = [s <= th.flat_range for s in spread]
    if intended is None:
        lo = int(np.argmin(means))
        min_mean = float(means[lo])
        win_start_s: float | None = round(lo / fps, 3)
        flat_len, flat_at = _longest_run(flat)
        static_fail = min_mean < th.motion_min
        blank_fail = flat_len >= w
        detail: dict[str, Any] = {
            "min_window_mean": round(min_mean, 4), "window_start_s": win_start_s,
            "window_frames": w, "steps": len(diff), "flat_frames": int(sum(flat)),
            "longest_flat_run_frames": flat_len,
            "longest_flat_run_start_s": round(flat_at / fps, 3) if flat_at >= 0 else None,
            "median_step_mean": round(float(np.median(diff)), 4),
            "threshold_source": "S",
        }
        if words is not None:
            sidx = np.flatnonzero(means < th.motion_min)
            sspans = np.asarray([(i / fps, (i + w) / fps) for i in sidx], float).reshape(-1, 2)
            hit = overlap_mask(sspans[:, 0], sspans[:, 1], ivs)
            swins = [(float(a), float(b), bool(h), float(means[i]), float(a))
                     for (a, b), h, i in zip(sspans, hit, sidx)]
            static_fail, min_mean, win_start_s = _words_verdict(
                detail, th, words, words_name, fps, ivs, swins, _flat_windows(flat, w, fps, ivs), min_mean,
                win_start_s)
            blank_fail = static_fail
        return G.make_gate("S01", name, viol if static_fail or blank_fail else G.PASS,
                           None if min_mean is None else round(min_mean, 4),
                           thr_text.format(w=w), LESSON, detail)

    n_frames = max(len(spread), len(diff) + 1)
    hold_mask = covered_mask(n_frames, intended, kinds=HOLD_KINDS)
    hold_events = [ev.to_dict() for ev in intended if ev.kind in HOLD_KINDS and ev.start < n_frames]
    unintended_flat = [f and not hold_mask[i] for i, f in enumerate(flat)]
    flat_len, flat_at = _longest_run(unintended_flat)
    blank_fail = flat_len >= w

    step_held = [hold_mask[i] and hold_mask[i + 1] for i in range(len(diff))]
    hc = np.concatenate([[0], np.cumsum(np.asarray(step_held, dtype=np.int64))])
    held_counts = hc[w:] - hc[:-w]
    active = np.flatnonzero(held_counts == 0)
    if len(active) > 0:
        lo = int(active[int(np.argmin(means[active]))])
        min_mean = float(means[lo])
        win_start_s = round(lo / fps, 3)
        static_fail = min_mean < th.motion_min
        swins = None
        if words is not None:
            sidx = [int(i) for i in active if means[i] < th.motion_min]
            sspans = np.asarray([(i / fps, (i + w) / fps) for i in sidx], float).reshape(-1, 2)
            hit = overlap_mask(sspans[:, 0], sspans[:, 1], ivs)
            swins = [(float(a), float(b), bool(h), float(means[i]), float(a))
                     for (a, b), h, i in zip(sspans, hit, sidx)]
    else:
        unheld_diff = [d for d, h in zip(diff, step_held) if not h]
        if not unheld_diff:
            return G.make_gate("S01", name, G.NOTM, None, f"window mean >= {th.motion_min}", LESSON,
                               {"reason": "all frames covered by intended holds", "steps": len(diff),
                                "intended_holds": hold_events, "threshold_source": "S", **winfo})
        unheld_means = _window_means(unheld_diff, w)
        min_mean = float(np.min(unheld_means)) if len(unheld_means) > 0 else float(np.mean(unheld_diff))
        win_start_s = None
        static_fail = min_mean < th.motion_min
        # windows of w consecutive un-held steps; a window is under speech when any of its own (un-held) steps
        # overlaps speech, so a word lying entirely inside a hold covers nothing
        swins = None
        if words is not None:
            uidx = [j for j, h in enumerate(step_held) if not h]
            us = np.concatenate([[0], np.cumsum(speech_mask(len(diff), fps, ivs)[uidx].astype(np.int64))])
            if len(unheld_means) > 0:
                swins = [(uidx[k] / fps, (uidx[k + w - 1] + 1) / fps, bool(us[k + w] - us[k] > 0),
                          float(unheld_means[k]), None, _split_at_holds(uidx[k:k + w], fps))
                         for k in range(len(unheld_means)) if unheld_means[k] < th.motion_min]
            else:
                swins = ([(uidx[0] / fps, (uidx[-1] + 1) / fps, bool(us[-1] > 0), min_mean, None,
                          _split_at_holds(uidx, fps))] if static_fail else [])

    detail = {
        "min_window_mean": round(min_mean, 4), "window_start_s": win_start_s,
        "window_frames": w, "steps": len(diff), "flat_frames": int(sum(unintended_flat)),
        "longest_flat_run_frames": flat_len,
        "longest_flat_run_start_s": round(flat_at / fps, 3) if flat_at >= 0 else None,
        "median_step_mean": round(float(np.median(diff)), 4),
        "intended_holds": hold_events,
        "threshold_source": "S",
    }
    if words is not None:
        static_fail, min_mean, win_start_s = _words_verdict(
            detail, th, words, words_name, fps, ivs, swins, _flat_windows(unintended_flat, w, fps, ivs), min_mean,
            win_start_s)
        blank_fail = static_fail
    return G.make_gate("S01", name, viol if static_fail or blank_fail else G.PASS,
                           None if min_mean is None else round(min_mean, 4),
                       thr_text.format(w=w), LESSON, detail)


# ------------------------------------------------------------------ camera dump (S02, S03, S05)

class DumpError(ValueError):
    pass


def _vec3(v: Any) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in v))


def _pose_errors(cam: Any) -> str | None:
    """None when the pose is usable, else why not."""
    if not isinstance(cam, dict):
        return "pose must be an object"
    for k in ("pos", "target"):
        if not _vec3(cam.get(k)):
            return f"{k} must be 3 finite numbers"
    up = cam.get("up")
    if up is not None and not _vec3(up):
        return "up must be 3 finite numbers"
    fwd = np.asarray(cam["target"], float) - np.asarray(cam["pos"], float)
    if np.linalg.norm(fwd) < 1e-9:
        return "pos and target coincide"
    fwd /= np.linalg.norm(fwd)
    upv = np.asarray(up if up is not None else [0, 0, 1], float)
    if np.linalg.norm(np.cross(fwd, upv)) < 1e-6 * max(1.0, np.linalg.norm(upv)):
        return "view direction is parallel to up (set `up` for a top-down camera)"
    if cam.get("ortho"):
        o = cam["ortho"]
        if not (isinstance(o, dict) and all(isinstance(o.get(k), (int, float)) and math.isfinite(o[k]) and o[k] > 0
                                            for k in ("w", "h"))):
            return "ortho needs positive w and h"
    else:
        fov = cam.get("fov")
        if not (isinstance(fov, (int, float)) and math.isfinite(fov) and 0 < fov < 180):
            return "fov must be a number in (0, 180)"
    rect = cam.get("rect")
    if rect is not None and not (isinstance(rect, (list, tuple)) and len(rect) == 4
                                 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in rect)
                                 and rect[2] > 0 and rect[3] > 0):
        return "rect must be [x0, y0, w, h] with w, h > 0"
    return None


def load_dump(src: str | Path | dict) -> dict:
    """Read and check a camera-dump/1 document. Raises DumpError listing the problems."""
    doc = src if isinstance(src, dict) else json.loads(Path(src).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise DumpError("the document must be a JSON object")
    errs: list[str] = []
    if doc.get("schema") != DUMP_SCHEMA:
        errs.append(f"schema must be {DUMP_SCHEMA}")
    for k in ("fps", "width", "height"):
        v = doc.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            errs.append(f"{k} must be a positive finite number")
    cams = doc.get("cameras") or {}
    if not isinstance(cams, dict):
        errs.append("cameras must be an object")
        cams = {}
    bad_labels = {lab for lab, c in cams.items() if _pose_errors(c)}
    for lab in sorted(bad_labels):
        errs.append(f"cameras[{lab!r}]: {_pose_errors(cams[lab])}")
    tm = doc.get("tone_mapping")
    if tm is not None and not isinstance(tm, dict):
        errs.append("tone_mapping must be an object")
    if "cuts" in doc and not (isinstance(doc["cuts"], list) and all(isinstance(c, int) and not isinstance(c, bool)
                                                                     for c in doc["cuts"])):
        errs.append("cuts must be a list of integers")
    rad = doc.get("ball_radius_m", 0.0335)
    if not isinstance(rad, (int, float)) or not math.isfinite(rad) or rad <= 0:
        errs.append("ball_radius_m must be a positive number")
    frames = doc.get("frames")
    if not isinstance(frames, list) or not frames:
        errs.append("frames must be a non-empty list")
        frames = []
    for i, f in enumerate(frames):
        if len(errs) >= 8:
            break
        if not isinstance(f, dict):
            errs.append(f"frames[{i}] must be an object")
            continue
        if "n" in f and f["n"] != i:
            errs.append(f"frames[{i}].n is {f['n']!r}, frames must be in order with n equal to the index")
        cam = f.get("cam")
        if isinstance(cam, str):
            if cam not in cams:
                errs.append(f"frames[{i}].cam {cam!r} is not in cameras")
            elif cam in bad_labels:
                errs.append(f"frames[{i}].cam {cam!r} is unusable")
        else:
            why = _pose_errors(cam)
            if why:
                errs.append(f"frames[{i}].cam: {why}")
        b = f.get("ball")
        if b is not None and not _vec3(b):
            errs.append(f"frames[{i}].ball must be null or 3 finite numbers")
        pl = f.get("players", [])
        if pl is not None and not (isinstance(pl, list) and all(_vec3(p) for p in pl)):
            errs.append(f"frames[{i}].players must be a list of 3 finite numbers")
    if errs:
        raise DumpError("; ".join(errs[:8]))
    return doc


def _frame_cam(doc: dict, f: dict) -> dict:
    cam = f["cam"]
    return doc["cameras"][cam] if isinstance(cam, str) else cam


def project(cam: dict, point: Sequence[float], frame_size: Sequence[float]) -> tuple[float, float, float]:
    """World point -> (px x, px y, depth along the view axis). z-up look-at camera, same convention as the
    studio's independent check (no three.js axis code). Pixel origin top-left. ``rect`` is [x0, y0, w, h]
    of the viewport inside the frame (default: the whole frame)."""
    pos, tgt = np.asarray(cam["pos"], float), np.asarray(cam["target"], float)
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(cam.get("up") or [0, 0, 1], float)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    x0, y0, w, h = cam.get("rect") or [0, 0, frame_size[0], frame_size[1]]
    d = np.asarray(point, float) - pos
    xc, yc, zc = float(d @ right), float(d @ up2), float(d @ fwd)
    if cam.get("ortho"):
        nx, ny = xc / (cam["ortho"]["w"] / 2), yc / (cam["ortho"]["h"] / 2)
    else:
        if zc <= 1e-9:
            return float("nan"), float("nan"), zc
        th = math.tan(math.radians(cam["fov"]) / 2)
        nx, ny = xc / (zc * th * (w / h)), yc / (zc * th)
    return x0 + (nx + 1) / 2 * w, y0 + (1 - ny) / 2 * h, zc


def ball_radius_px(cam: dict, depth: float, radius_m: float, frame_size: Sequence[float]) -> float:
    h = (cam.get("rect") or [0, 0, frame_size[0], frame_size[1]])[3]
    if cam.get("ortho"):
        return radius_m / (cam["ortho"]["h"] / 2) * (h / 2)
    return radius_m * (h / 2) / (depth * math.tan(math.radians(cam["fov"]) / 2))


def _inside(cam: dict, x: float, y: float, frame_size: Sequence[float]) -> bool:
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    x0, y0, w, h = cam.get("rect") or [0, 0, frame_size[0], frame_size[1]]
    return x0 <= x <= x0 + w and y0 <= y <= y0 + h


def dump_tracks(doc: dict, th: Thresholds | None = None) -> dict:
    """Per-frame visibility and ball radius from the dump."""
    th = th or Thresholds()
    size = (doc["width"], doc["height"])
    rad = float(doc.get("ball_radius_m", th.ball_radius_m))
    ball_applicable, ball_in, players_applicable, players_in, r_px = [], [], [], [], []
    for f in doc["frames"]:
        cam = _frame_cam(doc, f)
        b = f.get("ball")
        ball_applicable.append(b is not None)
        if b is None:
            ball_in.append(False)
            r_px.append(float("nan"))
        else:
            x, y, z = project(cam, b, size)
            vis = z > 0 and _inside(cam, x, y, size)
            ball_in.append(vis)
            r_px.append(ball_radius_px(cam, z, rad, size) if vis else float("nan"))
        pl = f.get("players") or []
        players_applicable.append(len(pl) > 0)
        pj = [project(cam, p, size) for p in pl]
        players_in.append(any(z > 0 and _inside(cam, x, y, size) for x, y, z in pj))
    return {"ball_applicable": ball_applicable, "ball_in": ball_in, "players_applicable": players_applicable,
            "players_in": players_in, "r_px": r_px, "radius_m": rad}


def _coverage(applicable: Sequence[bool], inside: Sequence[bool], fps: float, th: Thresholds) -> dict:
    idx = [i for i, a in enumerate(applicable) if a]
    n = len(idx)
    if n == 0:
        return {"n": 0}
    miss = [applicable[i] and not inside[i] for i in range(len(applicable))]
    gap, at = _longest_run(miss)
    return {"n": n, "ratio": sum(1 for i in idx if inside[i]) / n, "longest_gap_s": gap / fps,
            "gap_start_frame": at if gap else None}


def gate_s02(doc: dict, th: Thresholds | None = None,
             intended: Sequence[IntendedEvent] | None = None) -> dict:
    th = th or Thresholds()
    name = "ball and players in frame"
    viol = G.FAIL if th.strict_style else G.WARN
    thr = f"ratio >= {th.in_frame_ratio} and longest gap < {th.max_gap_s} s (ball and players)"
    t = dump_tracks(doc, th)
    fps = float(doc["fps"])
    n_frames = len(doc["frames"])
    ball_applicable = list(t["ball_applicable"])
    players_applicable = list(t["players_applicable"])
    offscreen_count: int | None = None
    ball_before, players_before = sum(ball_applicable), sum(players_applicable)
    if intended is not None:
        off_mask = covered_mask(n_frames, intended, kinds=OFFSCREEN_KINDS)
        offscreen_count = sum(1 for m in off_mask if m)
        for i, masked in enumerate(off_mask):
            if masked:
                ball_applicable[i] = False
                players_applicable[i] = False
    ball = _coverage(ball_applicable, t["ball_in"], fps, th)
    pl = _coverage(players_applicable, t["players_in"], fps, th)
    if ball["n"] == 0 or pl["n"] == 0:
        # Tell "the dump has none" from "the declared offscreen/cutaway events cover every applicable frame".
        if ball["n"] == 0:
            masked = ball_before > 0
            reason = ("every frame with a ball position is covered by declared offscreen or cutaway events"
                      if masked else "dump has no ball positions")
        else:
            masked = players_before > 0
            reason = ("every frame with player positions is covered by declared offscreen or cutaway events"
                      if masked else "dump has no player positions")
        detail_na: dict[str, Any] = {"reason": reason, "threshold_source": "S"}
        if offscreen_count is not None:
            detail_na["intended_offscreen_frames"] = offscreen_count
        return G.make_gate("S02", name, G.NOTM, None, thr, LESSON, detail_na)

    def ok(c):
        return c["ratio"] >= th.in_frame_ratio and c["longest_gap_s"] < th.max_gap_s
    rnd = lambda c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
    status = G.PASS if ok(ball) and ok(pl) else viol
    detail: dict[str, Any] = {"ball": rnd(ball), "players": rnd(pl), "frames": n_frames, "threshold_source": "S"}
    if offscreen_count is not None:
        detail["intended_offscreen_frames"] = offscreen_count
    return G.make_gate("S02", name, status, round(min(ball["ratio"], pl["ratio"]), 4), thr, LESSON, detail)


def gate_s03(doc: dict, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "minimum ball radius in pixels"
    viol = G.FAIL if th.strict_style else G.WARN
    thr = f"min radius >= {th.min_ball_px} px"
    t = dump_tracks(doc, th)
    r = np.asarray([v for v in t["r_px"] if math.isfinite(v)])
    if len(r) == 0:
        return G.make_gate("S03", name, G.NOTM, None, thr, LESSON,
                           {"reason": "ball never in frame in the dump", "threshold_source": "S"})
    small = int((r < th.min_ball_px).sum())
    detail = {"min_px": round(float(r.min()), 3), "p05_px": round(float(np.percentile(r, 5)), 3),
              "median_px": round(float(np.median(r)), 3), "frames_below": small, "frames_measured": len(r),
              "radius_m": t["radius_m"], "threshold_source": "S"}
    return G.make_gate("S03", name, G.PASS if float(r.min()) >= th.min_ball_px else viol,
                       round(float(r.min()), 3), thr, LESSON, detail)


# ------------------------------------------------------------------ S05 tone mapping
# ------------------------------------------------------------------ S05 tone mapping

_TM_WORD = "TONE_MAPPING"
_TM_JSON = re.compile(r"TONE_MAPPING[:\s]\s*(\{.*\})")


def parse_tone_log(text: str) -> list[dict]:
    """One entry per log line that contains ``TONE_MAPPING``. A line whose JSON cannot be read (trailing
    garbage that breaks the object, a colon glued to the object, a truncated line) becomes
    ``{"unparsable": <line>}`` and makes S05 FAIL: a line that cannot be read is never ignored, because it may be
    the one canvas that differs. Escaped quotes, as browser consoles print them, are accepted."""
    out = []
    for line in text.splitlines():
        if _TM_WORD not in line:
            continue
        m = _TM_JSON.search(line)
        try:
            obj = json.loads(m.group(1).replace('\\"', '"')) if m else None
        except json.JSONDecodeError:
            obj = None
        out.append(obj if isinstance(obj, dict) else {"unparsable": line.strip()[:200]})
    return out


def gate_s05(expected: dict | None, log_text: str | None, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "tone mapping matches render log"
    thr = "every logged TONE_MAPPING equals the scene meta (name, exposure); an unreadable line fails"
    if not isinstance(expected, dict) or "name" not in expected or "exposure" not in expected:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON,
                           {"reason": "no expected tone mapping (dump tone_mapping)", "threshold_source": "M"})
    if log_text is None:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON,
                           {"reason": "no render log given", "threshold_source": "M"})
    seen = parse_tone_log(log_text)
    if not seen:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON,
                           {"reason": "render log has no TONE_MAPPING line", "expected": expected,
                            "threshold_source": "M"})

    def differs(s: dict) -> bool:
        e = s.get("exposure")
        if "unparsable" in s or s.get("name") != expected["name"]:
            return True
        return isinstance(e, bool) or not isinstance(e, (int, float)) or abs(float(e) - float(expected["exposure"])) > th.exposure_tol
    bad = [s for s in seen if differs(s)]
    return G.make_gate("S05", name, G.FAIL if bad else G.PASS, len(bad), thr, LESSON,
                       {"expected": expected, "log_lines": len(seen), "mismatched": bad[:5],
                        "threshold_source": "M"})


# ------------------------------------------------------------------ S07 cut jump

_M_Y = np.array([0.2126729, 0.7151522, 0.0721750])


def _pool_sum(rgb: np.ndarray, s: int) -> np.ndarray:
    """Sum of every s x s block (uint16, exact); the mean is the sum divided by s*s."""
    h, w = (rgb.shape[0] // s) * s, (rgb.shape[1] // s) * s
    x = rgb[:h, :w].astype(np.uint16)
    acc = x[0::s, 0::s].copy()
    for i in range(s):
        for j in range(s):
            if i or j:
                acc += x[i::s, j::s]
    return acc


def _pool(rgb: np.ndarray, s: int) -> np.ndarray:
    return _pool_sum(rgb, s).astype(np.float32) / np.float32(s * s)


_LIN_LUT: dict[int, np.ndarray] = {}


def _lin(sums: np.ndarray, s: int) -> np.ndarray:
    """sRGB -> linear light of block sums through a lookup table (a block sum is an integer, so this is exact)."""
    if s not in _LIN_LUT:
        c = np.arange(255 * s * s + 1, dtype=np.float64) / (255.0 * s * s)
        _LIN_LUT[s] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _LIN_LUT[s][sums]


def _lstar(rgb: np.ndarray, s: int = 2) -> np.ndarray:
    """CIE L* (D65), float32, of the s x s block means of an RGB frame; equals ``srgb_to_lab(mean)[..., 0]``."""
    y = _lin(_pool_sum(rgb, s), s) @ _M_Y.astype(np.float32)
    f = np.where(y > 216 / 24389, np.cbrt(y), (np.float32(24389 / 27) * y + 16) / 116)
    return (116 * f - 16).astype(np.float32)


def frame_features(rgb: np.ndarray) -> dict:
    """Everything S07 needs from one frame, computed once: Lab at 1/4 size (colour) and the L* edge map at 1/2."""
    from .cut_jump import edge_map
    lab = srgb_to_lab(_pool(rgb, 4))
    mag, mask = edge_map(_lstar(rgb, 2))
    return {"lab": lab, "mag": mag, "mask": mask}


def step_metrics(fa: dict, fb: dict) -> dict:
    """Colour (mean per-pixel dE00) and edge shift between two frames' features, as cut-jump measures them."""
    from .cut_jump import phase_correlation
    s = 2
    de = float(ciede2000(fa["lab"], fb["lab"]).mean())
    dx, dy, sharp = phase_correlation(fa["mag"], fb["mag"])
    reliable = bool(fa["mask"].any() and fb["mask"].any() and sharp >= 5)
    return {"de": de, "shift": float(math.hypot(dx, dy)) * s, "reliable": reliable}


def gate_s07(frames: dict[int, np.ndarray], cuts: Sequence[int], th: Thresholds | None = None,
             declared: bool = True) -> dict:
    """``frames`` maps index -> RGB frame and must hold c-1..c and the context steps for every cut c.

    The gate checks cuts that must be seamless (a handoff between two renders of the same scene), so only
    ``declared`` cuts give a verdict. Cuts found by scene detection are editorial; they are measured and
    reported as INFO."""
    th = th or Thresholds()
    name = "cut jump"
    viol = G.FAIL if th.strict_style else G.WARN
    thr = f"excess over neighbouring steps: dE00 <= {th.cut_color_excess}, shift <= {th.cut_shift_excess} px"
    if not cuts:
        return G.make_gate("S07", name, G.SKIP, None, thr, LESSON,
                           {"reason": "no seams to check (cuts is empty)", "threshold_source": "S"})
    cache: dict[int, dict] = {}

    def feat(k: int) -> dict:
        if k not in cache:
            cache[k] = frame_features(frames[k])
        return cache[k]
    rows = []
    for c in cuts:
        cut = step_metrics(feat(c - 1), feat(c))
        base = [step_metrics(feat(k - 1), feat(k)) for k in
                [*range(c - th.cut_context, c), *range(c + 1, c + 1 + th.cut_context)]
                if (k - 1) in frames and k in frames]
        b_de = float(np.median([m["de"] for m in base])) if base else 0.0
        b_sh = float(np.median([m["shift"] for m in base])) if base else 0.0
        ex_de = cut["de"] - b_de
        ex_sh = (cut["shift"] - b_sh) if cut["reliable"] else 0.0
        rows.append({"cut_frame": c, "de": round(cut["de"], 3), "de_baseline": round(b_de, 3),
                     "de_excess": round(ex_de, 3), "shift_px": round(cut["shift"], 3),
                     "shift_baseline_px": round(b_sh, 3), "shift_excess_px": round(ex_sh, 3),
                     "shift_reliable": cut["reliable"],
                     "fail": ex_de > th.cut_color_excess or ex_sh > th.cut_shift_excess})
    worst = max(rows, key=lambda r: max(r["de_excess"] / th.cut_color_excess, r["shift_excess_px"] / th.cut_shift_excess))
    status = (viol if any(r["fail"] for r in rows) else G.PASS) if declared else G.INFO
    return G.make_gate("S07", name, status, worst["de_excess"], thr,
                       LESSON, {"cuts": rows, "worst_cut_frame": worst["cut_frame"],
                                "worst_shift_excess_px": worst["shift_excess_px"], "declared": declared,
                                "threshold_source": "S"})


def detect_cuts(video: str | Path, score: float = 0.3) -> list[int]:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; ffmpeg scene score for auto-detected cuts, same value as Thresholds.scene_cut_score)
    """Frame indices where ffmpeg's scene score exceeds ``score`` (first frame of the new shot)."""
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf",
           f"select='gt(scene\\,{score})',metadata=print:file=-", "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(scrub_text("ffmpeg failed: " + r.stderr.strip()[-300:]))
    # metadata lines carry pts_time; map to frame index through the frame rate (constant rate, PTS from 0)
    fps = video_fps(video)
    out = []
    for line in r.stdout.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            out.append(int(round(float(m.group(1)) * fps)))
    return out


def load_cut_frames(video: str | Path, cuts: Sequence[int], th: Thresholds, total: int) -> dict[int, np.ndarray]:
    need = set()
    for c in cuts:
        need.update(k for k in range(c - th.cut_context - 1, c + th.cut_context + 1) if 0 <= k < total)
    flt, _ = decode_filter(video_info(video))
    return read_video_frames(video, sorted(need), flt)


# ------------------------------------------------------------------ driver

NAMES = {"S01": "blank or static frames", "S02": "ball and players in frame", "S03": "minimum ball radius in pixels",
         "S05": "tone mapping matches render log", "S07": "cut jump"}


def _video_facts(video: str | Path) -> dict:
    """width, height, fps and frame count of the video; raises when ffprobe cannot read it."""
    info = video_info(video)
    return {"width": int(info["width"]), "height": int(info["height"]), "fps": video_fps(video),
            "frames": video_frame_count(video)}


def _dump_video_mismatch(doc: dict, v: dict) -> str | None:
    if int(doc["width"]) != v["width"] or int(doc["height"]) != v["height"]:
        return f"dump is {doc['width']}x{doc['height']} but the video is {v['width']}x{v['height']}"
    if abs(float(doc["fps"]) - v["fps"]) > 0.01:
        return f"dump fps is {doc['fps']} but the video is {v['fps']:.3f}"
    if len(doc["frames"]) != v["frames"]:
        return f"dump has {len(doc['frames'])} frames but the video has {v['frames']}"
    return None


def run(video: str | Path | None = None, dump: str | Path | dict | None = None, log: str | Path | None = None,
        cuts: Iterable[int] | None = None, auto_cuts: bool = False, only: Iterable[str] = ALL_GATES,
        th: Thresholds | None = None, tone_expected: dict | None = None,
        intended: str | Path | Sequence[IntendedEvent] | None = None,
        words: str | Path | Sequence[WordTiming] | None = None) -> dict:
    """Run the selected gates. Raises OSError for a missing input file and ValueError for unknown gate ids,
    invalid intended events or malformed word timings; everything that cannot be measured is a NOTM gate with a reason."""
    th = th or Thresholds()
    speech_intervals([], th.speech_pad_s)  # raises WordTimingsError (a ValueError) before anything runs
    only = set(only)
    unknown = only - set(ALL_GATES)
    if unknown:
        raise ValueError(f"unknown gate ids {sorted(unknown)}; S04 and S06 are reserved")
    gates: list[dict] = []
    inputs: dict[str, str] = {}
    intended_path = intended if isinstance(intended, (str, Path)) else None
    words_path = words if isinstance(words, (str, Path)) else None
    if words_path is not None and not str(words_path).strip():
        raise ValueError("--words needs a file path (got an empty value)")
    for p in (video, dump if not isinstance(dump, dict) else None, log, intended_path, words_path):
        if p:
            inputs[Path(p).name] = G.sha256_file(p)  # raises OSError when missing
    intended_events: list[IntendedEvent] | None = None
    if intended_path is not None:
        intended_events = load_intended(intended_path)
    elif intended is not None:
        intended_events = list(intended)

    word_list: list[WordTiming] | None = None
    if words_path is not None:
        word_list = load_word_timings(words_path)
    elif words is not None:
        if isinstance(words, (list, tuple)) and all(isinstance(x, WordTiming) for x in words):
            word_list = list(words)
        else:
            word_list = load_word_timings(list(words) if isinstance(words, tuple) else words)
    if word_list is not None:
        speech_intervals(word_list, 0.0)  # validates ready-made WordTiming objects as well
    winfo = _words_info(word_list, safe_name(words_path) if words_path is not None else None)

    def notm(gid: str, reason: str, **extra):
        gates.append(G.make_gate(gid, NAMES[gid], G.NOTM, None, None, LESSON, {"reason": reason, **extra}))

    doc = None
    dump_err = None
    if dump is not None:
        try:
            doc = load_dump(dump)
        except (DumpError, json.JSONDecodeError, UnicodeDecodeError) as e:
            dump_err = scrub_text(f"camera dump unusable: {e}")
    facts = None
    video_err = None
    if video:
        try:
            facts = _video_facts(video)
        except (subprocess.CalledProcessError, RuntimeError, KeyError, ValueError, json.JSONDecodeError) as e:
            video_err = f"video unreadable: {type(e).__name__}"
    if intended_events is not None:
        total_frames = facts["frames"] if facts is not None else (len(doc["frames"]) if doc is not None else None)
        if total_frames:
            validate_coverage(intended_events, total_frames, kinds=HOLD_KINDS)
            validate_coverage(intended_events, total_frames, kinds=OFFSCREEN_KINDS)
            validate_coverage(intended_events, total_frames)
    if "S01" in only:
        if not video:
            notm("S01", "no video given", **winfo)
        elif video_err:
            notm("S01", video_err, **winfo)
        else:
            try:
                diff, spread = motion_series(video)
            except RuntimeError as e:
                diff, spread = [], []
                video_err = scrub_text(f"video unreadable: {e}")
            if video_err:
                notm("S01", video_err, **winfo)
            else:
                gates.append(gate_s01(diff, spread, facts["fps"], th, intended=intended_events, words=word_list,
                                      words_name=safe_name(words_path) if words_path is not None else None))
    for gid in ("S02", "S03"):
        if gid not in only:
            continue
        if doc is None:
            notm(gid, dump_err or "no camera dump given", video_checked=False)
        elif video and video_err:
            notm(gid, video_err, video_checked=False)
        elif facts and _dump_video_mismatch(doc, facts):
            notm(gid, _dump_video_mismatch(doc, facts), video_checked=True)
        else:
            g = gate_s02(doc, th, intended=intended_events) if gid == "S02" else gate_s03(doc, th)
            g["detail"]["video_checked"] = bool(facts)
            gates.append(g)
    if "S05" in only:
        exp = tone_expected or (doc or {}).get("tone_mapping")
        text = Path(log).read_text(encoding="utf-8", errors="replace") if log else None
        gates.append(gate_s05(exp, text, th))
    if "S07" in only:
        if not video:
            notm("S07", "no video given")
        elif video_err:
            notm("S07", video_err)
        else:
            given = cuts if cuts is not None else ((doc or {}).get("cuts") if doc and "cuts" in doc else None)
            if given is None:
                # nothing says whether a seam exists: not measured (an explicit empty list means "no seams")
                cl = detect_cuts(video, th.scene_cut_score) if auto_cuts else []
                declared = False
                if not cl:
                    notm("S07", "seams not declared (give cuts in the dump or --cuts; use an empty list for none)")
            else:
                cl, declared = sorted(set(int(c) for c in given)), True
            if cl:
                inside = [c for c in cl if 0 < c < facts["frames"]]
                if not inside:
                    notm("S07", f"declared cuts {cl[:5]} are outside the video ({facts['frames']} frames)")
                else:
                    try:
                        fr = load_cut_frames(video, inside, th, facts["frames"])
                        gates.append(gate_s07(fr, inside, th, declared))
                    except (subprocess.CalledProcessError, RuntimeError, KeyError) as e:
                        notm("S07", f"frames could not be decoded: {type(e).__name__}")
            elif given is not None:
                gates.append(gate_s07({}, [], th))
    gates.sort(key=lambda g: g["id"])
    return G.make_result(TOOL, TOOL_VERSION, gates, inputs)


def _parse_tone(text: str) -> dict:
    name, sep, exp = text.rpartition(":")
    if not sep or not name:
        raise ValueError("--tone-mapping must look like NAME:EXPOSURE, for example NeutralToneMapping:1.0")
    try:
        return {"name": name, "exposure": float(exp)}
    except ValueError:
        raise ValueError(f"exposure {exp!r} is not a number") from None


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="screen-gates", description="Screen content gates S01, S02, S03, S05, S07.")
    ap.add_argument("--video")
    ap.add_argument("--dump", help="camera dump (docs/CAMERA_DUMP.md)")
    ap.add_argument("--log", help="render log with TONE_MAPPING lines")
    ap.add_argument("--tone-mapping", metavar="NAME:EXPOSURE",
                    help="expected tone mapping for S05 (overrides tone_mapping of the dump)")
    ap.add_argument("--cuts", help="comma separated frame indices of the first frame after each cut that must be "
                                   "seamless; an empty string declares that there are none")
    ap.add_argument("--auto-cuts", action="store_true",
                    help="when no cuts are declared, measure ffmpeg scene cuts and report them as INFO "
                         "(editorial cuts are intended jumps)")
    ap.add_argument("--intended", help="JSON file of declared intended events (intended-events/1)")
    ap.add_argument("--words", help="word timings JSON (word-timings/1): S01 then flags a static window only when "
                                    "it is also silent; static windows under speech are reported as information")
    ap.add_argument("--speech-pad-s", type=float, help="padding around each word for --words (default 0.15 s)")
    ap.add_argument("--only", help="comma separated gate ids (default: all five)")
    ap.add_argument("--motion-min", type=float)
    ap.add_argument("--min-ball-px", type=float)
    ap.add_argument("--strict-style", action="store_true",
                    help="treat style-threshold violations (S01, S02, S03, S07) as FAIL instead of WARN")
    ap.add_argument("-o", "--output")
    x = ap.parse_args(argv)
    th = Thresholds(strict_style=x.strict_style)
    if x.motion_min is not None:
        th.motion_min = x.motion_min
    if x.min_ball_px is not None:
        th.min_ball_px = x.min_ball_px
    if x.speech_pad_s is not None:
        th.speech_pad_s = x.speech_pad_s
    try:
        tone = _parse_tone(x.tone_mapping) if x.tone_mapping else None
        cuts = None if x.cuts is None else [int(c) for c in x.cuts.split(",") if c.strip()]
        doc = run(x.video, x.dump, x.log, cuts, x.auto_cuts, x.only.split(",") if x.only else ALL_GATES, th, tone,
                  intended=x.intended, words=x.words)
    except (ValueError, IntendedError) as e:
        print(scrub_text(f"usage error: {e}"), file=sys.stderr)
        return G.EXIT_USAGE
    except (OSError, subprocess.CalledProcessError) as e:
        print(scrub_text(f"io error: {type(e).__name__}: {e}"), file=sys.stderr)
        return G.EXIT_IO
    except Exception as e:  # noqa: BLE001 - the exit-code contract: internal errors are 4, never a FAIL
        print(scrub_text(f"internal error: {type(e).__name__}: {e}"), file=sys.stderr)
        return G.EXIT_INTERNAL
    if x.output:
        G.write(x.output, doc)
    else:
        print(G.dumps(doc))
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
