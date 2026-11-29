"""Screen content gates S01, S02, S03, S05, S07 (gate-result/1 ids; S04 and S06 are reserved).

  S01  blank or static window      ffmpeg tblend (difference) + signalstats on the video
  S02  ball and players in frame   projection of a camera dump (docs/CAMERA_DUMP.md), not image detection
  S03  minimum ball radius in px   same projection
  S05  tone mapping consistency    scene meta (dump or CLI) vs the render log, rule based
  S07  cut jump                    color and edge-shift excess at declared cuts vs the neighbouring steps

All thresholds are starting values [T] and can be overridden (``Thresholds`` / CLI flags). A gate that
could not be measured is NOTM, never PASS.

  python -m render_qa.screen_gates --video clip.mp4 [--dump cam.json] [--log render.log] [--cuts 120,240]
         [--auto-cuts] [--only S01,S05,S07] [-o result.json]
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

from . import gates as G
from .common import (ciede2000, decode_filter, ffmpeg_path, read_video_frames, srgb_to_lab, video_frame_count,
                     video_info)

TOOL = "render_qa.screen_gates"
TOOL_VERSION = "0.1.0"
LESSON = "RQ-01"
DUMP_SCHEMA = "camera-dump/1"
ALL_GATES = ("S01", "S02", "S03", "S05", "S07")


@dataclass
class Thresholds:
    window_s: float = 1.0            # S01: a window this long must contain motion
    motion_min: float = 0.05         # S01: mean tblend |diff| of luma (0..255 scale) below this = static [T]
    flat_range: float = 2.0          # S01: YHIGH - YLOW at or below this = flat (blank) frame [T]
    in_frame_ratio: float = 0.95     # S02 [T]
    max_gap_s: float = 0.5           # S02: longest run of frames without ball (or without players) [T]
    ball_radius_m: float = 0.0335    # S03 default (tennis ball) when the dump does not give one
    min_ball_px: float = 3.0         # S03 [T]
    exposure_tol: float = 1e-6       # S05
    cut_color_excess: float = 2.0    # S07: dE00 over the neighbouring-step median [T], default of cut-jump
    cut_shift_excess: float = 1.0    # S07: px over the neighbouring-step median [T], default of cut-jump
    cut_context: int = 5             # S07: steps on each side used as the baseline
    scene_cut_score: float = 0.3     # S07 --auto-cuts: ffmpeg scene score


# ------------------------------------------------------------------ ffmpeg statistics (S01)

_KEY = re.compile(r"lavfi\.signalstats\.(\w+)=(-?[0-9.eE+-]+)")


def _signalstats(video: str | Path, pre: str = "") -> dict[str, list[float]]:
    """Per-frame signalstats of the decoded video (after the optional filter chain ``pre``)."""
    vf = (pre + "," if pre else "") + "signalstats,metadata=print:file=-"
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", vf,
           "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr.strip()[-300:])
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
    """(per-step mean luma difference between consecutive frames, per-frame luma spread YHIGH-YLOW)."""
    diff = _signalstats(video, "tblend=all_mode=difference")["YAVG"]
    st = _signalstats(video)
    spread = [h - l for h, l in zip(st["YHIGH"], st["YLOW"])]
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


def gate_s01(diff: Sequence[float], spread: Sequence[float], fps: float, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "blank or static frames"
    w = max(2, int(round(th.window_s * fps)))
    means = _window_means(diff, w)
    if len(means) == 0:
        return G.make_gate("S01", name, G.NOTM, None, f"window mean >= {th.motion_min}", LESSON,
                           {"reason": f"clip shorter than the {th.window_s} s window", "steps": len(diff)})
    lo = int(np.argmin(means))
    flat = [s <= th.flat_range for s in spread]
    flat_len, flat_at = _longest_run(flat)
    static_fail = float(means[lo]) < th.motion_min
    blank_fail = flat_len >= w
    detail = {"min_window_mean": round(float(means[lo]), 4), "window_start_s": round(lo / fps, 3),
              "window_frames": w, "steps": len(diff), "flat_frames": int(sum(flat)),
              "longest_flat_run_frames": flat_len,
              "longest_flat_run_start_s": round(flat_at / fps, 3) if flat_at >= 0 else None,
              "median_step_mean": round(float(np.median(diff)), 4)}
    return G.make_gate("S01", name, G.FAIL if static_fail or blank_fail else G.PASS, round(float(means[lo]), 4),
                       f"window mean >= {th.motion_min} and flat run < {w} frames", LESSON, detail)


# ------------------------------------------------------------------ camera dump (S02, S03, S05)

class DumpError(ValueError):
    pass


def load_dump(src: str | Path | dict) -> dict:
    """Read and check a camera-dump/1 document. Raises DumpError listing the problems."""
    doc = src if isinstance(src, dict) else json.loads(Path(src).read_text(encoding="utf-8"))
    errs: list[str] = []
    if doc.get("schema") != DUMP_SCHEMA:
        errs.append(f"schema must be {DUMP_SCHEMA}")
    for k in ("fps", "width", "height"):
        if not isinstance(doc.get(k), (int, float)) or doc.get(k) <= 0:
            errs.append(f"{k} must be a positive number")
    frames = doc.get("frames")
    if not isinstance(frames, list) or not frames:
        errs.append("frames must be a non-empty list")
        frames = []
    cams = doc.get("cameras") or {}
    for i, f in enumerate(frames[:100000]):
        cam = f.get("cam")
        if isinstance(cam, str):
            cam = cams.get(cam)
        if not isinstance(cam, dict) or "pos" not in cam or "target" not in cam or not ("fov" in cam or "ortho" in cam):
            errs.append(f"frames[{i}].cam needs pos, target and fov or ortho")
        if errs and len(errs) >= 8:
            break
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


def gate_s02(doc: dict, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "ball and players in frame"
    thr = f"ratio >= {th.in_frame_ratio} and longest gap < {th.max_gap_s} s (ball and players)"
    t = dump_tracks(doc, th)
    fps = float(doc["fps"])
    ball = _coverage(t["ball_applicable"], t["ball_in"], fps, th)
    pl = _coverage(t["players_applicable"], t["players_in"], fps, th)
    if ball["n"] == 0 or pl["n"] == 0:
        return G.make_gate("S02", name, G.NOTM, None, thr, LESSON,
                           {"reason": "dump has no ball positions" if ball["n"] == 0 else "dump has no player positions"})

    def ok(c):
        return c["ratio"] >= th.in_frame_ratio and c["longest_gap_s"] < th.max_gap_s
    rnd = lambda c: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
    status = G.PASS if ok(ball) and ok(pl) else G.FAIL
    return G.make_gate("S02", name, status, round(min(ball["ratio"], pl["ratio"]), 4), thr, LESSON,
                       {"ball": rnd(ball), "players": rnd(pl), "frames": len(doc["frames"])})


def gate_s03(doc: dict, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "minimum ball radius in pixels"
    thr = f"min radius >= {th.min_ball_px} px"
    t = dump_tracks(doc, th)
    r = np.asarray([v for v in t["r_px"] if math.isfinite(v)])
    if len(r) == 0:
        return G.make_gate("S03", name, G.NOTM, None, thr, LESSON, {"reason": "ball never in frame in the dump"})
    small = int((r < th.min_ball_px).sum())
    detail = {"min_px": round(float(r.min()), 3), "p05_px": round(float(np.percentile(r, 5)), 3),
              "median_px": round(float(np.median(r)), 3), "frames_below": small, "frames_measured": len(r),
              "radius_m": t["radius_m"]}
    return G.make_gate("S03", name, G.PASS if float(r.min()) >= th.min_ball_px else G.FAIL,
                       round(float(r.min()), 3), thr, LESSON, detail)


# ------------------------------------------------------------------ S05 tone mapping

_TM_TAG = re.compile(r"TONE_MAPPING (\{.*?\})(?:\"|$|\s)")


def parse_tone_log(text: str) -> list[dict]:
    """TONE_MAPPING {"name": ..., "exposure": ...} lines of a render log (escaped quotes tolerated)."""
    out = []
    for line in text.splitlines():
        m = _TM_TAG.search(line)
        if m:
            try:
                out.append(json.loads(m.group(1).replace('\\"', '"')))
            except json.JSONDecodeError:
                out.append({"unparsable": m.group(1)})
    return out


def gate_s05(expected: dict | None, log_text: str | None, th: Thresholds | None = None) -> dict:
    th = th or Thresholds()
    name = "tone mapping matches render log"
    thr = "every logged TONE_MAPPING equals the scene meta (name, exposure)"
    if not expected or "name" not in expected or "exposure" not in expected:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON, {"reason": "no expected tone mapping (dump tone_mapping)"})
    if log_text is None:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON, {"reason": "no render log given"})
    seen = parse_tone_log(log_text)
    if not seen:
        return G.make_gate("S05", name, G.NOTM, None, thr, LESSON,
                           {"reason": "render log has no TONE_MAPPING line", "expected": expected})
    bad = [s for s in seen if s.get("name") != expected["name"] or not isinstance(s.get("exposure"), (int, float))
           or abs(float(s["exposure"]) - float(expected["exposure"])) > th.exposure_tol]
    return G.make_gate("S05", name, G.FAIL if bad else G.PASS, len(bad), thr, LESSON,
                       {"expected": expected, "log_lines": len(seen), "mismatched": bad[:5]})


# ------------------------------------------------------------------ S07 cut jump

def _small_lab(rgb: np.ndarray, s: int = 4) -> np.ndarray:
    h, w = (rgb.shape[0] // s) * s, (rgb.shape[1] // s) * s
    small = rgb[:h, :w].astype(np.float64).reshape(h // s, s, w // s, s, 3).mean((1, 3))
    return srgb_to_lab(small)


def step_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """Color (mean per-pixel dE00) and edge shift between two RGB frames, as cut-jump measures them."""
    from .cut_jump import edge_map, phase_correlation
    de = float(ciede2000(_small_lab(a), _small_lab(b)).mean())
    s = 2
    la = _small_lab(a, s)[..., 0]
    lb = _small_lab(b, s)[..., 0]
    ma, ka = edge_map(la)
    mb, kb = edge_map(lb)
    dx, dy, sharp = phase_correlation(ma, mb)
    reliable = bool(ka.any() and kb.any() and sharp >= 5)
    return {"de": de, "shift": float(math.hypot(dx, dy)) * s, "reliable": reliable}


def gate_s07(frames: dict[int, np.ndarray], cuts: Sequence[int], th: Thresholds | None = None,
             declared: bool = True) -> dict:
    """``frames`` maps index -> RGB frame and must hold c-1..c and the context steps for every cut c.

    The gate checks cuts that must be seamless (a handoff between two renders of the same scene), so only
    ``declared`` cuts give a verdict. Cuts found by scene detection are editorial; they are measured and
    reported as INFO."""
    th = th or Thresholds()
    name = "cut jump"
    thr = f"excess over neighbouring steps: dE00 <= {th.cut_color_excess}, shift <= {th.cut_shift_excess} px"
    if not cuts:
        return G.make_gate("S07", name, G.SKIP, None, thr, LESSON, {"reason": "no cuts declared"})
    rows = []
    for c in cuts:
        cut = step_metrics(frames[c - 1], frames[c])
        base = [step_metrics(frames[k - 1], frames[k]) for k in
                [*range(c - th.cut_context, c), *range(c + 1, c + 1 + th.cut_context + 0)]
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
    status = (G.FAIL if any(r["fail"] for r in rows) else G.PASS) if declared else G.INFO
    return G.make_gate("S07", name, status, worst["de_excess"], thr,
                       LESSON, {"cuts": rows, "worst_cut_frame": worst["cut_frame"],
                                "worst_shift_excess_px": worst["shift_excess_px"], "declared": declared})


def detect_cuts(video: str | Path, score: float = 0.3) -> list[int]:
    """Frame indices where ffmpeg's scene score exceeds ``score`` (first frame of the new shot)."""
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf",
           f"select='gt(scene\\,{score})',metadata=print:file=-", "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr.strip()[-300:])
    # metadata lines carry pts_time; map to frame index through the frame rate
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

def run(video: str | Path | None = None, dump: str | Path | dict | None = None, log: str | Path | None = None,
        cuts: Iterable[int] | None = None, auto_cuts: bool = False, only: Iterable[str] = ALL_GATES,
        th: Thresholds | None = None, tone_expected: dict | None = None) -> dict:
    th = th or Thresholds()
    only = set(only)
    unknown = only - set(ALL_GATES)
    if unknown:
        raise ValueError(f"unknown gate ids {sorted(unknown)}; S04 and S06 are reserved")
    gates: list[dict] = []
    inputs: dict[str, str] = {}
    for label, p in (("video", video), ("dump", dump if not isinstance(dump, dict) else None), ("log", log)):
        if p:
            inputs[Path(p).name] = G.sha256_file(p)

    def notm(gid: str, name: str, reason: str):
        gates.append(G.make_gate(gid, name, G.NOTM, None, None, LESSON, {"reason": reason}))

    doc = None
    dump_err = None
    if dump is not None:
        try:
            doc = load_dump(dump)
        except (DumpError, json.JSONDecodeError, OSError) as e:
            dump_err = f"camera dump unusable: {e}"
    nframes = None
    if video:
        try:
            nframes = video_frame_count(video)
        except Exception:  # noqa: BLE001
            nframes = None
    if "S01" in only:
        if not video:
            notm("S01", "blank or static frames", "no video given")
        else:
            diff, spread = motion_series(video)
            gates.append(gate_s01(diff, spread, video_fps(video), th))
    for gid, fn, nm in (("S02", gate_s02, "ball and players in frame"), ("S03", gate_s03, "minimum ball radius in pixels")):
        if gid not in only:
            continue
        if doc is None:
            notm(gid, nm, dump_err or "no camera dump given")
        elif nframes is not None and nframes != len(doc["frames"]):
            notm(gid, nm, f"dump has {len(doc['frames'])} frames but the video has {nframes}")
        else:
            gates.append(fn(doc, th))
    if "S05" in only:
        exp = tone_expected or (doc or {}).get("tone_mapping")
        text = Path(log).read_text(encoding="utf-8", errors="replace") if log else None
        gates.append(gate_s05(exp, text, th))
    if "S07" in only:
        if not video:
            notm("S07", "cut jump", "no video given")
        else:
            cl = sorted(set(int(c) for c in (cuts if cuts is not None else (doc or {}).get("cuts") or [])))
            declared = bool(cl)
            if not cl and auto_cuts:
                cl = detect_cuts(video, th.scene_cut_score)
            cl = [c for c in cl if nframes is None or 0 < c < nframes]
            fr = load_cut_frames(video, cl, th, nframes or 10 ** 9) if cl else {}
            gates.append(gate_s07(fr, cl, th, declared))
    return G.make_result(TOOL, TOOL_VERSION, gates, inputs)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="screen-gates", description="Screen content gates S01, S02, S03, S05, S07.")
    ap.add_argument("--video")
    ap.add_argument("--dump", help="camera dump (docs/CAMERA_DUMP.md)")
    ap.add_argument("--log", help="render log with a TONE_MAPPING line")
    ap.add_argument("--cuts", help="comma separated frame indices of the first frame after each cut that must be seamless")
    ap.add_argument("--auto-cuts", action="store_true", help="when no cuts are declared, measure ffmpeg scene cuts and report them as INFO (editorial cuts are intended jumps)")
    ap.add_argument("--only", help="comma separated gate ids (default: all five)")
    ap.add_argument("--motion-min", type=float)
    ap.add_argument("--min-ball-px", type=float)
    ap.add_argument("-o", "--output")
    x = ap.parse_args(argv)
    th = Thresholds()
    if x.motion_min is not None:
        th.motion_min = x.motion_min
    if x.min_ball_px is not None:
        th.min_ball_px = x.min_ball_px
    try:
        doc = run(x.video, x.dump, x.log, [int(c) for c in x.cuts.split(",")] if x.cuts else None, x.auto_cuts,
                  x.only.split(",") if x.only else ALL_GATES, th)
    except ValueError as e:
        print(f"usage error: {e}", file=sys.stderr)
        return G.EXIT_USAGE
    except (OSError, RuntimeError) as e:
        print(f"io error: {e}", file=sys.stderr)
        return G.EXIT_IO
    if x.output:
        G.write(x.output, doc)
    else:
        print(G.dumps(doc))
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
