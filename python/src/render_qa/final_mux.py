"""Final mux QA gates FM01-FM04 (gate-result/1).

  FM01  frame count matches contract       ffprobe video frame count vs expected frames
  FM02  A/V duration alignment             |audio_duration - video_duration| <= max_av_diff_frames / fps
  FM03  encoded loudness and true peak     ffmpeg ebur128 integrated LUFS and true peak dBTP
                                           (default target -14 LUFS is a platform convention, not EBU R128's -23)
  FM04  freeze and duplicate frames (info) ffmpeg freezedetect and mpdecimate (always INFO)

A gate that cannot be measured is NOTM, never PASS.

  python -m render_qa.final_mux video.mp4 [--expected-frames N | --segments N1,N2,...]
         [--max-av-diff-frames 1.0] [--target-lufs -14.0] [--lufs-tol 1.5]
         [--max-true-peak -1.0] [--freeze-info] [--only FM01,FM02,...] [-o result.json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

from . import gates as G
from .common import ffmpeg_path, ffprobe_path
from .pathscrub import scrub_text
from .config import guard as _config_guard

TOOL = "render_qa.final_mux"
TOOL_VERSION = "0.1.0"
LESSON = "#161"
DEFAULT_GATES = ("FM01", "FM02", "FM03")
ALL_GATES = ("FM01", "FM02", "FM03", "FM04")

DEFAULT_MAX_AV_DIFF_FRAMES = 1.0      # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default max A/V duration drift in video frames)
DEFAULT_TARGET_LUFS = -14.0           # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; common streaming-platform loudness convention, not EBU R128 whose broadcast target is -23 LUFS)
DEFAULT_LUFS_TOL = 1.5                # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default integrated loudness tolerance around target LUFS)
DEFAULT_MAX_TRUE_PEAK = -1.0          # threshold-source: M (EBU R128 / ITU-R BS.1770 true-peak ceiling -1.0 dBTP)
DEFAULT_FREEZE_NOISE_DB = -60.0       # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; ffmpeg freezedetect noise floor in dB for FM04)
DEFAULT_FREEZE_MIN_DURATION_S = 0.5   # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; ffmpeg freezedetect minimum freeze duration in seconds for FM04)


@dataclass(frozen=True)
class MediaInfo:
    video_frames: int | None
    video_fps: float | None
    video_duration_s: float | None
    audio_duration_s: float | None
    has_video: bool
    has_audio: bool


@dataclass(frozen=True)
class LoudnessInfo:
    integrated_lufs: float | None
    true_peak_dbtp: float | None


@dataclass(frozen=True)
class FreezeInfo:
    freeze_events: int
    freeze_total_s: float
    duplicate_frames: int


# ------------------------------------------------------------------ parsing helpers

_EBUR128_I_RE = re.compile(r"\bI:\s*([^\s]+)\s*LUFS\b")
_EBUR128_PEAK_RE = re.compile(r"\bPeak:\s*([^\s]+)\s*dB(?:FS|TP)\b")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([^\s]+)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([^\s]+)")
_MPDECIMATE_DROP_RE = re.compile(r"\bdrop\s+pts:\S+\s+pts_time:\S+\s+drop_count:")


def _parse_finite_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _parse_int(raw: object) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _parse_fps(raw: object) -> float | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text == "0/0":
        return None
    try:
        frac = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    val = float(frac)
    return val if math.isfinite(val) and val > 0 else None


def parse_segments(raw: str) -> int:
    """Sum comma-separated positive integers (e.g. '120,240,90' -> 450)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("segments must be a non-empty comma-separated list of positive integers")
    total = 0
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"empty segment in {raw!r}")
        try:
            n = int(token)
        except ValueError:
            raise ValueError(f"segment {token!r} is not an integer") from None
        if n <= 0:
            raise ValueError(f"segment {n} must be > 0")
        total += n
    return total


# ------------------------------------------------------------------ probing and measurement

def probe_media(video_path: Path) -> MediaInfo:
    """Probe video/audio stream metadata with a single ffprobe invocation."""
    cmd = [
        ffprobe_path(),
        "-v", "error",
        "-count_frames",
        "-show_entries", "format=duration:stream=codec_type,nb_read_frames,nb_frames,r_frame_rate,duration",
        "-of", "json",
        str(video_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    data = json.loads(r.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    fmt_dur = _parse_finite_float(fmt.get("duration"))

    has_video = False
    has_audio = False
    video_frames: int | None = None
    video_fps: float | None = None
    video_duration_s: float | None = None
    audio_duration_s: float | None = None

    for s in streams:
        ctype = s.get("codec_type")
        if ctype == "video" and not has_video:
            has_video = True
            video_frames = _parse_int(s.get("nb_read_frames"))
            if video_frames is None:
                video_frames = _parse_int(s.get("nb_frames"))
            video_fps = _parse_fps(s.get("r_frame_rate"))
            video_duration_s = _parse_finite_float(s.get("duration"))
            if video_duration_s is None:
                video_duration_s = fmt_dur
        elif ctype == "audio" and not has_audio:
            has_audio = True
            audio_duration_s = _parse_finite_float(s.get("duration"))

    return MediaInfo(
        video_frames=video_frames,
        video_fps=video_fps,
        video_duration_s=video_duration_s,
        audio_duration_s=audio_duration_s,
        has_video=has_video,
        has_audio=has_audio,
    )


def parse_ebur128(stderr: str) -> LoudnessInfo:
    """Extract integrated loudness (LUFS) and true peak (dBTP/dBFS) from the ebur128 Summary block."""
    idx = stderr.rfind("Summary:")
    if idx < 0:
        return LoudnessInfo(integrated_lufs=None, true_peak_dbtp=None)
    summary = stderr[idx:]
    m_i = _EBUR128_I_RE.search(summary)
    m_p = _EBUR128_PEAK_RE.search(summary)
    lufs = _parse_finite_float(m_i.group(1)) if m_i else None
    peak = _parse_finite_float(m_p.group(1)) if m_p else None
    return LoudnessInfo(integrated_lufs=lufs, true_peak_dbtp=peak)


def measure_loudness(video_path: Path) -> LoudnessInfo:
    """Measure integrated loudness and true peak via ffmpeg ebur128 filter."""
    cmd = [
        ffmpeg_path(),
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-af", "ebur128=peak=true",
        "-f", "null",
        "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if r.returncode != 0:
        raise RuntimeError(scrub_text(f"ffmpeg ebur128 failed (rc={r.returncode}): {r.stderr.strip()[-300:]}"))
    return parse_ebur128(r.stderr)


def parse_freezedetect(
    stderr: str,
    total_duration_s: float | None = None,
) -> tuple[int, float]:
    """Parse freeze event count and total freeze duration (s) from ffmpeg freezedetect stderr."""
    starts: list[float] = []
    for m in _FREEZE_START_RE.finditer(stderr):
        val = _parse_finite_float(m.group(1))
        if val is not None:
            starts.append(val)
    dur_count = 0
    total_s = 0.0
    for m in _FREEZE_DUR_RE.finditer(stderr):
        val = _parse_finite_float(m.group(1))
        if val is not None and val >= 0.0:
            dur_count += 1
            total_s += val
    if len(starts) > dur_count:
        tot = _parse_finite_float(total_duration_s)
        if tot is not None:
            total_s += max(0.0, tot - starts[-1])
    events = max(dur_count, len(starts))
    return events, round(total_s, 6)


def measure_freeze_dups(
    video_path: Path,
    noise_db: float = DEFAULT_FREEZE_NOISE_DB,
    min_duration_s: float = DEFAULT_FREEZE_MIN_DURATION_S,
    video_duration_s: float | None = None,
) -> FreezeInfo:
    """Measure freeze events/duration (freezedetect) and duplicate frames (mpdecimate)."""
    ff = ffmpeg_path()
    cmd_freeze = [
        ff,
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-i", str(video_path),
        "-map", "0:v:0",
        "-vf", f"freezedetect=n={noise_db}dB:d={min_duration_s}",
        "-an",
        "-f", "null",
        "-",
    ]
    r_freeze = subprocess.run(cmd_freeze, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if r_freeze.returncode != 0:
        raise RuntimeError(scrub_text(f"ffmpeg freezedetect failed (rc={r_freeze.returncode}): {r_freeze.stderr.strip()[-300:]}"))
    freeze_events, freeze_total_s = parse_freezedetect(r_freeze.stderr, total_duration_s=video_duration_s)

    cmd_dup = [
        ff,
        "-hide_banner",
        "-nostats",
        "-nostdin",
        "-loglevel", "debug",
        "-i", str(video_path),
        "-map", "0:v:0",
        "-vf", "mpdecimate=hi=1:lo=1:frac=1",
        "-an",
        "-f", "null",
        "-",
    ]
    r_dup = subprocess.run(cmd_dup, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if r_dup.returncode != 0:
        raise RuntimeError(scrub_text(f"ffmpeg mpdecimate failed (rc={r_dup.returncode}): {r_dup.stderr.strip()[-300:]}"))
    dup_frames = len(_MPDECIMATE_DROP_RE.findall(r_dup.stderr))

    return FreezeInfo(
        freeze_events=freeze_events,
        freeze_total_s=freeze_total_s,
        duplicate_frames=dup_frames,
    )


# ------------------------------------------------------------------ gates

def gate_fm01(info: MediaInfo, expected_frames: int | None) -> dict:
    """FM01: video frame count matches the expected frame contract."""
    name = "frame count matches contract"
    thr = f"== {expected_frames} frames" if expected_frames is not None else "== expected_frames"
    if expected_frames is None:
        return G.make_gate(
            "FM01",
            name,
            G.NOTM,
            info.video_frames,
            thr,
            LESSON,
            {"reason": "expected_frames not provided", "video_frames": info.video_frames},
        )
    if info.video_frames is None:
        return G.make_gate(
            "FM01",
            name,
            G.NOTM,
            None,
            thr,
            LESSON,
            {"reason": "video frame count unavailable", "expected_frames": expected_frames},
        )
    diff = info.video_frames - expected_frames
    status = G.PASS if info.video_frames == expected_frames else G.FAIL
    return G.make_gate(
        "FM01",
        name,
        status,
        info.video_frames,
        thr,
        LESSON,
        {"video_frames": info.video_frames, "expected_frames": expected_frames, "diff_frames": diff},
    )


def gate_fm02(info: MediaInfo, max_av_diff_frames: float = DEFAULT_MAX_AV_DIFF_FRAMES) -> dict:
    """FM02: audio and video stream durations align within max_av_diff_frames."""
    name = "A/V duration alignment"
    base_thr = f"|audio - video| <= {max_av_diff_frames:g} frames"
    v_dur = _parse_finite_float(info.video_duration_s)
    a_dur = _parse_finite_float(info.audio_duration_s)
    fps = _parse_finite_float(info.video_fps)

    if not info.has_video or not info.has_audio or v_dur is None or a_dur is None or fps is None or fps <= 0:
        if not info.has_video:
            reason = "no video stream"
        elif not info.has_audio:
            reason = "no audio stream"
        elif fps is None or fps <= 0:
            reason = "video fps unavailable"
        else:
            reason = "video or audio duration unavailable"
        return G.make_gate(
            "FM02",
            name,
            G.NOTM,
            None,
            base_thr,
            LESSON,
            {
                "reason": reason,
                "has_video": info.has_video,
                "has_audio": info.has_audio,
                "video_duration_s": v_dur,
                "audio_duration_s": a_dur,
                "video_fps": fps,
            },
        )

    diff_s = abs(a_dur - v_dur)
    tol_s = max_av_diff_frames / fps
    diff_frames = diff_s * fps
    status = G.PASS if diff_s <= tol_s else G.FAIL
    thr = f"|audio - video| <= {max_av_diff_frames:g} frames ({tol_s:.4f} s)"
    return G.make_gate(
        "FM02",
        name,
        status,
        round(diff_s, 6),
        thr,
        LESSON,
        {
            "video_duration_s": round(v_dur, 6),
            "audio_duration_s": round(a_dur, 6),
            "diff_s": round(diff_s, 6),
            "diff_frames": round(diff_frames, 4),
            "tolerance_s": round(tol_s, 6),
            "max_av_diff_frames": max_av_diff_frames,
            "video_fps": round(fps, 6),
        },
    )


def gate_fm03(
    loudness: LoudnessInfo,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    lufs_tol: float = DEFAULT_LUFS_TOL,
    max_true_peak: float = DEFAULT_MAX_TRUE_PEAK,
    measure_error: str | None = None,
) -> dict:
    """FM03: encoded audio integrated loudness and true peak meet target tolerances.

    ``measure_error`` is the ffmpeg failure text when the measurement itself failed; it is copied into the NOTM
    ``detail.error`` so the cause is visible in the result."""
    name = "encoded loudness and true peak"
    lo = target_lufs - lufs_tol
    hi = target_lufs + lufs_tol
    thr = f"I in [{lo:g}, {hi:g}] LUFS and true_peak <= {max_true_peak:g} dBTP"
    lufs = _parse_finite_float(loudness.integrated_lufs)
    peak = _parse_finite_float(loudness.true_peak_dbtp)
    if lufs is None or peak is None:
        detail: dict = {
            "reason": "loudness or true peak not measurable",
            "integrated_lufs": lufs,
            "true_peak_dbtp": peak,
        }
        if measure_error:
            detail["error"] = measure_error
        return G.make_gate("FM03", name, G.NOTM, None, thr, LESSON, detail)
    lufs_ok = abs(lufs - target_lufs) <= lufs_tol
    peak_ok = peak <= max_true_peak
    status = G.PASS if (lufs_ok and peak_ok) else G.FAIL
    return G.make_gate(
        "FM03",
        name,
        status,
        round(lufs, 3),
        thr,
        LESSON,
        {
            "integrated_lufs": round(lufs, 3),
            "true_peak_dbtp": round(peak, 3),
            "target_lufs": target_lufs,
            "lufs_tol": lufs_tol,
            "max_true_peak": max_true_peak,
            "lufs_ok": lufs_ok,
            "peak_ok": peak_ok,
        },
    )


def gate_fm04(freeze: FreezeInfo) -> dict:
    """FM04: informational freeze and duplicate frame summary (always INFO)."""
    name = "freeze and duplicate frames (info)"
    return G.make_gate(
        "FM04",
        name,
        G.INFO,
        freeze.freeze_events,
        "informational only",
        LESSON,
        {
            "freeze_events": freeze.freeze_events,
            "freeze_total_s": round(freeze.freeze_total_s, 4),
            "duplicate_frames": freeze.duplicate_frames,
        },
    )


# ------------------------------------------------------------------ driver

def _validate_run_args(
    expected_frames: int | None,
    max_av_diff_frames: float,
    target_lufs: float,
    lufs_tol: float,
    max_true_peak: float,
    freeze_info: bool,
    only: set[str] | None,
) -> set[str]:
    if expected_frames is not None:
        if isinstance(expected_frames, bool) or not isinstance(expected_frames, int) or expected_frames <= 0:
            raise ValueError("expected_frames must be a positive integer")
    if not math.isfinite(max_av_diff_frames) or max_av_diff_frames < 0:
        raise ValueError("max_av_diff_frames must be a non-negative finite number")
    if not math.isfinite(target_lufs):
        raise ValueError("target_lufs must be a finite number")
    if not math.isfinite(lufs_tol) or lufs_tol < 0:
        raise ValueError("lufs_tol must be a non-negative finite number")
    if not math.isfinite(max_true_peak):
        raise ValueError("max_true_peak must be a finite number")

    if only is None:
        selected = set(DEFAULT_GATES)
    else:
        selected = set(only)
        if not selected:
            raise ValueError("only must specify at least one gate id")
        unknown = selected - set(ALL_GATES)
        if unknown:
            raise ValueError(f"unknown gate ids: {sorted(unknown)}")
    if freeze_info:
        selected.add("FM04")
    return selected


def run(
    video_path: Path,
    *,
    expected_frames: int | None = None,
    max_av_diff_frames: float = DEFAULT_MAX_AV_DIFF_FRAMES,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    lufs_tol: float = DEFAULT_LUFS_TOL,
    max_true_peak: float = DEFAULT_MAX_TRUE_PEAK,
    freeze_info: bool = False,
    only: set[str] | None = None,
) -> dict:
    """Run selected final-mux QA gates and return a gate-result/1 document."""
    selected = _validate_run_args(
        expected_frames,
        max_av_diff_frames,
        target_lufs,
        lufs_tol,
        max_true_peak,
        freeze_info,
        only,
    )
    path = Path(video_path)
    inputs = {path.name: G.sha256_file(path)}
    info = probe_media(path)

    gate_list: list[dict] = []
    if "FM01" in selected:
        gate_list.append(gate_fm01(info, expected_frames))
    if "FM02" in selected:
        gate_list.append(gate_fm02(info, max_av_diff_frames))
    if "FM03" in selected:
        measure_error: str | None = None
        if info.has_audio:
            try:
                loudness = measure_loudness(path)
            except RuntimeError as e:
                loudness = LoudnessInfo(None, None)
                measure_error = scrub_text(str(e))
        else:
            loudness = LoudnessInfo(None, None)
            measure_error = "no audio stream"
        gate_list.append(gate_fm03(loudness, target_lufs, lufs_tol, max_true_peak, measure_error))
    if "FM04" in selected:
        if info.has_video:
            try:
                freeze = measure_freeze_dups(path, video_duration_s=info.video_duration_s)
            except RuntimeError as e:
                gate_list.append(
                    G.make_gate(
                        "FM04",
                        "freeze and duplicate frames (info)",
                        G.INFO,
                        None,
                        "informational only",
                        LESSON,
                        {"error": scrub_text(str(e))},
                    )
                )
            else:
                gate_list.append(gate_fm04(freeze))
        else:
            gate_list.append(gate_fm04(FreezeInfo(freeze_events=0, freeze_total_s=0.0, duplicate_frames=0)))

    gate_list.sort(key=lambda g: g["id"])
    return G.make_result(TOOL, TOOL_VERSION, gate_list, inputs)


def _parse_only(raw: str) -> set[str]:
    if not raw.strip():
        raise ValueError("--only must not be empty")
    out: set[str] = set()
    for part in raw.split(","):
        gid = part.strip()
        if not gid:
            raise ValueError(f"empty gate id in --only {raw!r}")
        out.add(gid)
    unknown = out - set(ALL_GATES)
    if unknown:
        raise ValueError(f"unknown gate ids: {sorted(unknown)}")
    return out


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="final-mux", description="Final mux QA gates FM01-FM04.")
    ap.add_argument("video", help="encoded video file to check")
    ap.add_argument("--expected-frames", type=int, default=None, help="expected total video frame count for FM01")
    ap.add_argument("--segments", type=str, default=None, help="comma-separated positive segment frame counts for FM01")
    ap.add_argument("--max-av-diff-frames", type=float, default=DEFAULT_MAX_AV_DIFF_FRAMES, help="FM02 max A/V duration diff in frames (default: 1.0)")
    ap.add_argument("--target-lufs", type=float, default=DEFAULT_TARGET_LUFS, help="FM03 target integrated loudness in LUFS (default: -14.0)")
    ap.add_argument("--lufs-tol", type=float, default=DEFAULT_LUFS_TOL, help="FM03 loudness tolerance in LUFS (default: 1.5)")
    ap.add_argument("--max-true-peak", type=float, default=DEFAULT_MAX_TRUE_PEAK, help="FM03 max true peak in dBTP (default: -1.0)")
    ap.add_argument("--freeze-info", action="store_true", help="include FM04 freeze and duplicate frame summary (INFO)")
    ap.add_argument("--only", type=str, default=None, help="comma-separated gate ids from FM01,FM02,FM03,FM04")
    ap.add_argument("-o", "--output", default=None, help="JSON output file (stdout if omitted)")
    x = ap.parse_args(argv)

    try:
        if x.expected_frames is not None and x.segments is not None:
            raise ValueError("--expected-frames and --segments cannot be used together")
        expected = parse_segments(x.segments) if x.segments is not None else x.expected_frames
        only = _parse_only(x.only) if x.only is not None else None
        doc = run(
            Path(x.video),
            expected_frames=expected,
            max_av_diff_frames=x.max_av_diff_frames,
            target_lufs=x.target_lufs,
            lufs_tol=x.lufs_tol,
            max_true_peak=x.max_true_peak,
            freeze_info=x.freeze_info,
            only=only,
        )
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"io error: {type(e).__name__}: {e}", file=sys.stderr)
        return G.EXIT_IO
    except ValueError as e:
        print(f"usage error: {e}", file=sys.stderr)
        return G.EXIT_USAGE
    except Exception as e:  # noqa: BLE001 - exit-code contract: internal errors are 4, never FAIL
        print(f"internal error: {type(e).__name__}: {e}", file=sys.stderr)
        return G.EXIT_INTERNAL

    if x.output:
        try:
            G.write(x.output, doc)
        except OSError as e:
            print(f"io error: {type(e).__name__}: {e}", file=sys.stderr)
            return G.EXIT_IO
    else:
        print(G.dumps(doc))
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
