"""audio-sync: compare expected event frames with peak times in the mix WAV (independent second measurement).

Method A (envelope): optional zero-phase high-pass -> |hilbert| envelope -> 1 ms zero-phase smoothing;
  within +-window of the expected time: peak (argmax) and onset (first crossing of baseline + 20%).
Method B (cross-correlation): if the event's source sound (single effect WAV before mixing) is given, it is
  located in the mix by normalized cross-correlation; placement + the source's own peak offset = peak time.
Offset (frames) = (measured_t - expected_t) * fps. PASS: |peak offset| <= tolerance (default 1 frame).
"""
from __future__ import annotations

import argparse
import sys
from math import gcd
from pathlib import Path

from .pathscrub import safe_name

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .common import (RESULT_FAIL, RESULT_PASS, add_common_args, envelope, machine_record, read_input_json,
                     utf8_stdout, write_json)
from .config import guard as _config_guard

DEFAULT_WINDOW_FRAMES = 6.0    # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; search window around expected event frame)
DEFAULT_TOLERANCE_FRAMES = 1.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; single-frame A/V contact sync tolerance)
MIN_CORRELATION = 0.5          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; minimum cross-correlation to prefer Method B over envelope)
MIN_PROMINENCE_DB = 6.0        # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; minimum envelope peak prominence above baseline for reliable timing)
METHOD_DISAGREE_FRAMES = 0.5   # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; warning threshold when correlation and envelope methods disagree)


def read_wav(path) -> tuple[int, np.ndarray]:
    sr, x = wavfile.read(str(path))
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float64) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128.0
    else:
        x = x.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return sr, x


def highpass(x: np.ndarray, sr: int, cutoff: float | None) -> np.ndarray:
    if not cutoff:
        return x
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)  # zero phase: no time shift


def amplitude_envelope(x: np.ndarray, sr: int, smooth_ms: float = 1.0) -> np.ndarray:
    e = np.abs(signal.hilbert(x)) if len(x) < 2**24 else np.abs(x)
    n = max(1, int(sr * smooth_ms / 1000))
    if n > 1:
        k = np.ones(n) / n
        e = np.convolve(e, k, mode="same")  # symmetric kernel: zero phase
    return e


def read_events(path, fps: float) -> list[dict]:
    """[{name, frame | t, source?, measure?, tolerance_frames?}] or {"events": [...]}."""
    d = read_input_json(path)
    if isinstance(d, dict) and "events" in d:
        d = d["events"]
    if not isinstance(d, list):
        raise SystemExit("event list not found (a list or {'events': [...]})")
    out = []
    for i, o in enumerate(d):
        if "frame" in o:
            frame = float(o["frame"])
        elif "t" in o:
            frame = float(o["t"]) * fps
        else:
            raise SystemExit(f"event {i}: no frame/t field")
        out.append({"name": o.get("name") or o.get("type") or f"event{i}", "frame": frame,
                    "source": o.get("source") or o.get("wav"), "measure": o.get("measure", True),
                    "tolerance_frames": o.get("tolerance_frames")})
    return out


def envelope_method(e: np.ndarray, sr: int, t_exp: float, window_s: float) -> dict:
    i0 = max(0, int((t_exp - window_s) * sr))
    i1 = min(len(e), int((t_exp + window_s) * sr))
    if i1 <= i0:
        return {"error": "window outside the file"}
    seg = e[i0:i1]
    it = int(np.argmax(seg))
    peak = float(seg[it])
    # baseline: median of the 150 ms before the window (else the window's 10th percentile)
    j0 = max(0, i0 - int(0.15 * sr))
    base = float(np.median(e[j0:i0])) if i0 - j0 > 10 else float(np.percentile(seg, 10))
    thr = base + 0.2 * (peak - base)
    j = it
    while j > 0 and seg[j] > thr:
        j -= 1
    prominence_db = 20 * np.log10((peak + 1e-12) / (base + 1e-12))
    return {"peak_t": (i0 + it) / sr, "onset_t": (i0 + j) / sr, "prominence_db": round(float(prominence_db), 1)}


def correlation_method(x: np.ndarray, sr: int, source_path: str, t_exp: float, window_s: float,
                       cutoff: float | None, base_dir: Path) -> dict:
    p = Path(source_path)
    if not p.is_absolute():
        p = base_dir / p
    ksr, k = read_wav(p)
    if ksr != sr:
        g = gcd(ksr, sr)
        k = signal.resample_poly(k, sr // g, ksr // g)
    # the source's own peak offset from its UNFILTERED envelope (the peak belongs to the source;
    # the filter is only used for searching)
    k_peak = int(np.argmax(amplitude_envelope(k, sr)))
    k = highpass(k, sr, cutoff)
    # search region: the source peak must fall within +-window of the expected time
    start_min = int((t_exp - window_s) * sr) - k_peak
    start_max = int((t_exp + window_s) * sr) - k_peak
    i0 = max(0, start_min)
    i1 = min(len(x), start_max + len(k))
    seg = x[i0:i1]
    if len(seg) < len(k):
        return {"error": "source does not fit in the window"}
    c = signal.correlate(seg, k, mode="valid", method="fft")
    energy = np.sqrt(np.convolve(seg ** 2, np.ones(len(k)), mode="valid")) * np.sqrt(np.sum(k ** 2)) + 1e-12
    nc = c / energy
    j = int(np.argmax(nc))
    # sub-sample precision: parabolic peak
    off = 0.0
    if 0 < j < len(nc) - 1:
        a_, b_, c_ = nc[j - 1], nc[j], nc[j + 1]
        den = a_ - 2 * b_ + c_
        if den != 0:
            off = 0.5 * (a_ - c_) / den
    place = (i0 + j + off) / sr
    return {"peak_t": place + k_peak / sr, "placement_t": place, "correlation": round(float(nc[j]), 3),
            "source": safe_name(p), "source_peak_offset_ms": round(k_peak / sr * 1000, 2)}


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="audio-sync",
        description="Compares event frames (JSON) with peak times in the mix WAV. "
                    "Method A: envelope peak/onset; method B: cross-correlation if the source sound is given.")
    ap.add_argument("--mix", required=True, help="mix WAV")
    ap.add_argument("--events", required=True,
                    help="JSON: [{name, frame | t, source?: single effect WAV, measure?: bool, tolerance_frames?}] "
                         "or {events: [...]}")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--window-frames", type=float, default=DEFAULT_WINDOW_FRAMES, help="+- search window around the expected time")
    ap.add_argument("--tolerance-frames", type=float, default=DEFAULT_TOLERANCE_FRAMES)
    ap.add_argument("--highpass", type=float, default=0.0,
                    help="Hz; zero-phase high-pass to suppress crowd/ambience rumble (0 = off). NOTE: changes the "
                         "envelope peak definition (~0.2 frame in the synthetic test); correlation is unaffected")
    ap.add_argument("--offset-s", type=float, default=0.0, help="known offset of the mix relative to the video (s)")
    add_common_args(ap)
    a = ap.parse_args(argv)

    sr, x0 = read_wav(a.mix)
    x = highpass(x0, sr, a.highpass or None)
    e = amplitude_envelope(x, sr)
    events = read_events(a.events, a.fps)
    base_dir = Path(a.events).parent
    window = a.window_frames / a.fps
    results = []
    for o in events:
        if not o["measure"]:
            continue
        t_exp = o["frame"] / a.fps + a.offset_s
        tol = o["tolerance_frames"] if o["tolerance_frames"] is not None else a.tolerance_frames
        rec = {"name": o["name"], "expected_frame": o["frame"], "expected_t": round(t_exp, 5), "tolerance_frames": tol}
        A = envelope_method(e, sr, t_exp, window)
        if "error" not in A:
            A["peak_offset_frames"] = round((A["peak_t"] - t_exp) * a.fps, 3)
            A["onset_offset_frames"] = round((A["onset_t"] - t_exp) * a.fps, 3)
            A["peak_t"], A["onset_t"] = round(A["peak_t"], 5), round(A["onset_t"], 5)
        rec["envelope"] = A
        if o["source"]:
            B = correlation_method(x, sr, o["source"], t_exp, window, a.highpass or None, base_dir)
            if "error" not in B:
                B["peak_offset_frames"] = round((B["peak_t"] - t_exp) * a.fps, 3)
                B["peak_t"], B["placement_t"] = round(B["peak_t"], 5), round(B["placement_t"], 5)
            rec["correlation"] = B
        corr_ok = "correlation" in rec and "error" not in rec["correlation"]
        # decision: reliable correlation if available, else the envelope peak
        if corr_ok and rec["correlation"]["correlation"] >= MIN_CORRELATION:
            s, method = rec["correlation"]["peak_offset_frames"], "correlation"
        elif "error" not in A:
            s, method = A["peak_offset_frames"], "envelope"
        else:
            s, method = None, "none"
        rec["decision_method"] = method
        rec["offset_frames"] = s
        rec["passed"] = s is not None and abs(s) <= tol
        warnings = []
        if "error" not in A and A["prominence_db"] < MIN_PROMINENCE_DB:
            warnings.append("envelope peak is less than 6 dB above the baseline: unreliable")
        if corr_ok and "error" not in A:
            diff = abs(rec["correlation"]["peak_offset_frames"] - A["peak_offset_frames"])
            if diff > METHOD_DISAGREE_FRAMES:
                warnings.append(f"the two methods disagree by {diff:.2f} frames")
        if corr_ok and rec["correlation"]["correlation"] < MIN_CORRELATION:
            warnings.append("correlation < 0.5 (sound may be altered in the mix: time remap/pitch); envelope used")
        rec["warnings"] = warnings
        results.append(rec)
    passed = sum(1 for k in results if k["passed"])
    worst = max((abs(k["offset_frames"]) for k in results if k["offset_frames"] is not None), default=None)
    ok = bool(results) and passed == len(results)
    z = envelope("audio-sync", groups=a.group, result=RESULT_PASS if ok else RESULT_FAIL,
                 summary=f"{passed}/{len(results)} events within +-{a.tolerance_frames} frame(s); largest |offset| "
                         f"{worst if worst is None else round(worst, 2)} frames",
                 criterion=f"event peak time deviates at most +-{a.tolerance_frames} frame(s) from the contact frame",
                 machine=machine_record(a, 0.3),
                 data={"mix": safe_name(a.mix), "sample_rate_hz": sr, "duration_s": round(len(x0) / sr, 3), "fps": a.fps,
                       "highpass_hz": a.highpass, "window_frames": a.window_frames, "events": results})
    write_json(z, a.output)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
