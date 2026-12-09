"""cut-jump: color and position jump between two sources at a cut point.

Color: dE00 of the mean colors + per-pixel dE00 (mean, p95, share above JND 2.3).
Position: phase correlation between edge maps (L* Sobel magnitude) gives a sub-pixel shift (dx, dy);
          plus edge agreement (chamfer): mean distance from A's edge pixels to B's nearest edge (and back).
Source forms: file.png | dir@last | dir@first | dir@N | video.mp4@N | video.mp4@last
"""
from __future__ import annotations

import argparse
import sys
from .pathscrub import safe_name

import numpy as np
from scipy import ndimage

from .common import (RESULT_FAIL, RESULT_PASS, add_common_args, ciede2000, envelope, machine_record, read_source,
                     rgb_hex, srgb_to_lab, utf8_stdout, write_json)
from .config import guard as _config_guard

DEFAULT_COLOR_THRESHOLD = 2.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default mean per-pixel dE00 cut-jump limit)
DEFAULT_SHIFT_THRESHOLD = 1.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default edge-shift cut-jump limit in px)
MIN_PHASE_SHARPNESS = 5.0      # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; minimum phase-correlation peak sharpness for reliable shift)
JND_DE2000 = 2.3               # threshold-source: M (CIE 2000 standard just-noticeable difference threshold)


def edge_map(lab_L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = ndimage.sobel(lab_L, axis=1)
    gy = ndimage.sobel(lab_L, axis=0)
    mag = np.hypot(gx, gy)
    thr = max(8.0, 0.15 * float(np.percentile(mag, 99.9)))  # in L* units
    return mag, mag > thr


def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Shift (dx, dy) of b relative to a: b(x) ~ a(x - d). Also returns the peak sharpness."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A = np.fft.rfft2((a - a.mean()) * win)
    B = np.fft.rfft2((b - b.mean()) * win)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-12
    r = np.fft.irfft2(R, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)

    def sub(c, axis, n):
        i0, i2 = (c - 1) % n, (c + 1) % n
        if axis == 0:
            y0, y1, y2 = r[i0, ix], r[c, ix], r[i2, ix]
        else:
            y0, y1, y2 = r[iy, i0], r[iy, c], r[iy, i2]
        p = y0 - 2 * y1 + y2
        return 0.0 if p == 0 else 0.5 * (y0 - y2) / p

    dy = iy + sub(iy, 0, h)
    dx = ix + sub(ix, 1, w)
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    sharpness = float(r.max() / (np.abs(r).mean() + 1e-12))
    return float(dx), float(dy), sharpness


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="cut-jump",
        description="Color and position jump at a cut (A = last frame before the cut, B = first frame after).")
    ap.add_argument("a", help="source A (e.g. frames_dir@last)")
    ap.add_argument("b", help="source B (e.g. other_frames_dir@first)")
    ap.add_argument("--color-threshold", type=float, default=DEFAULT_COLOR_THRESHOLD, help="PASS: mean per-pixel dE00 <= this")
    ap.add_argument("--shift-threshold", type=float, default=DEFAULT_SHIFT_THRESHOLD, help="PASS: |shift| (px) <= this")
    ap.add_argument("--scale", type=int, default=2,
                    help="downscale for edge/shift computation (speed); the shift is reported at full resolution")
    ap.add_argument("--diff-png", help="write the dE00 difference map as PNG")
    add_common_args(ap)
    x = ap.parse_args(argv)

    A, ma = read_source(x.a)
    B, mb = read_source(x.b)
    if A.shape != B.shape:
        raise SystemExit(f"sizes differ: {A.shape} / {B.shape}")
    La, Lb = srgb_to_lab(A), srgb_to_lab(B)
    de = ciede2000(La, Lb)
    mean_a, mean_b = A.reshape(-1, 3).mean(0), B.reshape(-1, 3).mean(0)
    de_mean_color = float(ciede2000(srgb_to_lab(mean_a), srgb_to_lab(mean_b)))

    s = max(1, x.scale)
    if s > 1:
        h, w = (A.shape[0] // s) * s, (A.shape[1] // s) * s
        la = La[:h, :w, 0].reshape(h // s, s, w // s, s).mean((1, 3))
        lb = Lb[:h, :w, 0].reshape(h // s, s, w // s, s).mean((1, 3))
    else:
        la, lb = La[..., 0], Lb[..., 0]
    mag_a, ka = edge_map(la)
    mag_b, kb = edge_map(lb)
    dx, dy, sharp = phase_correlation(mag_a, mag_b)
    chamfer = {}
    if ka.any() and kb.any():
        da = ndimage.distance_transform_edt(~kb)
        db = ndimage.distance_transform_edt(~ka)
        chamfer = {"a_to_b_px": round(float(da[ka].mean()) * s, 3), "b_to_a_px": round(float(db[kb].mean()) * s, 3),
                   "a_to_b_p95_px": round(float(np.percentile(da[ka], 95)) * s, 3)}
    no_edges = not ka.any() and not kb.any()
    shift = float(np.hypot(dx, dy)) * s
    shift_reliable = not (no_edges or sharp < MIN_PHASE_SHARPNESS)
    if x.diff_png:
        from PIL import Image
        g = np.clip(de * 255 / 10.0, 0, 255).astype(np.uint8)  # 10 dE = white
        Image.fromarray(g).save(x.diff_png)
    color_ok = float(de.mean()) <= x.color_threshold
    shift_ok = (shift <= x.shift_threshold) if shift_reliable else True
    result = RESULT_PASS if color_ok and shift_ok else RESULT_FAIL
    data = {
        "a": {**ma, "path": safe_name(ma["path"])}, "b": {**mb, "path": safe_name(mb["path"])},
        "size": [A.shape[1], A.shape[0]],
        "color": {"mean_rgb_a": [round(v, 2) for v in mean_a], "mean_rgb_b": [round(v, 2) for v in mean_b],
                  "mean_hex_a": rgb_hex(mean_a), "mean_hex_b": rgb_hex(mean_b),
                  "mean_color_de2000": round(de_mean_color, 3),
                  "pixel_de2000_mean": round(float(de.mean()), 3),
                  "pixel_de2000_p95": round(float(np.percentile(de, 95)), 3),
                  "pixel_de2000_max": round(float(de.max()), 3),
                  "above_jnd_ratio": round(float((de > JND_DE2000).mean()), 5)},
        "position": {"shift_dx_px": round(dx * s, 3), "shift_dy_px": round(dy * s, 3), "shift_px": round(shift, 3),
                     "phase_peak_sharpness": round(sharp, 1), "shift_reliable": shift_reliable,
                     "edge_pixels_a": int(ka.sum()), "edge_pixels_b": int(kb.sum()), "chamfer": chamfer,
                     "scale": s},
        "thresholds": {"color_mean_de": x.color_threshold, "shift_px": x.shift_threshold},
    }
    z = envelope("cut-jump", groups=x.group, result=result,
                 summary=(f"dE00 mean {data['color']['pixel_de2000_mean']} (p95 {data['color']['pixel_de2000_p95']}, "
                          f"mean color {data['color']['mean_color_de2000']}); shift ({data['position']['shift_dx_px']}, "
                          f"{data['position']['shift_dy_px']}) px" + ("" if shift_reliable else " [shift unreliable]")
                          + (f"; chamfer {chamfer.get('a_to_b_px')}/{chamfer.get('b_to_a_px')} px" if chamfer else "")),
                 criterion=f"mean per-pixel dE00 <= {x.color_threshold} and edge shift <= {x.shift_threshold} px",
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if result == RESULT_PASS else 1


if __name__ == "__main__":
    sys.exit(main())
