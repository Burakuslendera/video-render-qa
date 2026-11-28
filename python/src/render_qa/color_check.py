"""color-check: read region/palette colors from video (or lossless PNG) frames and compare with expected hex
values using CIEDE2000.

Video decoding is explicit and correct: BT.709/BT.601 and tv/pc range from the tags;
flags=accurate_rnd+full_chroma_int. Without --region the palette mode is used: pixels close to each palette
color are found, the mask is eroded to drop edges, and the median color of the core is compared.
Palette colors come from --palette or from [color_check.palette] in render-qa.toml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import config
from .common import (IMAGE_EXTENSIONS, RESULT_FAIL, RESULT_PASS, VIDEO_EXTENSIONS, add_common_args, bt709_tv_yuv,
                     ciede2000, de2000_rgb, decode_filter, envelope, hex_rgb, image_sequence, machine_record,
                     read_image_rgb, read_video_frames, read_video_yuv420, rgb_hex, srgb_to_lab, utf8_stdout,
                     video_frame_count, video_info, write_json)

EXPECTED_TAGS = {"color_range": "tv", "color_space": "bt709", "color_transfer": "bt709",
                 "color_primaries": "bt709", "pix_fmt": "yuv420p"}


def parse_region(t: str) -> dict:
    """name:x,y,w,h=#HEX  (x,y top-left; w,h pixels)"""
    left, _, hx = t.partition("=")
    name, _, box = left.rpartition(":")
    x, y, w, h = (int(v) for v in box.split(","))
    return {"name": name or f"region_{x}_{y}", "box": [x, y, w, h], "expected": hx if hx.startswith("#") else "#" + hx}


def measure_palette(frame: np.ndarray, target_hex: str, radius_de: float, erode: int) -> dict:
    target = np.array(hex_rgb(target_hex), dtype=np.float64)
    # quick pre-filter (RGB distance), then the exact Lab dE00
    pre = np.abs(frame.astype(np.int16) - target.astype(np.int16)).max(axis=2) <= 40
    mask = np.zeros(frame.shape[:2], bool)
    if pre.any():
        lab_t = srgb_to_lab(target)
        de = ciede2000(srgb_to_lab(frame[pre].astype(np.float64)), lab_t[None, :])
        mask[pre] = de <= radius_de
    raw_count = int(mask.sum())
    core = ndimage.binary_erosion(mask, iterations=erode) if erode > 0 else mask
    used = core if core.sum() >= 20 else mask
    if used.sum() == 0:
        return {"found": False, "pixels": 0}
    px = frame[used].astype(np.float64)
    med = np.median(px, axis=0)
    ys, xs = np.nonzero(used)
    return {"found": True, "pixels": int(used.sum()), "mask_pixels": raw_count,
            "core_used": bool(core.sum() >= 20), "measured_rgb": [round(v, 1) for v in med],
            "measured_hex": rgb_hex(med), "_positions": (ys, xs),
            "de2000": round(float(de2000_rgb(med, target)), 3),
            "de2000_p95": round(float(np.percentile(de2000_rgb(px, target[None, :]), 95)), 3),
            "channel_diff_max": int(np.abs(np.round(med) - target).max())}


def measure_region(frame: np.ndarray, box, target_hex: str) -> dict:
    x, y, w, h = box
    px = frame[y:y + h, x:x + w].reshape(-1, 3).astype(np.float64)
    target = np.array(hex_rgb(target_hex), dtype=np.float64)
    mean = px.mean(axis=0)
    de = de2000_rgb(px, target[None, :])
    return {"measured_rgb": [round(v, 2) for v in mean], "measured_hex": rgb_hex(mean),
            "de2000": round(float(de2000_rgb(mean, target)), 3), "de2000_max": round(float(de.max()), 3),
            "channel_diff_max": int(np.abs(np.round(mean) - target).max()), "pixels": int(len(px))}


def yuv_values(yuv, ys, xs) -> dict:
    Y, U, V = yuv
    return {"Y": round(float(np.median(Y[ys, xs])), 1), "Cb": round(float(np.median(U[ys // 2, xs // 2])), 1),
            "Cr": round(float(np.median(V[ys // 2, xs // 2])), 1)}


def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="color-check",
        description="Reads region/palette colors in frames and reports the CIEDE2000 difference to the expected "
                    "hex. Video is decoded explicitly (BT.709 limited range unless tagged otherwise).")
    ap.add_argument("input", help="video (mp4...) | PNG directory | single PNG")
    ap.add_argument("--frames", default="last", help="comma-separated frame list or 'last' (default)")
    ap.add_argument("--region", action="append", default=[], help="name:x,y,w,h=#HEX (repeatable)")
    ap.add_argument("--palette", action="append", default=[],
                    help="name=#HEX palette target (repeatable; default: [color_check.palette] in render-qa.toml)")
    ap.add_argument("--threshold", type=float, default=1.0, help="PASS threshold dE00 (median/mean color)")
    ap.add_argument("--channel-threshold", type=int, default=1,
                    help="PASS also requires the largest channel difference (0-255) <= this. dE00 alone is loose "
                         "for light colors (two near-white colors such as #F0F0F0 vs #F2F2F2 differ by well under 1)")
    ap.add_argument("--radius", type=float, default=10.0, help="palette mode: dE00 radius around the target")
    ap.add_argument("--erode", type=int, default=2, help="palette mode: edge removal (pixels)")
    ap.add_argument("--matrix", default="auto", choices=["auto", "bt709", "bt601"])
    ap.add_argument("--range", dest="range_", default="auto", choices=["auto", "tv", "pc"])
    ap.add_argument("--default-decode-too", action="store_true",
                    help="also measure with ffmpeg's default (unfiltered) decode, for comparison")
    ap.add_argument("--no-tag-check", action="store_true", help="do not require bt709/tv/yuv420p tags on video")
    add_common_args(ap)
    a = ap.parse_args(argv)

    p = Path(a.input)
    targets = config.palette()
    if a.palette:
        targets = {}
        for t in a.palette:
            name, _, hx = t.partition("=")
            targets[name] = hx
    regions = [parse_region(t) for t in a.region]
    if not regions and not targets:
        ap.error("nothing to check: give --region, --palette, or [color_check.palette] in render-qa.toml")

    meta = {"input": str(p)}
    frames: dict[int, np.ndarray] = {}
    yuvs = {}
    default_dec = {}
    if p.suffix.lower() in VIDEO_EXTENSIONS:
        info = video_info(p)
        n = video_frame_count(p)
        wanted = [n - 1] if a.frames == "last" else [int(x) for x in a.frames.split(",")]
        flt, dec = decode_filter(info, a.matrix, a.range_)
        meta |= {"kind": "video", "tags": {k: info.get(k) for k in
                                            ("pix_fmt", "color_range", "color_space", "color_transfer",
                                             "color_primaries", "profile")},
                 "decode": dec, "frame_count": n}
        frames = read_video_frames(p, wanted, flt)
        yuvs = read_video_yuv420(p, wanted)
        if a.default_decode_too:
            default_dec = read_video_frames(p, wanted, None)
    elif p.is_dir():
        seq = dict(image_sequence(p))
        wanted = [max(seq)] if a.frames == "last" else [int(x) for x in a.frames.split(",")]
        frames = {k: read_image_rgb(seq[k]) for k in wanted}
        meta["kind"] = "png_sequence (lossless)"
    elif p.suffix.lower() in IMAGE_EXTENSIONS:
        frames = {0: read_image_rgb(p)}
        meta["kind"] = "png (lossless)"
    else:
        raise SystemExit("unrecognized input")

    measurements = []
    for k, frame in frames.items():
        for b in regions:
            r = measure_region(frame, b["box"], b["expected"])
            r |= {"frame": k, "name": b["name"], "mode": "region", "box": b["box"], "expected": b["expected"]}
            if k in yuvs:
                x, y, w, h = b["box"]
                ys, xs = np.mgrid[y:y + h, x:x + w]
                r["yuv"] = yuv_values(yuvs[k], ys.ravel(), xs.ravel())
                r["yuv_ideal_bt709_tv"] = [round(v, 1) for v in bt709_tv_yuv(hex_rgb(b["expected"]))]
            if k in default_dec:
                r["default_decode"] = measure_region(default_dec[k], b["box"], b["expected"])
            r["passed"] = r["de2000"] <= a.threshold and r["channel_diff_max"] <= a.channel_threshold
            measurements.append(r)
        if not regions:
            for name, hx in targets.items():
                r = measure_palette(frame, hx, a.radius, a.erode)
                pos = r.pop("_positions", None)
                r |= {"frame": k, "name": name, "mode": "palette", "expected": hx}
                if r["found"] and k in yuvs:
                    r["yuv"] = yuv_values(yuvs[k], *pos)
                    r["yuv_ideal_bt709_tv"] = [round(v, 1) for v in bt709_tv_yuv(hex_rgb(hx))]
                if r["found"] and k in default_dec:
                    v = measure_palette(default_dec[k], hx, a.radius, a.erode)
                    v.pop("_positions", None)
                    r["default_decode"] = {kk: v.get(kk) for kk in ("measured_hex", "measured_rgb", "de2000")}
                r["passed"] = bool(r["found"] and r["de2000"] <= a.threshold
                                   and r["channel_diff_max"] <= a.channel_threshold)
                measurements.append(r)
    found = [o for o in measurements if o.get("found", True)]
    passed = [o for o in found if o["passed"]]
    result = RESULT_PASS if found and len(passed) == len(found) else RESULT_FAIL
    tag_note = ""
    if meta.get("kind") == "video":
        t = meta["tags"]
        mismatch = {k: t.get(k) for k, v in EXPECTED_TAGS.items() if t.get(k) != v}
        meta["tag_check"] = {"enabled": not a.no_tag_check, "matches": not mismatch, "mismatch": mismatch}
        if mismatch and not a.no_tag_check:
            result = RESULT_FAIL
            tag_note = (f" | tags/format outside the recipe: {mismatch} (players will guess; decoded as "
                        f"{meta['decode']['matrix']}/{meta['decode']['range']})")
    parts = [f"{o['name']}@{o['frame']} {o.get('measured_hex', '-')} dE {o.get('de2000', '-')} "
             f"dch {o.get('channel_diff_max', '-')}" for o in measurements]
    z = envelope("color-check", groups=a.group, result=result,
                 summary=f"{len(passed)}/{len(found)} colors dE00<={a.threshold} and dch<={a.channel_threshold}: "
                         + "; ".join(parts) + tag_note,
                 criterion=f"decoded color vs expected hex: CIEDE2000 <= {a.threshold} and channel difference <= "
                           f"{a.channel_threshold}; video: bt709/tv/yuv420p tags",
                 machine=machine_record(a, 0.3),
                 data=meta | {"threshold": a.threshold, "channel_threshold": a.channel_threshold,
                              "measurements": measurements})
    write_json(z, a.output)
    return 0 if result == RESULT_PASS else 1


if __name__ == "__main__":
    sys.exit(main())
