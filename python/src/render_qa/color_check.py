"""color-check: read region/palette colors from video (or lossless PNG) frames and compare with expected hex
values using CIEDE2000.

Video decoding is explicit and correct: BT.709/BT.601 and tv/pc range from the tags;
flags=accurate_rnd+full_chroma_int. Without --region the palette mode is used: pixels close to each palette
color are found, the mask is eroded to drop edges, and the median color of the core is compared.
Palette colors come from --palette or from [color_check.palette] in render-qa.toml.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import config
from .pathscrub import safe_name
from .common import (IMAGE_EXTENSIONS, RESULT_FAIL, RESULT_PASS, VIDEO_EXTENSIONS, add_common_args, bt709_tv_yuv,
                     ciede2000, de2000_rgb, decode_filter, envelope, ffmpeg_path, hex_rgb, image_sequence, machine_record,
                     read_image_rgb, read_video_frames, read_video_yuv420, rgb_hex, srgb_to_lab, utf8_stdout,
                     video_frame_count, video_info, write_json)
from .config import guard as _config_guard

EXPECTED_TAGS = {"color_range": "tv", "color_space": "bt709", "color_transfer": "bt709",
                 "color_primaries": "bt709", "pix_fmt": "yuv420p"}


# BT.709 / BT.601 luma weights (Kr, Kb) for the reachable-code model
_MATRIX_K = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114)}
AUTO = "auto"
# Default encode chain of the target pipeline: only the swscale conversion matters for flat patches.
DEFAULT_ENCODE_FILTER = "scale=out_color_matrix=bt709:out_range=tv"
_REACH_RADIUS = 4  # threshold-source: M (8-bit YCbCr floor search radius +-4 codes around ideal code)
_PATCH = 16        # threshold-source: M (realized-chain flat patch size in px; center 8x8 read after 4:2:0)
DEFAULT_DE_THRESHOLD = 1.0    # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default CIEDE2000 median/mean color tolerance)
DEFAULT_PALETTE_RADIUS = 10.0  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default palette mode dE00 pre-selection radius)
DEFAULT_ERODE_PX = 2          # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; default palette core edge erosion in pixels)


def _ideal_yuv(rgb, matrix: str, range_: str) -> np.ndarray:
    """Unrounded 8-bit Y'CbCr for a full-range gamma-encoded RGB triple."""
    kr, kb = _MATRIX_K[matrix]
    r, g, b = (float(v) / 255.0 for v in rgb)
    y = kr * r + (1 - kr - kb) * g + kb * b
    cb, cr = (b - y) / (2 * (1 - kb)), (r - y) / (2 * (1 - kr))
    if range_ == "tv":
        return np.array([16 + 219 * y, 128 + 224 * cb, 128 + 224 * cr])
    return np.array([255 * y, 128 + 255 * cb, 128 + 255 * cr])


def _model_decode(codes: np.ndarray, matrix: str, range_: str) -> np.ndarray:
    """Float YUV -> RGB with rounding and clipping. Single codes can differ by 1 from ffmpeg's decode (the
    checker's filter); the floor taken over all candidates matches it (tests/test_color_check.py)."""
    kr, kb = _MATRIX_K[matrix]
    c = codes.astype(np.float64)
    if range_ == "tv":
        y, cb, cr = (c[:, 0] - 16) / 219, (c[:, 1] - 128) / 224, (c[:, 2] - 128) / 224
    else:
        y, cb, cr = c[:, 0] / 255, (c[:, 1] - 128) / 255, (c[:, 2] - 128) / 255
    r, b = y + 2 * (1 - kr) * cr, y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return np.clip(np.round(np.stack([r, g, b], axis=1) * 255.0), 0, 255)


def best_reachable_dch(rgb, matrix: str = "bt709", range_: str = "tv") -> dict:
    """The floor: smallest max-channel difference (0-255) that ANY 8-bit Y'CbCr code triple decodes to for this
    target. Exhaustive search over +-_REACH_RADIUS codes around the ideal code, float model, no ffmpeg.
    On a flat area every 2x2 block has the same chroma, so 4:2:0 subsampling does not shrink the set; edges and
    text only add error on top of this floor."""
    target = np.array([int(v) for v in rgb], dtype=np.float64)
    center = np.round(_ideal_yuv(rgb, matrix, range_)).astype(int)
    span = np.arange(-_REACH_RADIUS, _REACH_RADIUS + 1)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), axis=-1).reshape(-1, 3) + center
    grid = np.clip(grid, 0, 255)
    diff = np.abs(_model_decode(grid, matrix, range_) - target).max(axis=1)
    i = int(np.argmin(diff))
    return {"best_dch": int(diff[i]), "best_yuv": [int(v) for v in grid[i]],
            "ideal_yuv": [round(float(v), 2) for v in _ideal_yuv(rgb, matrix, range_)],
            "reachable_codes": int((diff == diff[i]).sum())}


def realized_dch(targets: list[str], matrix: str, range_: str, encode_filter: str) -> dict[str, dict]:
    """What the encode chain actually delivers: each target colour as a flat patch goes through
    `encode_filter` -> yuv420p (lossless, so identical to qp0) -> the checker's decode filter. One ffmpeg call
    each way for all targets. Returns {hex: {"dch", "rgb"}} measured on the centre of each patch."""
    uniq = list(dict.fromkeys(targets))
    cols = min(len(uniq), 16)
    rows = -(-len(uniq) // cols)
    w, h = cols * _PATCH, rows * _PATCH
    img = np.zeros((h, w, 3), np.uint8)
    for i, hx in enumerate(uniq):
        r, k = divmod(i, cols)
        img[r * _PATCH:(r + 1) * _PATCH, k * _PATCH:(k + 1) * _PATCH] = hex_rgb(hx)
    size = f"{w}x{h}"
    try:
        enc = subprocess.run([ffmpeg_path(), "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                              size, "-i", "-", "-vf", f"{encode_filter},format=yuv420p", "-f", "rawvideo",
                              "-pix_fmt", "yuv420p", "-"], input=img.tobytes(), capture_output=True,
                             check=True).stdout
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise SystemExit(f"color-check: ffmpeg rejected the encode filter {encode_filter!r}: " + " / ".join(detail))
    flt, _ = decode_filter({"pix_fmt": "yuv420p"}, matrix, range_)
    dec = subprocess.run([ffmpeg_path(), "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                          size, "-i", "-", "-vf", flt, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc, capture_output=True, check=True).stdout
    out = np.frombuffer(dec, np.uint8).reshape(h, w, 3).astype(np.float64)
    res = {}
    for i, hx in enumerate(uniq):
        r, k = divmod(i, cols)
        c = out[r * _PATCH + 4:(r + 1) * _PATCH - 4, k * _PATCH + 4:(k + 1) * _PATCH - 4].reshape(-1, 3)
        med = np.median(c, axis=0)
        res[hx] = {"dch": int(np.abs(med - np.array(hex_rgb(hx))).max()), "rgb": [int(v) for v in med]}
    return res


MISMATCH_MARGIN = 2  # threshold-source: M (max codes realized encode chain may exceed theoretical 8-bit floor before mismatch)


def encode_decode_conflict(encode_filter: str, decode: dict) -> str | None:
    """Reason when the encode filter's explicit matrix/range contradicts the decode settings, else None."""
    m = re.search(r"out_color_matrix=(\w+)", encode_filter)
    if m and m.group(1).lower() not in (decode["matrix"], {"bt601": "smpte170m"}.get(decode["matrix"], "")):
        return f"out_color_matrix={m.group(1)} vs decode {decode['matrix']}"
    r = re.search(r"out_range=(\w+)", encode_filter)
    if r:
        enc_range = {"limited": "tv", "mpeg": "tv", "full": "pc", "jpeg": "pc"}.get(r.group(1).lower(), r.group(1).lower())
        if enc_range != decode["range"]:
            return f"out_range={r.group(1)} vs decode {decode['range']}"
    return None


def channel_limit(arg, target_hex: str, decode: dict | None, realized: dict | None,
                  encode_filter: str = DEFAULT_ENCODE_FILTER) -> tuple[int, dict]:
    """Channel-difference limit for one target. arg is an int (explicit, the old behavior) or 'auto'.

    auto, video: limit = max(1, realized), where realized is the error the encode chain itself produces for a
    flat patch of this colour. The floor (best any code can do) is reported next to it; when realized > floor
    the chain loses codes to rounding and the info says so (`encoder_rounding_loss`). When the encode filter
    contradicts the decode settings (matrix/range) or realized is more than MISMATCH_MARGIN above the floor, the
    probe measures the mismatch, not the encoder: limit 1 and `encode_decode_mismatch`. Lossless PNG: 1."""
    if arg != AUTO:
        return int(arg), {"mode": "explicit"}
    if decode is None:
        return 1, {"mode": AUTO, "source": "lossless", "floor": 0}
    floor = best_reachable_dch(hex_rgb(target_hex), decode["matrix"], decode["range"])
    info = {"mode": AUTO, "source": "encode_chain", "floor": floor["best_dch"], "floor_yuv": floor["best_yuv"],
            "ideal_yuv": floor["ideal_yuv"]}
    if realized is None:  # chain not modelled (not 8-bit yuv420p): stay strict
        return 1, info | {"source": "not_modelled"}
    info |= {"realized": realized["dch"], "realized_rgb": realized["rgb"]}
    conflict = encode_decode_conflict(encode_filter, decode)
    if conflict is None and realized["dch"] > floor["best_dch"] + MISMATCH_MARGIN:
        conflict = f"realized dch {realized['dch']} is more than {MISMATCH_MARGIN} above the floor {floor['best_dch']}"
    if conflict:
        return 1, info | {"encode_decode_mismatch": conflict, "encoder_rounding_loss": False}
    info["encoder_rounding_loss"] = realized["dch"] > floor["best_dch"]
    return max(1, realized["dch"]), info


def _channel_arg(v: str):
    if v.strip().lower() == AUTO:
        return AUTO
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError("expected 'auto' or a non-negative integer") from None
    if n < 0:
        raise argparse.ArgumentTypeError("expected 'auto' or a non-negative integer")
    return n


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


@_config_guard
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
    ap.add_argument("--threshold", type=float, default=DEFAULT_DE_THRESHOLD, help="PASS threshold dE00 (median/mean color)")
    ap.add_argument("--channel-threshold", type=_channel_arg, default=AUTO,
                    help="PASS also requires the largest channel difference (0-255) <= this. dE00 alone is loose "
                         "for light colors (two near-white colors such as #F0F0F0 vs #F2F2F2 differ by well under 1). "
                         "'auto' (default): video - per target, what the encode chain itself delivers for a flat "
                         "patch of that color (--encode-filter), at least 1; a visible encoder_rounding_loss note is "
                         "added when that is above the best any 8-bit code could do. Lossless PNG - 1. An integer "
                         "is a fixed limit (the old default was 1)")
    ap.add_argument("--encode-filter", default=None,
                    help="ffmpeg filter that converts RGB to the delivered YUV in your encode chain (used by "
                         "--channel-threshold auto). If not given: $RENDER_QA_COLOR_ENCODE_FILTER, then "
                         "[color_check] encode_filter in render-qa.toml, else '" + DEFAULT_ENCODE_FILTER + "'")
    ap.add_argument("--radius", type=float, default=DEFAULT_PALETTE_RADIUS, help="palette mode: dE00 radius around the target")
    ap.add_argument("--erode", type=int, default=DEFAULT_ERODE_PX, help="palette mode: edge removal (pixels)")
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

    meta = {"input": safe_name(p)}   # the name only: a stored result never carries the folder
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
    decode_meta = meta.get("decode")
    limits: dict[str, tuple[int, dict]] = {}
    encode_filter = a.encode_filter or config.get("color_check", "encode_filter", "RENDER_QA_COLOR_ENCODE_FILTER",
                                                  DEFAULT_ENCODE_FILTER)
    realized_map: dict[str, dict] = {}
    notes: list[str] = []
    if a.channel_threshold == AUTO and decode_meta:
        if meta["tags"].get("pix_fmt") == "yuv420p":
            wanted_hex = [b["expected"] for b in regions] if regions else list(targets.values())
            if wanted_hex:
                realized_map = realized_dch(wanted_hex, decode_meta["matrix"], decode_meta["range"], encode_filter)
        else:
            notes.append(f"channel limit 1: pix_fmt {meta['tags'].get('pix_fmt')} is not modelled by the encode probe")

    def limit_for(hx: str):
        if hx not in limits:
            limits[hx] = channel_limit(a.channel_threshold, hx, decode_meta, realized_map.get(hx), encode_filter)
        return limits[hx]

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
            lim, reach = limit_for(b["expected"])
            r |= {"channel_limit": lim, "reachable": reach}
            r["passed"] = r["de2000"] <= a.threshold and r["channel_diff_max"] <= lim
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
                lim, reach = limit_for(hx)
                r |= {"channel_limit": lim, "reachable": reach}
                r["passed"] = bool(r["found"] and r["de2000"] <= a.threshold and r["channel_diff_max"] <= lim)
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
             f"dch {o.get('channel_diff_max', '-')}/{o.get('channel_limit', '-')}" for o in measurements]
    limit_txt = ("max(1, realized dch of the encode chain)" if a.channel_threshold == AUTO
                 else str(a.channel_threshold))
    for hx, (lim, reach) in limits.items():
        if reach.get("encode_decode_mismatch"):
            notes.append(f"encode_decode_mismatch {hx}: {reach['encode_decode_mismatch']}; encode filter and decode "
                         f"settings disagree, so limit stays 1 (fix --encode-filter or --matrix/--range)")
        elif reach.get("encoder_rounding_loss"):
            notes.append(f"encoder_rounding_loss {hx}: encode chain delivers dch {reach['realized']} but the best "
                         f"any 8-bit code reaches is {reach['floor']} (try flags=accurate_rnd+full_chroma_int "
                         f"in the scale filter)")
    note_txt = (" | " + "; ".join(notes)) if notes else ""
    z = envelope("color-check", groups=a.group, result=result,
                 summary=f"{len(passed)}/{len(found)} colors dE00<={a.threshold} and dch<=limit ({limit_txt}): "
                         + "; ".join(parts) + tag_note + note_txt,
                 criterion=f"decoded color vs expected hex: CIEDE2000 <= {a.threshold} and channel difference <= "
                           f"{limit_txt}; video: bt709/tv/yuv420p tags",
                 machine=machine_record(a, 0.3),
                 data=meta | {"threshold": a.threshold, "channel_threshold": a.channel_threshold,
                              "encode_filter": encode_filter if a.channel_threshold == AUTO else None,
                              "notes": notes, "measurements": measurements})
    write_json(z, a.output)
    return 0 if result == RESULT_PASS else 1


if __name__ == "__main__":
    sys.exit(main())
