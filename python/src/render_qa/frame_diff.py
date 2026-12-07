"""frame-diff: pixel difference between two frames or two frame sequences (PSNR, max difference, heatmap).

Diagnostic tool, and the first block of golden-frame regression. Inputs:

- single frames: `file.png`, `dir@N`, `video.mp4@N`, `@first`, `@last` (same forms as cut-jump);
- sequences: two videos or two image directories without `@`, compared frame i against frame i.

Per frame pair: PSNR (dB, over all RGB samples against 255), the largest absolute channel difference, the
number of differing pixels and their bounding box. PSNR of identical frames is infinite and is written as null
with `identical: true`. A sequence reports the counts, the list of differing frames and the worst frame (largest
max difference, ties by lowest PSNR); `--heatmap FILE` writes a PNG for the single pair or the worst frame:
black = equal, then red, yellow and white as the largest channel difference approaches `--heatmap-scale`.

Blind spots: both sides are decoded to 8-bit RGB (a video through its tagged matrix and range), so a
difference below one 8-bit step is invisible; a sequence of different length is a FAIL, never a prefix match;
frames are paired by position, not by file number
(the file numbers are recorded; an image directory with a gap or mixed naming is refused).

Exit code: 0 = PASS (max channel difference <= --max-diff, default 0, and PSNR >= --min-psnr if given), 1 = FAIL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import (VIDEO_EXTENSIONS, RESULT_FAIL, RESULT_PASS, add_common_args, envelope, ffmpeg_version, machine_record, read_source,
                     utf8_stdout, write_json)
from .config import guard as _config_guard
from .frame_stream import rgb_frames, source_kind


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference numbers of two equally sized 8-bit RGB (or grey) frames."""
    if a.shape != b.shape:
        raise ValueError(f"sizes differ: {a.shape} / {b.shape}")
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mx = int(d.max())
    chan = d.max(axis=2) if d.ndim == 3 else d
    ys, xs = np.nonzero(chan)
    mse = float((d.astype(np.float64) ** 2).mean())
    out = {
        "identical": mx == 0,
        "psnr_db": None if mse == 0 else round(float(10 * np.log10(255.0 ** 2 / mse)), 3),
        "max_diff": mx,
        "mean_abs_diff": round(float(d.mean()), 5),
        "differing_pixels": int(len(ys)),
        "differing_fraction": round(float(len(ys) / chan.size), 6),
        "bbox_px": None if not len(ys) else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
    }
    return out


def heatmap(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """RGB heat image of the largest channel difference: black -> red -> yellow -> white at `scale` and above."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    chan = d.max(axis=2) if d.ndim == 3 else d
    v = np.clip(chan.astype(np.float32) / max(scale, 1e-6), 0, 1)
    r = np.clip(3 * v, 0, 1)
    g = np.clip(3 * v - 1, 0, 1)
    bl = np.clip(3 * v - 2, 0, 1)
    return (np.stack([r, g, bl], axis=-1) * 255 + 0.5).astype(np.uint8)


def _save_png(arr: np.ndarray, path: str) -> None:
    from PIL import Image
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p)


def _is_single(spec: str) -> bool:
    if "@" in spec:
        return True
    p = Path(spec)
    return p.is_file() and p.suffix.lower() not in VIDEO_EXTENSIONS


def compare_sequences(a_src: str, b_src: str, *, keep_worst: bool) -> tuple[dict, tuple | None]:
    """Compare two sequences frame by frame. Returns (data, (frame_a, frame_b) of the worst pair or None)."""
    per_frame = []
    worst = None   # (key, index, a, b)
    ia, ib = rgb_frames(a_src), rgb_frames(b_src)
    n_a = n_b = 0
    while True:
        fa = next(ia, None)
        fb = next(ib, None)
        if fa is not None:
            n_a += 1
        if fb is not None:
            n_b += 1
        if fa is None or fb is None:
            break
        i, ra = fa
        j, rb = fb
        c = compare(ra, rb)
        per_frame.append({"frame": i, **({"frame_b": j} if j != i else {}), **c})
        if not c["identical"]:
            key = (c["max_diff"], -(c["psnr_db"] if c["psnr_db"] is not None else 1e9))
            if worst is None or key > worst[0]:
                worst = (key, i, ra.copy() if keep_worst else None, rb.copy() if keep_worst else None)
    # drain the longer side to count it, so a length mismatch is measured rather than guessed
    for it, label in ((ia, "a"), (ib, "b")):
        for _ in it:
            if label == "a":
                n_a += 1
            else:
                n_b += 1
    diff = [f for f in per_frame if not f["identical"]]
    data = {
        "mode": "sequence",
        "frames_a": n_a, "frames_b": n_b, "frames_compared": len(per_frame),
        "length_match": n_a == n_b,
        "identical_frames": len(per_frame) - len(diff),
        "differing_frames": len(diff),
        "differing_frame_list": [f["frame"] for f in diff][:200],
        "max_diff": max((f["max_diff"] for f in per_frame), default=0),
        "min_psnr_db": min((f["psnr_db"] for f in diff), default=None),
        "worst_frame": None if worst is None else next(f for f in per_frame if f["frame"] == worst[1]),
    }
    return data, (None if worst is None else (worst[1], worst[2], worst[3]))


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="frame-diff",
        description="PSNR, max channel difference and heatmap between two frames or two sequences. "
                    "Single frame: file.png, dir@N, video.mp4@N. Sequence: two videos or two image directories.")
    ap.add_argument("a", help="source A (reference / golden)")
    ap.add_argument("b", help="source B (candidate)")
    ap.add_argument("--max-diff", type=int, default=0, help="PASS: largest channel difference <= this (0 = exact)")  # threshold-source: M (0 is the exact-equality contract of golden-frame regression)
    ap.add_argument("--min-psnr", type=float, help="PASS also needs every differing frame at or above this PSNR (dB)")
    ap.add_argument("--heatmap", help="write the difference heatmap as PNG (the pair, or the worst frame of a sequence)")
    ap.add_argument("--heatmap-scale", type=float, default=32.0,
                    help="channel difference shown as white in the heatmap (default 32)")
    add_common_args(ap)
    x = ap.parse_args(argv)

    single_a, single_b = _is_single(x.a), _is_single(x.b)
    if single_a != single_b:
        raise SystemExit("frame-diff: give two single frames (file, dir@N, video@N) or two sequences, not one of each")
    if single_a:
        A, ma = read_source(x.a)
        B, mb = read_source(x.b)
        try:
            c = compare(A, B)
        except ValueError as e:
            raise SystemExit(f"frame-diff: {e}")
        ma, mb = ({**m, "path": Path(m["path"]).name} for m in (ma, mb))
        data = {"mode": "frame", "a": ma, "b": mb, "size": [A.shape[1], A.shape[0]], **c}
        max_diff, psnr_ok = c["max_diff"], (x.min_psnr is None or c["psnr_db"] is None or c["psnr_db"] >= x.min_psnr)
        length_ok = True
        if x.heatmap:
            _save_png(heatmap(A, B, x.heatmap_scale), x.heatmap)
            data["heatmap"] = {"file": Path(x.heatmap).name, "scale": x.heatmap_scale, "frame": None}
        summary = ("identical" if c["identical"] else
                   f"PSNR {c['psnr_db']} dB, max channel difference {max_diff}, {c['differing_pixels']} pixels differ")
    else:
        try:
            for src in (x.a, x.b):
                source_kind(src)
            data, worst = compare_sequences(x.a, x.b, keep_worst=bool(x.heatmap))
        except (ValueError, RuntimeError) as e:
            raise SystemExit(f"frame-diff: {e}")
        data["a"], data["b"] = {"name": Path(x.a).name, "kind": source_kind(x.a)}, {"name": Path(x.b).name,
                                                                                    "kind": source_kind(x.b)}
        if x.heatmap and worst and worst[1] is not None:
            _save_png(heatmap(worst[1], worst[2], x.heatmap_scale), x.heatmap)
            data["heatmap"] = {"file": Path(x.heatmap).name, "scale": x.heatmap_scale, "frame": worst[0]}
        elif x.heatmap:
            data["heatmap"] = None   # nothing differs: no heatmap is written
        max_diff = data["max_diff"]
        psnr_ok = x.min_psnr is None or data["min_psnr_db"] is None or data["min_psnr_db"] >= x.min_psnr
        length_ok = data["length_match"] and data["frames_compared"] > 0
        summary = (f"{data['frames_compared']} frames compared, {data['differing_frames']} differ"
                   + (f", worst frame {data['worst_frame']['frame']} (max diff {data['worst_frame']['max_diff']}, "
                      f"PSNR {data['worst_frame']['psnr_db']} dB)" if data["worst_frame"] else "")
                   + ("" if data["length_match"] else f"; lengths differ ({data['frames_a']} / {data['frames_b']})"))
    kinds = ([ma["kind"], mb["kind"]] if single_a else [data["a"]["kind"], data["b"]["kind"]])
    data["ffmpeg"] = ffmpeg_version() if "video" in kinds else None      # not needed (and not required) for images
    ok = max_diff <= x.max_diff and psnr_ok and length_ok
    result = RESULT_PASS if ok else RESULT_FAIL
    crit = f"max channel difference <= {x.max_diff}" + (f" and PSNR >= {x.min_psnr} dB" if x.min_psnr is not None else "")
    z = envelope("frame-diff", groups=x.group, result=result, summary=summary,
                 criterion=crit + ("" if single_a else "; equal length, at least one frame"),
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
