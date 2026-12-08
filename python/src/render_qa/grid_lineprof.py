"""grid-lineprof: full-resolution profile of the vertical grid lines in a grid-only image sequence.

For every frame the column profile is taken (the median over the rows that avoid horizontal lines, as darkness
against the paper), each vertical minor line is isolated, and its integral darkness, peak darkness, energy (sum of
squares) and width (pixels above half the peak) are measured. A line that is perfectly sub-pixel invariant has an
integral coefficient of variation near 0; a prefilter that lets the line breathe with its sub-pixel position
shows up as integral, peak and energy variation across all (line, frame) samples.

Lines at the image edge and major lines (integral more than 1.25 times the frame median) are skipped. Dark ink on
light paper and light ink on dark paper are both handled. Sources are lossless 1:1 frames (a directory of
consecutively numbered images); a lossy video would add its own line variation.

Blind spots: a frame with horizontal lines on every row falls back to the median over all rows; a line closer
than two pixels to a neighbour merges with it; frames in which no line is found are skipped (and counted).

Exit code: 0 = INFO; 1 = NOTM (no line found in any frame).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .common import (RESULT_INFO, RESULT_NOTM, add_common_args, envelope, image_sequence, machine_record,
                     utf8_stdout, write_json)
from .common import IMAGE_EXTENSIONS
from .frame_stream import image_pattern
from .config import guard as _config_guard


def read_gray(path) -> np.ndarray:
    """8-bit grey image as float (Pillow, no OpenCV)."""
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float64)


def line_samples(g: np.ndarray, min_darkness: float = 0.5, major_factor: float = 1.25):  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum line darkness against the paper level for a vertical minor line)
    """Per-line (integral, peak, energy, width) of the vertical minor lines in one grey frame, or None."""
    paper = np.median(g)
    rows = np.median(paper - g, axis=1)
    clean = np.abs(rows) < 0.5                       # rows without a horizontal line
    col = paper - np.median(g[clean], axis=0) if clean.sum() > 20 else paper - np.median(g, axis=0)
    sign = 1 if col.max() > -col.min() else -1       # dark ink on light paper, or light ink on dark paper
    col = sign * col
    idx = np.where(col > min_darkness)[0]
    if len(idx) == 0:
        return None
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    ints = [col[max(0, gr[0] - 1):gr[-1] + 2].sum() for gr in groups]
    med = np.median(ints)
    out = []
    for gr, it in zip(groups, ints):
        if it > major_factor * med or gr[0] < 3 or gr[-1] > len(col) - 4:
            continue                                  # major line or edge
        seg = np.clip(col[gr[0] - 1:gr[-1] + 2], 0, None)
        out.append((it, seg.max(), (seg ** 2).sum(), int((seg > seg.max() / 2).sum())))
    return out


def profile(frames) -> dict | None:
    """Variation of the line measurements over all (line, frame) samples; None when no line was found."""
    ints, peaks, energy, widths, per_frame = [], [], [], [], []
    seen = skipped = 0
    for g in frames:
        seen += 1
        samples = line_samples(g)
        if samples is None:
            skipped += 1
            continue
        for it, pk, en, wd in samples:
            ints.append(it)
            peaks.append(pk)
            energy.append(en)
            widths.append(wd)
        per_frame.append(np.mean([s[1] for s in samples]) if samples else np.nan)
    if not ints:
        return None
    I, Pk, E, Wd = map(np.array, (ints, peaks, energy, widths))
    pf = np.array(per_frame)
    d1 = np.diff(pf)
    return {
        "frames": seen, "frames_without_lines": skipped, "lines": int(len(I)),
        "integral_mean": round(float(I.mean()), 2), "integral_cv_pct": round(float(100 * I.std() / I.mean()), 2),
        "peak_mean": round(float(Pk.mean()), 2), "peak_cv_pct": round(float(100 * Pk.std() / Pk.mean()), 2),
        "energy_cv_pct": round(float(100 * E.std() / E.mean()), 2),
        "width_hist": {int(k): int(v) for k, v in zip(*np.unique(Wd, return_counts=True))},
        "frame_mean_peak_step_p95": round(float(np.nanpercentile(np.abs(d1), 95)), 2) if len(d1) else 0.0,
    }


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="grid-lineprof",
        description="Sub-pixel profile of the vertical grid lines in a directory of lossless grid-only frames.")
    ap.add_argument("directory", help="directory of consecutively numbered images (1:1, lossless)")
    ap.add_argument("--frames", help="position range a-b, inclusive, counted from 0 in file order")
    add_common_args(ap)
    x = ap.parse_args(argv)

    d = Path(x.directory)
    if not d.is_dir():
        raise SystemExit(f"not a directory: {x.directory}")
    image_pattern(d)                 # refuses a gap, mixed naming (also png/jpg) or an empty directory
    files = [p for _, p in image_sequence(d, "*.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if x.frames:
        try:
            a, b = (int(v) for v in x.frames.split("-"))
        except ValueError:
            raise SystemExit("--frames must look like 10-40")
        files = files[a:b + 1]
    if not files:
        raise SystemExit(f"no image files selected in {d.name}")
    res = profile(read_gray(p) for p in files)
    if res is None:
        data, result = {"directory": d.name, "frames": len(files), "lines": 0}, RESULT_NOTM
        summary = "no grid line found in any frame"
    else:
        data, result = {"directory": d.name, **res}, RESULT_INFO
        summary = (f"{res['lines']} line samples in {res['frames']} frames: integral CV {res['integral_cv_pct']} %, "
                   f"peak CV {res['peak_cv_pct']} %, energy CV {res['energy_cv_pct']} %")
    z = envelope("grid-lineprof", groups=x.group, result=result, summary=summary,
                 criterion="report only; NOTM when no line is found", machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if result == RESULT_INFO else 1


if __name__ == "__main__":
    sys.exit(main())
