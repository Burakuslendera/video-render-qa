"""mask-diff: is a Blender insert composited exactly, and does it leave everything else untouched?

`frame-diff` compares whole RGB frames and has no mask. A placed insert needs three more precise statements, each
against the 2D layer alone (the same composition rendered without the insert, the reference), frame by frame:

- on the transparent mask (insert alpha 0, inside the insert rectangle) the rendered frame equals the reference
  exactly (`mask_violations` = 0);
- outside the insert rectangle, and on every frame outside the insert's frame range, it equals the reference exactly
  (`outside_violations` = 0);
- where the insert is opaque (alpha 255) the rendered pixel equals the insert pixel (`opaque_max` <= `--tol`), and on
  semi-transparent edge pixels it equals the straight-alpha composite of the insert over the reference pixel
  (`edge_max` <= `--tol`). The default tolerance is 1 level: the browser blends in 8 bits.

Inputs: the rendered frames, the reference frames (two directories of consecutively numbered PNGs with the same
numbering, composition frame numbers), the insert frames (`f000.png` ...), `--from` (the composition frame of insert
frame 0) and the integer placement `--x`, `--y`.

Blind spots: the placement must be a whole-pixel offset at scale 1 (a resampled insert has no exact composite); a
rendered pixel that differs by at most `--tol` on the mask is still a violation (the mask is exact by design); the
reference is trusted, so it must be rendered by the same pipeline (same browser, same settings) as the frames.

Exit code: 0 = PASS, 1 = FAIL, 2 = usage error (missing or mismatched inputs, duplicate frame numbers, a negative tolerance,
or no rendered frame inside the insert's range: a run that checked nothing is not a PASS).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from .common import RESULT_FAIL, RESULT_PASS, add_common_args, envelope, machine_record, utf8_stdout, write_json
from .config import guard as _config_guard

_NUM = re.compile(r"(\d+)\.png$", re.IGNORECASE)


def numbered(directory: str | Path) -> dict[int, Path]:
    """{frame number: file} of a directory of PNGs (the last digit group of the name is the number)."""
    out: dict[int, Path] = {}
    for p in sorted(Path(directory).glob("*.png")):
        m = _NUM.search(p.name)
        if m:
            n = int(m.group(1))
            if n in out:
                raise ValueError(f"{p.name} and {out[n].name} in {directory} have the same frame number {n}")
            out[n] = p
    return out


def read_rgba(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        return np.asarray(im.convert("RGBA")).copy()


def compare_frame(got: np.ndarray, ref: np.ndarray, src: np.ndarray, x: int, y: int) -> dict:
    """Mask, outside, opaque and edge measures of one rendered frame (8-bit RGBA arrays, alpha of got/ref ignored)."""
    if got.shape != ref.shape:
        raise ValueError(f"rendered {got.shape[1]}x{got.shape[0]} and reference {ref.shape[1]}x{ref.shape[0]} differ in size")
    sh, sw = src.shape[:2]
    if x < 0 or y < 0 or x + sw > got.shape[1] or y + sh > got.shape[0]:
        raise ValueError(f"the insert {sw}x{sh} at ({x}, {y}) is not inside the {got.shape[1]}x{got.shape[0]} frame")
    g = got[:, :, :3].astype(np.int16)
    r = ref[:, :, :3].astype(np.int16)
    inside = np.zeros(got.shape[:2], bool)
    inside[y:y + sh, x:x + sw] = True
    outside = int(np.count_nonzero(np.any(g != r, axis=2) & ~inside))
    gi, ri = g[y:y + sh, x:x + sw], r[y:y + sh, x:x + sw]
    a = src[:, :, 3].astype(np.int16)
    s = src[:, :, :3].astype(np.int16)
    mask = int(np.count_nonzero(np.any(gi != ri, axis=2) & (a == 0)))
    opaque = a == 255
    edge = (a > 0) & (a < 255)
    opaque_max = int(np.abs(gi - s)[opaque].max()) if opaque.any() else 0
    a32, s32, r32 = a.astype(np.int32), s.astype(np.int32), ri.astype(np.int32)   # 255 * 255 does not fit in 16 bits
    want = ((s32 * a32[..., None] + r32 * (255 - a32[..., None]) + 127) // 255).astype(np.int16)
    edge_max = int(np.abs(gi - want)[edge].max()) if edge.any() else 0
    return {"mask_violations": mask, "outside_violations": outside, "opaque_max": opaque_max, "edge_max": edge_max,
            "opaque_pixels": int(opaque.sum()), "edge_pixels": int(edge.sum()), "mask_pixels": int((a == 0).sum())}


def run(frames_dir, reference_dir, insert_dir, *, start: int, x: int, y: int, tol: int = 1) -> dict:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; one 8-bit level allowed on opaque and edge pixels for straight-alpha composite rounding)
    if tol < 0:
        raise ValueError(f"--tol {tol} is negative")
    got, ref, ins = numbered(frames_dir), numbered(reference_dir), numbered(insert_dir)
    if not ins:
        raise ValueError(f"no PNG frames in {insert_dir}")
    if sorted(got) != sorted(ref):
        raise ValueError(f"rendered frames {min(got, default=None)}..{max(got, default=None)} ({len(got)}) and reference frames "
                         f"{min(ref, default=None)}..{max(ref, default=None)} ({len(ref)}) are not the same set")
    first = min(ins)
    n = len(ins)
    if sorted(ins) != list(range(first, first + n)):
        raise ValueError("the insert frames are not consecutively numbered")
    if not any(first <= f - start + first < first + n for f in got):
        raise ValueError(f"none of the rendered frames {min(got, default=None)}..{max(got, default=None)} holds an insert frame "
                         f"(the insert starts at frame {start} and has {n}): nothing was checked")
    per, bad_frames = [], []
    for f in sorted(got):
        k = f - start + first
        g, r = read_rgba(got[f]), read_rgba(ref[f])
        if first <= k < first + n:
            m = compare_frame(g, r, read_rgba(ins[k]), x, y)
            m["insert_frame"] = k
        else:  # outside the insert's range the frame is the 2D layer alone
            if g.shape != r.shape:
                raise ValueError(f"frame {f}: rendered and reference differ in size")
            m = {"insert_frame": None, "mask_violations": 0, "outside_violations": int(np.count_nonzero(np.any(g[:, :, :3] != r[:, :, :3], axis=2))),
                 "opaque_max": 0, "edge_max": 0}
        m["frame"] = f
        per.append(m)
        if m["mask_violations"] or m["outside_violations"] or m["opaque_max"] > tol or m["edge_max"] > tol:
            bad_frames.append(f)
    inside_frames = [m for m in per if m["insert_frame"] is not None]
    return {
        "frames": len(per), "insert_frames_checked": len(inside_frames), "start": start, "placement_px": [x, y], "tolerance": tol,
        "mask_violations": sum(m["mask_violations"] for m in per), "outside_violations": sum(m["outside_violations"] for m in per),
        "opaque_max": max((m["opaque_max"] for m in per), default=0), "edge_max": max((m["edge_max"] for m in per), default=0),
        "failing_frames": bad_frames[:200], "per_frame": per,
    }


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(prog="mask-diff", description=__doc__.split("\n\n")[0])
    ap.add_argument("frames", help="directory of the rendered frames (PNG, numbered by composition frame)")
    ap.add_argument("reference", help="directory of the same frames rendered without the insert")
    ap.add_argument("insert", help="directory of the insert frames (f000.png ...)")
    ap.add_argument("--from", dest="start", type=int, required=True, help="composition frame of insert frame 0")
    ap.add_argument("--x", type=int, required=True, help="insert left edge in composition px (whole number)")
    ap.add_argument("--y", type=int, required=True, help="insert top edge in composition px (whole number)")
    ap.add_argument("--tol", type=int, default=1, help="allowed difference in levels on opaque and edge pixels (default 1)")  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; one 8-bit level allowed on opaque and edge pixels for straight-alpha composite rounding)
    add_common_args(ap)
    x = ap.parse_args(argv)
    try:
        data = run(x.frames, x.reference, x.insert, start=x.start, x=x.x, y=x.y, tol=x.tol)
    except (OSError, ValueError) as e:
        print(f"mask-diff: {e}", file=sys.stderr)
        return 2
    ok = not data["failing_frames"]
    summary = (f"{data['frames']} frames, {data['insert_frames_checked']} with the insert: mask violations {data['mask_violations']}, "
               f"outside violations {data['outside_violations']}, opaque max {data['opaque_max']}, edge max {data['edge_max']}")
    z = envelope("mask-diff", groups=x.group, result=RESULT_PASS if ok else RESULT_FAIL, summary=summary,
                 criterion=f"mask and outside pixels equal the reference exactly; opaque and edge pixels within {x.tol} level(s) of the composite",
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
