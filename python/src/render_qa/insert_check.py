"""insert-check: verify a Blender insert (PNG RGBA frames + insert.json) before a Remotion render.

The insert is the output of `modules/remotion-kit/blender/insert_export.py`. This tool refuses what the render would
refuse (Insert3D checks the same manifest in the browser) and reads the files themselves:

- the manifest carries the pinned contract of `modules/remotion-kit/schema/insert-contract.json` (Cycles on the CPU
  with fixed samples and seed, denoise off, dither 0, output colour management Follow Scene, view transform Standard,
  look None, exposure 0, gamma 1, display sRGB, transparent film, 8-bit straight-alpha PNG): any other value FAILs;
- the frame count and the frame rate match `--frames` / `--fps` when given (the composition's values);
- every frame file exists, is a PNG of the manifest's size, 8 bit, colour type RGBA, and there is no frame beyond the
  manifest's count (the manifest size is compared with the real file, not with the composition);
- information only: the covered area per frame (share of pixels with alpha > 0, and their bounding box), measured
  here from the files; the manifest's own figures are compared and a difference is a WARN.

A manifest whose Blender version differs from `--expect-blender` is a WARN (the pinned build is chosen outside this
tool). Exit code: 0 = PASS or WARN, 1 = FAIL, 2 = usage error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .common import (RESULT_FAIL, RESULT_PASS, RESULT_WARN, add_common_args, envelope, machine_record,
                     read_json, utf8_stdout, write_json)
from .config import guard as _config_guard

SCHEMA = "insert3d/1"
#: the pinned contract (mirror of modules/remotion-kit/schema/insert-contract.json; a test keeps them equal)
PINNED = {
    "alpha": "straight", "fileFormat": "PNG", "colorMode": "RGBA", "colorDepth": 8, "filmTransparent": True,
    "engine": "CYCLES", "device": "CPU", "samples": 32, "seed": 7, "adaptiveSampling": False,
    "animatedSeed": False, "denoise": False, "dither": 0, "temporalBlurOff": True,
    "outputColorManagement": "FOLLOW_SCENE", "viewTransform": "Standard", "look": "None", "exposure": 0,
    "gamma": 1, "curveMapping": False, "displayDevice": "sRGB",
}
FRAME_NAME = {"framePrefix": "f", "frameDigits": 3, "frameExtension": ".png"}
REQUIRED = ["schema", "fps", "frames", "width", "height", "blender", *FRAME_NAME, *PINNED]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _blender_version(m: dict):
    """`blender.version` of a manifest; None when `blender` is not an object (a string, a list, a number)."""
    b = m.get("blender")
    return b.get("version") if isinstance(b, dict) else None


def check_manifest(m: dict, *, fps: float | None = None, frames: int | None = None,
                   expect_blender: str | None = None) -> tuple[list[str], list[str]]:
    """(problems, warnings) of a manifest dict alone (no files)."""
    bad: list[str] = []
    warn: list[str] = []
    if not isinstance(m, dict):
        return ["the manifest is not a JSON object"], warn
    for k in REQUIRED:
        if k not in m:
            bad.append(f"missing field {k!r}")
    if bad:
        return bad, warn
    if m["schema"] != SCHEMA:
        bad.append(f"schema {m['schema']!r}, expected {SCHEMA!r}")
    for k, want in {**PINNED, **FRAME_NAME}.items():
        if not _same(m[k], want):
            bad.append(f"{k} is {m[k]!r}, the contract pins {want!r}")
    for k in ("fps", "frames", "width", "height"):
        v = m[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 or v != int(v):
            bad.append(f"{k} {v!r} is not a positive whole number")
    if bad:
        return bad, warn
    if fps is not None and not _same(m["fps"], fps):
        bad.append(f"manifest fps {m['fps']} differs from the composition fps {fps}")
    if frames is not None and int(m["frames"]) != int(frames):
        bad.append(f"manifest frame count {m['frames']} differs from the expected {frames}")
    ver = _blender_version(m)
    if not ver:
        bad.append("blender.version is missing")
    elif expect_blender and ver != expect_blender:
        warn.append(f"Blender {ver} differs from the pinned build {expect_blender}")
    return bad, warn


def _png_header(path: Path) -> tuple[int, int, int, int] | None:
    with open(path, "rb") as f:
        head = f.read(26)
    if len(head) < 26 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        return None
    return (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"), head[24], head[25])


def png_text_chunks(path: Path) -> list[str]:
    """Names of the text-bearing chunks of a PNG (tEXt, zTXt, iTXt, tIME, eXIf)."""
    with open(path, "rb") as f:
        raw = f.read()
    found, off = [], 8
    while off + 8 <= len(raw):
        n = int.from_bytes(raw[off:off + 4], "big")
        kind = raw[off + 4:off + 8].decode("latin1")
        if kind in ("tEXt", "zTXt", "iTXt", "tIME", "eXIf") and kind not in found:
            found.append(kind)
        off += 12 + n
    return found


def frame_path(directory: Path, m: dict, i: int) -> Path:
    return directory / f"{m['framePrefix']}{i:0{int(m['frameDigits'])}d}{m['frameExtension']}"


def read_coverage(path: Path) -> dict:
    """Share of pixels with alpha > 0 and their bounding box [x0, y0, x1, y1] (y down)."""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        a = np.asarray(im.convert("RGBA"))[:, :, 3]
    on = a > 0
    if not on.any():
        return {"alphaShare": 0.0, "bboxPx": None}
    ys, xs = np.nonzero(on)
    return {"alphaShare": float(on.mean()), "bboxPx": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}


def check_files(directory: Path, m: dict) -> tuple[list[str], list[str], list[dict]]:
    bad: list[str] = []
    warn: list[str] = []
    cov: list[dict] = []
    n, w, h = int(m["frames"]), int(m["width"]), int(m["height"])
    for i in range(n):
        p = frame_path(directory, m, i)
        if not p.is_file():
            bad.append(f"frame {i}: {p.name} is missing")
            continue
        hd = _png_header(p)
        if hd is None:
            bad.append(f"frame {i}: {p.name} is not a PNG")
            continue
        fw, fh, depth, ctype = hd
        if (fw, fh) != (w, h):
            bad.append(f"frame {i}: file is {fw}x{fh}, manifest says {w}x{h}")
        if depth != 8:
            bad.append(f"frame {i}: bit depth {depth}, the contract pins 8")
        if ctype != 6:
            bad.append(f"frame {i}: PNG colour type {ctype} has no straight alpha channel (RGBA is 6)")
        text = png_text_chunks(p)
        if text:
            bad.append(f"frame {i}: PNG carries {'/'.join(text)} chunks (Blender writes the scene path and date there; "
                       "insert_export.py removes them)")
        if (fw, fh) == (w, h) and depth == 8 and ctype == 6:
            cov.append({"frame": i, **read_coverage(p)})
    extra = frame_path(directory, m, n)
    if extra.exists():
        bad.append(f"{extra.name} exists beyond the manifest's {n} frames")
    mine = (m.get("coverage") or {}).get("perFrame")
    if mine is not None and len(cov) == n:
        if len(mine) != n:
            warn.append(f"manifest coverage has {len(mine)} entries for {n} frames")
        else:
            off = [i for i, (a, b) in enumerate(zip(mine, cov)) if abs(a["alphaShare"] - b["alphaShare"]) > 1e-9]
            if off:
                warn.append(f"manifest coverage differs from the files at {len(off)} frames (first {off[0]})")
    return bad, warn, cov


def run(directory: str | Path, manifest: str | Path | None = None, *, fps=None, frames=None, expect_blender=None):
    d = Path(directory)
    mp = Path(manifest) if manifest else d / "insert.json"
    m = read_json(mp)
    bad, warn = check_manifest(m, fps=fps, frames=frames, expect_blender=expect_blender)
    cov: list[dict] = []
    if not isinstance(m, dict):
        m = {}
    if not bad:
        fb, fw, cov = check_files(d, m)
        bad += fb
        warn += fw
    shares = [c["alphaShare"] for c in cov]
    boxes = [c["bboxPx"] for c in cov if c["bboxPx"]]
    data = {
        "manifest": mp.name, "frames": m.get("frames"), "fps": m.get("fps"),
        "size": [m.get("width"), m.get("height")], "blender": _blender_version(m),
        "problems": bad, "warnings": warn,
        "coverage": {
            "info_only": "share of pixels with alpha > 0 per frame; no limit is applied (plan item X8)",
            "frames_measured": len(cov),
            "max_share": max(shares) if shares else None, "mean_share": float(np.mean(shares)) if shares else None,
            "bbox_union_px": ([min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                               max(b[3] for b in boxes)] if boxes else None),
            "per_frame": cov,
        },
    }
    return bad, warn, data


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(prog="insert-check", description=__doc__.split("\n\n")[0])
    ap.add_argument("directory", help="folder with the frame PNGs and insert.json")
    ap.add_argument("--manifest", help="manifest file (default: insert.json in the folder)")
    ap.add_argument("--fps", type=float, help="the composition's frame rate; a different manifest rate FAILs")
    ap.add_argument("--frames", type=int, help="the composition's frame count for the insert (durationInFrames)")
    ap.add_argument("--expect-blender", help="the pinned Blender version string; a different one is a WARN")
    add_common_args(ap)
    x = ap.parse_args(argv)
    try:
        bad, warn, data = run(x.directory, x.manifest, fps=x.fps, frames=x.frames, expect_blender=x.expect_blender)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        # an unreadable or malformed manifest is an input the tool cannot use: usage error (2), as the module docstring says
        print(f"insert-check: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    result = RESULT_FAIL if bad else (RESULT_WARN if warn else RESULT_PASS)
    cv = data["coverage"]
    summary = (f"{data['frames']} frames {data['size'][0]}x{data['size'][1]}"
               + (f", max covered area {cv['max_share']:.3f}" if cv["max_share"] is not None else "")
               + (f"; {len(bad)} problem(s): {bad[0]}" if bad else "") + (f"; {len(warn)} warning(s)" if warn else ""))
    z = envelope("insert-check", groups=x.group, result=result, summary=summary,
                 criterion="manifest equals the pinned contract; every frame is an 8-bit RGBA PNG of the manifest size",
                 machine=machine_record(x, 0.3), data=data)
    write_json(z, x.output)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
