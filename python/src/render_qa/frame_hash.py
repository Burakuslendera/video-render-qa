"""frame-hash: lossless pixel hash (metadata excluded) and comparison of two runs.

PNG: the file is decoded and the md5 of the raw pixel bytes is taken (tEXt/tIME/gAMA/sRGB chunks and the
     compression level do not affect the hash). 8 bit: Pillow; 16 bit: ffmpeg (rgb48le / rgba64le).
Video: ffmpeg framemd5 of rawvideo in a fixed pixel format (default: the stream's own pix_fmt, unconverted).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .common import (IMAGE_EXTENSIONS, RESULT_FAIL, RESULT_INFO, RESULT_PASS, VIDEO_EXTENSIONS,
                     add_common_args, envelope, ffmpeg_path, image_sequence, machine_record, png_bit_depth,
                     read_image_rgb, read_json, utf8_stdout, video_info, write_json)
from .pathscrub import safe_name
from .config import guard as _config_guard

PIL_MODES = {"rgb24": "RGB", "rgba": "RGBA", "gray": "L"}


def _png_pixels(path: Path, pix: str) -> tuple[str, str]:
    from PIL import Image
    depth, color_type = png_bit_depth(path)
    if depth == 16:
        alpha = color_type in (4, 6)
        target = {"auto": "rgba64le" if alpha else "rgb48le", "rgb24": "rgb24", "rgba": "rgba",
                  "gray": "gray"}.get(pix, pix)
        r = subprocess.run([ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path), "-f", "rawvideo",
                            "-pix_fmt", target, "-"], capture_output=True, check=True)
        return hashlib.md5(r.stdout).hexdigest(), target
    with Image.open(path) as im:
        im.load()
        if pix == "auto":
            mode = im.mode
            if mode == "P":
                mode = "RGBA" if "transparency" in im.info else "RGB"
            elif mode not in ("RGB", "RGBA", "L", "LA"):
                mode = "RGBA"
        else:
            mode = PIL_MODES.get(pix)
            if mode is None:
                raise SystemExit(f"unsupported --pix {pix} for PNG")
        if im.mode != mode:
            im = im.convert(mode)
        return hashlib.md5(im.tobytes()).hexdigest(), {"RGB": "rgb24", "RGBA": "rgba", "L": "gray",
                                                      "LA": "ya8"}[mode]


def hash_images(items: list[tuple[int, Path]], pix: str, threads: int) -> list[dict]:
    def one(t):
        n, p = t
        h, fmt = _png_pixels(p, pix)
        return {"frame": n, "name": p.name, "md5": h, "pix": fmt}
    with ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(one, items))


_FRAMEMD5 = re.compile(r"^\s*(\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+),\s*([0-9a-f]{32})")


def parse_framemd5(text: str) -> list[dict]:
    frames = []
    for s in text.splitlines():
        m = _FRAMEMD5.match(s)
        if m and m.group(1) == "0":
            frames.append({"frame": len(frames), "pts": int(m.group(3)), "size": int(m.group(5)),
                           "md5": m.group(6)})
    return frames


def hash_video(path: Path, pix: str) -> tuple[list[dict], dict]:
    info = video_info(path)
    target = info.get("pix_fmt") if pix in ("auto", "native") else pix
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
           "-c:v", "rawvideo", "-pix_fmt", target, "-f", "framemd5", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    frames = parse_framemd5(r.stdout)
    for k in frames:
        k["pix"] = target
    return frames, {"source_pix_fmt": info.get("pix_fmt"), "hash_pix": target,
                    "size": f'{info.get("width")}x{info.get("height")}', "codec": info.get("codec_name"),
                    "color_range": info.get("color_range"), "color_space": info.get("color_space")}


def parse_md5_list(text: str) -> list[dict]:
    """`md5sum` format (hash *file). NOTE: these are file-byte md5s, not pixel md5s."""
    out = []
    for s in text.splitlines():
        m = re.match(r"^([0-9a-f]{32})\s+\*?(.+)$", s.strip())
        if m:
            name = m.group(2).strip()
            n = re.search(r"(\d+)(?=\.[A-Za-z0-9]+$)", name)
            out.append({"frame": int(n.group(1)) if n else len(out), "name": name, "md5": m.group(1)})
    return out


def hash_input(src: str, pix: str = "auto", pattern: str = "*.png", threads: int = 8) -> dict:
    p = Path(src)
    if p.is_dir():
        items = image_sequence(p, pattern)
        if not items:
            raise SystemExit(f"no {pattern} in {p}")
        frames = hash_images(items, pix, threads)
        return {"input": str(p), "kind": "png_sequence", "pix": sorted({k["pix"] for k in frames}), "frames": frames}
    suf = p.suffix.lower()
    if suf in IMAGE_EXTENSIONS:
        frames = hash_images([(0, p)], pix, 1)
        return {"input": str(p), "kind": "image", "pix": [frames[0]["pix"]], "frames": frames}
    if suf in VIDEO_EXTENSIONS:
        frames, extra = hash_video(p, pix)
        return {"input": str(p), "kind": "video", "pix": [extra["hash_pix"]], "video": extra, "frames": frames}
    if suf == ".framemd5":
        return {"input": str(p), "kind": "framemd5_file", "pix": ["?"],
                "frames": parse_framemd5(p.read_text(encoding="utf-8", errors="replace"))}
    if suf == ".json":
        d = read_json(p)
        v = d.get("data", d)
        if "frames" not in v:
            raise SystemExit(f"{p}: not a frame-hash JSON")
        return {**v, "_from_json": True}      # a stored result: names only, its frames cannot be re-read
    if suf in (".md5", ".txt"):
        return {"input": str(p), "kind": "md5_list(file_bytes)", "pix": ["file-bytes"],
                "frames": parse_md5_list(p.read_text(encoding="utf-8", errors="replace"))}
    raise SystemExit(f"unrecognized input: {src}")


def stored_input(v: dict) -> dict:
    """`v` as it is stored in a result: `input` reduced to its name (a stored result never carries the user's
    folders). The in-memory dict keeps the real path, which `pixel_diff` needs."""
    v = {k: x for k, x in v.items() if k != "_from_json"}
    if not v.get("input"):
        return v
    return {**v, "input": safe_name(v["input"])}


def combined_md5(frames: list[dict]) -> str:
    h = hashlib.md5()
    for k in frames:
        h.update(k["md5"].encode())
    return h.hexdigest()


def pixel_diff(a: dict, b: dict, input_a: dict, input_b: dict) -> dict | None:
    """Pixel-level difference between two PNG frames (PNG sequences only)."""
    da, db = input_a.get("input"), input_b.get("input")
    if not (da and db and Path(da).is_dir() and Path(db).is_dir() and "name" in a and "name" in b):
        return None
    A = read_image_rgb(Path(da) / a["name"]).astype(np.int16)
    B = read_image_rgb(Path(db) / b["name"]).astype(np.int16)
    if A.shape != B.shape:
        return {"error": f"size differs {A.shape} {B.shape}"}
    d = np.abs(A - B).max(axis=2)
    differs = d > 0
    ys, xs = np.nonzero(differs)
    mse = float(((A - B) ** 2).mean())
    return {"diff_pixel_ratio": float(differs.mean()), "diff_pixels": int(differs.sum()),
            "max_diff": int(d.max()), "mean_diff": float(np.abs(A - B).mean()),
            "psnr_db": (float("inf") if mse == 0 else round(10 * np.log10(255 ** 2 / mse), 2)),
            "bbox_xywh": ([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                          if len(xs) else None)}


def compare(A: dict, B: dict, pixel: bool = False) -> dict:
    ma = {k["frame"]: k for k in A["frames"]}
    mb = {k["frame"]: k for k in B["frames"]}
    common = sorted(set(ma) & set(mb))
    differ = [n for n in common if ma[n]["md5"] != mb[n]["md5"]]
    only_a = sorted(set(ma) - set(mb))
    only_b = sorted(set(mb) - set(ma))
    identical = not differ and not only_a and not only_b and len(common) > 0
    warnings = []
    if A.get("pix") != B.get("pix"):
        warnings.append(f"pixel formats differ: {A.get('pix')} / {B.get('pix')} (hashes may not be comparable)")
    for G in (A, B):
        if "file_bytes" in str(G.get("kind")):
            warnings.append(f"{safe_name(G.get('input'))}: file-byte md5 list (metadata included); not a pixel hash")
    out = {
        "identical": identical,
        "frames_a": len(ma), "frames_b": len(mb), "common_frames": len(common),
        "differing_frames": len(differ),
        "diff_ratio": (len(differ) / len(common)) if common else None,
        "first_differing_frame": differ[0] if differ else None,
        "differing_frames_first50": differ[:50],
        "only_a_first20": only_a[:20], "only_b_first20": only_b[:20],
        "combined_md5_a": combined_md5([ma[n] for n in sorted(ma)]),
        "combined_md5_b": combined_md5([mb[n] for n in sorted(mb)]),
        "warnings": warnings,
    }
    if differ:
        n = differ[0]
        out["first_differing_names"] = [ma[n].get("name"), mb[n].get("name")]
        if pixel:
            if A.get("_from_json") or B.get("_from_json"):
                # a stored result holds names only; resolving a bare name against the current folder could read
                # an unrelated folder, so the pixels are not compared
                out["first_differing_pixels"] = None
                out["first_differing_pixels_reason"] = "an input is a stored hash JSON (names only); pass the folders to compare pixels"
                warnings.append("--pixel: " + out["first_differing_pixels_reason"])
            else:
                out["first_differing_pixels"] = pixel_diff(ma[n], mb[n], A, B)
    return out


@_config_guard
def main(argv=None):
    utf8_stdout()
    ap = argparse.ArgumentParser(
        prog="frame-hash",
        description="Lossless pixel hash (metadata excluded) and comparison of two runs.")
    sub = ap.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hash", help="per-frame pixel md5 for a PNG sequence / single PNG / video")
    h.add_argument("input", help="PNG directory, single PNG or video (mp4/mov/mkv/nut...)")
    h.add_argument("--pix", default="auto",
                   help="pixel format: auto (PNG: the file's own mode; video: the stream pix_fmt, unconverted) "
                        "| rgb24 | rgba | gray | <ffmpeg pix_fmt> (video only)")
    h.add_argument("--pattern", default="*.png", help="file pattern for directories")
    h.add_argument("--threads", type=int, default=8)
    h.add_argument("--framemd5", help="also write a framemd5-like text file")
    add_common_args(h)
    c = sub.add_parser("compare", help="compare two runs: first differing frame and diff ratio")
    c.add_argument("a", help="frame-hash JSON or a direct input (directory/video/.framemd5/.md5)")
    c.add_argument("b")
    c.add_argument("--pix", default="auto")
    c.add_argument("--pattern", default="*.png")
    c.add_argument("--threads", type=int, default=8)
    c.add_argument("--pixel", action="store_true", help="pixel-level diff of the first differing frame (PNG sequences)")
    add_common_args(c)
    a = ap.parse_args(argv)

    if a.command == "hash":
        v = hash_input(a.input, a.pix, a.pattern, a.threads)
        v["frame_count"] = len(v["frames"])
        v["combined_md5"] = combined_md5(v["frames"])
        v = stored_input(v)
        if a.framemd5:
            lines = ["#format: frame checksums", "#hash: MD5", f"#input: {v['input']}", f"#pix: {v['pix']}"]
            lines += [f"0, {k['frame']:6d}, {k.get('name', '')}, {k['md5']}" for k in v["frames"]]
            Path(a.framemd5).write_text("\n".join(lines) + "\n", encoding="utf-8")
        z = envelope("frame-hash", groups=a.group, result=RESULT_INFO,
                     summary=f"{v['frame_count']} frames, pix={v['pix']}, combined {v['combined_md5'][:12]}",
                     criterion="(a hash alone has no verdict; use compare)",
                     machine=machine_record(a, 0.3), data=v)
        write_json(z, a.output)
        return 0

    A = hash_input(a.a, a.pix, a.pattern, a.threads)
    B = hash_input(a.b, a.pix, a.pattern, a.threads)
    s = compare(A, B, a.pixel)
    s["a"], s["b"] = (safe_name(A.get("input", a.a)), safe_name(B.get("input", a.b)))
    if s["identical"]:
        summary = f"{s['common_frames']}/{s['common_frames']} frames have identical pixel hashes"
    else:
        ratio = round(s["diff_ratio"], 4) if s["diff_ratio"] is not None else "-"
        summary = (f"{s['differing_frames']}/{s['common_frames']} frames differ (ratio {ratio}), "
                   f"first differing frame {s['first_differing_frame']}; "
                   f"only_a={len(s['only_a_first20'])} only_b={len(s['only_b_first20'])}")
    z = envelope("frame-hash.compare", groups=a.group, result=RESULT_PASS if s["identical"] else RESULT_FAIL,
                 summary=summary, criterion="all frames have identical pixel hashes and equal frame counts",
                 machine=machine_record(a, 0.3), data=s)
    write_json(z, a.output)
    return 0 if s["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
