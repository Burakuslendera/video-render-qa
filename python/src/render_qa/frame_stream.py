"""Streaming frame readers shared by flicker-scan, grid-shimmer and frame-diff.

Sources are a video file or a directory of numbered images. Decoding is always done by ffmpeg (found through
`render_qa.common.ffmpeg_path`, so PATH or the configured program), never by a computer-vision library:

- `gray_frames`: area-downscaled 8-bit grey frames at a fixed analysis size (what the flicker metrics use).
- `rgb_frames`: full-size RGB frames with the explicit decode filter of `common.decode_filter`.

Both are generators of `(index, array)`; closing the generator stops ffmpeg. A non-zero ffmpeg exit after the
last frame raises, so a truncated decode is never read as a short clean clip.
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

from .common import (IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, decode_filter, ffmpeg_path, image_sequence, read_image_rgb,
                     video_info)

DEFAULT_FPS = 30.0
_TRAILING_NUMBER = re.compile(r"^(.*?)(\d+)(\.[A-Za-z0-9]+)$")


def is_video(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def video_fps(path) -> float | None:
    """Frame rate from the container (r_frame_rate), or None when it is not readable."""
    try:
        rate = video_info(path).get("r_frame_rate", "")
        f = Fraction(rate)
        return float(f) if f > 0 else None
    except (ValueError, ZeroDivisionError, subprocess.SubprocessError, KeyError, OSError):
        return None


def source_kind(path) -> str:
    p = Path(path)
    if p.is_dir():
        return "images"
    if is_video(p):
        return "video"
    raise SystemExit(f"not a video file or an image directory: {path}")


def image_pattern(directory) -> tuple[str, int, int]:
    """(ffmpeg input pattern, first number, frame count) of a directory of consecutively numbered images.

    A gap, a mixed prefix or a mixed digit width stops here: ffmpeg would silently end the sequence at the gap."""
    items = [(n, p) for n, p in image_sequence(directory, "*.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not items:
        raise SystemExit(f"no image files in {directory}")
    parts = []
    for _, p in items:
        m = _TRAILING_NUMBER.match(p.name)
        if not m:
            raise SystemExit(f"image file name has no frame number: {p.name}")
        parts.append((m.group(1), len(m.group(2)), m.group(3), int(m.group(2))))
    prefix, width, ext, first = parts[0]
    for k, (pre, w, e, n) in enumerate(parts):
        if (pre, w, e) != (prefix, width, ext):
            raise SystemExit(f"image names differ in prefix, digit width or extension: {items[k][1].name}")
        if n != first + k:
            raise SystemExit(f"image sequence has a gap or is out of order at {items[k][1].name}")
    pattern = str(Path(directory) / f"{prefix}%0{width}d{ext}")
    return pattern, first, len(items)


def window(source, fps: float, start_s: float) -> tuple[int, float]:
    """(absolute number of the first analysed frame, -ss seconds) for a window starting at `start_s`.

    Rule: START is rounded UP to the next frame boundary, so the window begins at the first frame at or after
    START (ceil(START * fps), with a 1e-9 tolerance). The absolute frame number is that offset plus the first
    frame number of the source: 0 for a video, the number in the first file name for an image directory. The
    returned -ss is half a frame before the first frame of a video, so a timestamp a hair above the frame time can
    never skip it (an image sequence is cut exactly at the frame time)."""
    offset = max(0, int(math.ceil(start_s * fps - 1e-9)))
    first = image_pattern(source)[1] if source_kind(source) == "images" else 0
    ss = 0.0 if offset == 0 else (offset if source_kind(source) == "images" else offset - 0.5) / fps
    return first + offset, ss


def _input_args(source, fps: float, start_s: float) -> list[str]:
    seek = ["-ss", repr(float(start_s))] if start_s else []
    if source_kind(source) == "images":
        pattern, first, _ = image_pattern(source)
        return seek + ["-framerate", repr(float(fps)), "-start_number", str(first), "-i", pattern]
    return seek + ["-i", str(source)]


def _stream(cmd: list[str], frame_bytes: int) -> Iterator[bytes]:
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                bufsize=frame_bytes * 4)
        assert proc.stdout is not None
        finished = False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    finished = True
                    break
                yield buf
        finally:
            proc.stdout.close()
            if not finished:
                proc.kill()
            rc = proc.wait()
        if finished and rc != 0:
            err.seek(0)
            msg = err.read().decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {msg[:300]}")


def gray_frames(source, width: int, height: int, *, fps: float = DEFAULT_FPS, start_s: float = 0.0,
                duration_s: float = 0.0) -> Iterator[tuple[int, np.ndarray]]:
    """Grey frames (uint8, height x width), area-scaled to the analysis size. The index counts from 0 at the
    first decoded frame (the start offset is not added)."""
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin"] + _input_args(source, fps, start_s)
    if duration_s:
        cmd += ["-t", repr(float(duration_s))]
    cmd += ["-vf", f"scale={width}:{height}:flags=area,format=gray", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-"]
    for i, buf in enumerate(_stream(cmd, width * height)):
        yield i, np.frombuffer(buf, np.uint8).reshape(height, width)


def rgb_frames(source) -> Iterator[tuple[int, np.ndarray]]:
    """Full-size RGB frames. Videos use the explicit decode filter (tag-driven matrix and range); image
    directories are read with Pillow (alpha dropped), one file per frame, after the `image_pattern` gap check.
    The index is the file number for images and the 0-based position for videos."""
    kind = source_kind(source)
    if kind == "images":
        image_pattern(source)        # refuses a gap, mixed naming or an empty directory
        for n, p in image_sequence(source, "*.*"):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                yield n, read_image_rgb(p)
        return
    info = video_info(source)
    w, h = int(info["width"]), int(info["height"])
    flt, _ = decode_filter(info)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0", "-vf", flt,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    for i, buf in enumerate(_stream(cmd, w * h * 3)):
        yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)


def source_size(source) -> tuple[int, int]:
    """(width, height) of a video, or of the first image in a directory."""
    if source_kind(source) == "video":
        info = video_info(source)
        return int(info["width"]), int(info["height"])
    first = image_sequence(source, "*.*")[0][1]
    from PIL import Image
    with Image.open(first) as im:
        return im.size


__all__ = ["DEFAULT_FPS", "gray_frames", "rgb_frames", "image_pattern", "source_kind", "source_size", "video_fps",
           "is_video", "window"]
