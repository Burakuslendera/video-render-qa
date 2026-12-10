"""Synthetic media for the video-level gate tests: short videos, camera dumps and render logs, all
generated at run time. Each mutation helper breaks exactly one property, so a gate test can assert PASS
on the good input and FAIL on its mutation (video/frame mutations live here; record mutations live in
the studio repository)."""
from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from render_qa.common import ffmpeg_path

W, H = 320, 180


def _background(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (205, 210, 215), np.uint8)
    for _ in range(14):  # static rectangles give the frame edges to track
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 30))
        rw, rh = int(rng.integers(15, 60)), int(rng.integers(10, 35))
        img[y:y + rh, x:x + rw] = rng.integers(30, 120, 3)
    return img


def write_video(path: Path, frames: Iterable[np.ndarray], fps: int = 30, crf: int = 8) -> Path:
    """Encode RGB uint8 frames to H.264 yuv420p (BT.709 tagged; near lossless at the default crf) through ffmpeg."""
    it: Iterator[np.ndarray] = iter(frames)
    first = next(it)
    h, w = first.shape[:2]
    cmd = [ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", str(crf),
           "-preset", "veryfast", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    p.stdin.write(first.tobytes())
    for f in it:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    return path


def moving_frames(n: int, seed: int = 1, w: int = W, h: int = H) -> list[np.ndarray]:
    """Static background plus a disc that crosses the frame: every step has motion."""
    bg = _background(w, h, seed)
    out = []
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        f = bg.copy()
        cx, cy = 20 + (w - 40) * i / max(1, n - 1), h * 0.5 + 30 * np.sin(i / 7)
        f[(xx - cx) ** 2 + (yy - cy) ** 2 < 14 ** 2] = (30, 90, 200)
        out.append(f)
    return out


def blank_frames(n: int, value: int = 16, w: int = W, h: int = H) -> list[np.ndarray]:
    return [np.full((h, w, 3), value, np.uint8) for _ in range(n)]


def frozen_tail(frames: list[np.ndarray], freeze_at: int) -> list[np.ndarray]:
    """Mutation: from ``freeze_at`` on the picture stops (a hung renderer repeating one frame)."""
    return frames[:freeze_at] + [frames[freeze_at]] * (len(frames) - freeze_at)


def blank_tail(frames: list[np.ndarray], from_frame: int, value: int = 16) -> list[np.ndarray]:
    """Mutation: from ``from_frame`` on, a flat dark frame."""
    return frames[:from_frame] + blank_frames(len(frames) - from_frame, value, frames[0].shape[1], frames[0].shape[0])


def cut_sequence(n: int, cut_at: int, kind: str = "none", seed: int = 1) -> list[np.ndarray]:
    """Sequence with a cut at ``cut_at``. kind: none (continuous), shift (content jumps 14 px), color (tint), both, scene (another shot)."""
    frames = moving_frames(n, seed)
    if kind == "scene":  # a different shot after the cut
        return frames[:cut_at] + moving_frames(n, seed + 7)[cut_at:]
    for i in range(cut_at, n):
        f = frames[i]
        if kind in ("shift", "both"):
            f = np.roll(f, (9, 14), axis=(0, 1))
        if kind in ("color", "both"):
            f = np.clip(f.astype(int) + np.array([30, -10, -25]), 0, 255).astype(np.uint8)
        frames[i] = f
    return frames


# ---------------------------------------------------------------- camera dump (docs/CAMERA_DUMP.md)

def good_dump(n: int = 90, fps: int = 30, w: int = 1280, h: int = 720) -> dict:
    """Static camera at 8 m; a ball and two players are always in frame; the ball radius is about 4.5 px."""
    cam = {"pos": [0.0, -8.0, 3.0], "target": [0.0, 0.0, 1.0], "up": [0, 0, 1], "fov": 35.0, "rect": [0, 0, w, h]}
    frames = []
    for i in range(n):
        t = i / max(1, n - 1)
        frames.append({"n": i, "cam": "main",
                       "ball": [-2.0 + 4.0 * t, 0.5 * float(np.sin(6 * t)), 1.0 + 0.8 * float(np.sin(3 * t))],
                       "players": [[-3.0, 1.0, 1.0], [3.0, -1.0, 1.0]]})
    return {"schema": "camera-dump/1", "fps": fps, "width": w, "height": h, "ball_radius_m": 0.0335,
            "tone_mapping": {"name": "NeutralToneMapping", "exposure": 1.0}, "cuts": [],
            "cameras": {"main": cam}, "frames": frames}


def ball_leaves_frame(doc: dict, from_frame: int) -> dict:
    """Mutation: from ``from_frame`` on the ball is 40 m to the side."""
    d = copy.deepcopy(doc)
    for f in d["frames"][from_frame:]:
        f["ball"] = [40.0, 0.0, 1.0]
    return d


def ball_too_small(doc: dict, distance: float = 40.0) -> dict:
    """Mutation: the camera is pulled back; the ball stays in frame but is a couple of pixels wide."""
    d = copy.deepcopy(doc)
    d["cameras"]["main"]["pos"] = [0.0, -distance, 3.0]
    return d


def players_leave_frame(doc: dict, from_frame: int) -> dict:
    d = copy.deepcopy(doc)
    for f in d["frames"][from_frame:]:
        f["players"] = [[60.0, 0.0, 1.0]]
    return d


def tone_log(name: str = "NeutralToneMapping", exposure: float = 1.0, lines: int = 2) -> str:
    row = '{"name": "%s", "exposure": %s}' % (name, exposure)
    return "\n".join(f"[1000] INFO: console.log: TONE_MAPPING {row}" for _ in range(lines)) + "\nGL_ADAPTER fake\n"
