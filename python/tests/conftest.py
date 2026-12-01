"""Shared fixtures. All test data is synthetic and generated at run time."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")

# Child processes started by the tests (`python -m render_qa...`) must import this checkout's sources
# without a project install, so the shared dev environment never points at another worktree.
_SRC = str(Path(__file__).resolve().parents[1] / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_SRC, os.environ.get("PYTHONPATH")) if p)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch, request):
    """No test reads a real config file or touches the real GPU lock."""
    from render_qa import config
    (tmp_path / ".git").mkdir()  # the upward config search stops here
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "state" / "gpu.lock"))
    # the per-user state and config folders (default lock, machine config, registry of live locks) are per test too
    for var in ("LOCALAPPDATA", "XDG_STATE_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "user" / var.lower()))
    if request.module.__name__.startswith("test_pipeline"):
        # a PYTHONPATH outside the repositories makes a stage uncacheable by design (its code is not keyed)
        monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("RENDER_QA_CONFIG", raising=False)
    monkeypatch.delenv("RENDER_QA_WORK_DIR", raising=False)
    monkeypatch.delenv("RENDER_QA_FONT_DIR", raising=False)
    monkeypatch.delenv("RENDER_QA_CHROMIUM_FLAGS", raising=False)
    monkeypatch.delenv("RENDER_QA_NPX", raising=False)
    config.load_file.cache_clear()
    yield
    config.load_file.cache_clear()


def scene(width=320, height=180, seed=0, shift=(0, 0)) -> np.ndarray:
    """Synthetic frame: light background, dark rectangles and a blue disc (deterministic)."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (235, 235, 235), np.uint8)
    dx, dy = shift
    for _ in range(6):
        x, y = rng.integers(10, width - 60), rng.integers(10, height - 40)
        w, h = rng.integers(15, 50), rng.integers(10, 30)
        img[max(0, y + dy):max(0, y + h + dy), max(0, x + dx):max(0, x + w + dx)] = (40, 40, 40)
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = width * 0.7 + dx, height * 0.4 + dy
    img[(xx - cx) ** 2 + (yy - cy) ** 2 < 18 ** 2] = (30, 90, 200)
    return img


def write_sequence(directory: Path, n: int, prefix="frame-", start=0, **png_kwargs) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(start, start + n):
        p = directory / f"{prefix}{i:03d}.png"
        Image.fromarray(scene(seed=i)).save(p, **png_kwargs)
        out.append(p)
    return out


def read_envelope(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
