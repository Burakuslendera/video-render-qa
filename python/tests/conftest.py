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
    # the per-user state dir (pipeline output-path locks) stays inside the test too
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localstate"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "localstate"))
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


CLEAN_STATE = {"time": "t", "idle": True, "load_label": "clean", "blockers": [], "unknown": [], "cpu_pct": 1.0,
               "cpu_mean_pct": 1.0, "cpu_samples": [1.0, 1.0], "cpu_cores": 16, "ram_used_pct": 40.0,
               "ram_free_mb": 20000, "gpu": {}, "gpu_readable": True, "gpu_utilization_peak_pct": 0.0,
               "gpu_util_samples": [0.0, 0.0], "gpu_processes": [], "gpu_lock": None, "gpu_lock_folder": None,
               "gpu_lock_config_error": None, "render_processes": [], "blender_gui": [], "game_processes": [],
               "busy_processes": [], "sample_interval_s": 1.0, "sample_count": 2}


ABSENT = {"present": False, "evidence": ["nvidia-smi not found", "DXGI lists no GPU adapter"]}
PRESENT = {"present": True, "evidence": ["nvidia-smi lists a GPU"]}


class FakeVm:
    def __init__(self, total_gb=32.0, available_gb=20.0, percent=37.5):
        self.total, self.available, self.percent = int(total_gb * 2**30), int(available_gb * 2**30), percent


@pytest.fixture
def quiet_machine(monkeypatch):
    """A deterministic quiet machine: the before-check reports clean, system CPU 1%, plenty of RAM.
    Tests change `state` / `vm` / `cpu` in place to simulate load."""
    from render_qa import machine
    import psutil
    box = type("Box", (), {})()
    box.state = dict(CLEAN_STATE)
    box.cpu = lambda: 1.0
    box.vm = FakeVm()
    box.calls = []
    # by default the machine has no GPU (measured: absent), so a test may run with --no-gpu and still be clean;
    # tests about an unwatched GPU set `box.presence = PRESENT`
    box.presence = ABSENT

    def fake_state(interval=1.0, exclude_pids=None, *, samples=1, read_gpu=True):
        box.calls.append({"interval": interval, "samples": samples, "read_gpu": read_gpu})
        return dict(box.state)
    monkeypatch.setattr(machine, "machine_state", fake_state)
    monkeypatch.setattr(machine, "gpu_presence", lambda: box.presence)
    monkeypatch.setattr(psutil, "cpu_percent", lambda *a, **k: box.cpu())
    monkeypatch.setattr(psutil, "virtual_memory", lambda: box.vm)
    return box


class FakeProc:
    """A stand-in for a psutil.Process as machine_state reads it: pid, info, cpu_percent(), cmdline()."""

    def __init__(self, pid, name, cmdline=(), cpu=0.0, exe=""):
        self.pid, self._cmd, self._cpu = pid, list(cmdline), cpu
        self.info = {"pid": pid, "name": name, "exe": exe}

    def cpu_percent(self, interval=None):
        return self._cpu

    def cmdline(self):
        return list(self._cmd)


@pytest.fixture
def fake_process_table(monkeypatch):
    """machine_state reads the process table through psutil.process_iter. On Windows the real table costs 8-30 s per
    call (protected processes fall back to slow lookups), so unit tests use this fixed one. It also holds the test
    process itself as a python render script, which machine_state must leave out. The one test of the real table is
    marked `slow` (see docs/TESTING.md)."""
    import psutil
    table = [FakeProc(0, "System Idle Process"), FakeProc(4, "System"),
             FakeProc(os.getpid(), "python.exe", ["python", "render_scene.py"], cpu=50.0),
             FakeProc(41001, "blender.exe", ["blender", "-b", "x.blend"], cpu=30.0),
             FakeProc(41002, "explorer.exe", cpu=0.1)]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None, ad_value=None: iter(list(table)))
    # the GPU reads start nvidia-smi three times (about 0.3 s): a machine without a readable GPU, measured absent
    from render_qa import machine
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "fake: no GPU reader in unit tests"})
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    monkeypatch.setattr(psutil, "cpu_percent", lambda interval=None, percpu=False: 2.0)   # no real sampling wait
    monkeypatch.setattr(machine, "gpu_presence", lambda: ABSENT)
    return table
