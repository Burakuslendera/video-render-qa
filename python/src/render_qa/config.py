"""Configuration: `render-qa.toml` plus environment variables, with portable defaults.

Lookup order for every setting (first hit wins):
  1. command-line flag (handled by each tool)
  2. environment variable (RENDER_QA_*)
  3. config file: $RENDER_QA_CONFIG (must exist), else the first `render-qa.toml` found in the current
     directory or a parent directory, up to and including the repository root (the first directory
     that contains `.git`)
  4. built-in default

Relative paths are resolved against the directory of the config file when they come from the file, and
against the current directory when they come from an environment variable or a default.
No machine-specific path is hard-coded here. See docs/CONFIG.md.
"""
from __future__ import annotations

import os
import sys
import tomllib
from functools import lru_cache
from pathlib import Path

CONFIG_ENV = "RENDER_QA_CONFIG"
CONFIG_FILE = "render-qa.toml"


def _state_dir() -> Path:
    """Per-user state directory shared by all checkouts (so the GPU lock is global per user)."""
    from . import lock_path
    return lock_path.state_dir()


def find_config_file(start: Path | None = None) -> Path | None:
    """`render-qa.toml` in `start` or its parents, stopping at the repository root (directory with .git)."""
    d = Path(start or os.getcwd()).resolve()
    while True:
        f = d / CONFIG_FILE
        if f.is_file():
            return f
        if (d / ".git").exists() or d.parent == d:
            return None
        d = d.parent


@lru_cache(maxsize=None)
def _load(explicit: str | None, cwd: str) -> tuple[dict, Path | None]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = Path(cwd) / p
        if not p.is_file():
            raise SystemExit(f"{CONFIG_ENV} points to a missing file: {explicit}")
    else:
        p = find_config_file(Path(cwd))
        if p is None:
            return {}, None
    with open(p, "rb") as f:
        return tomllib.load(f), p.resolve().parent


def _loaded() -> tuple[dict, Path | None]:
    return _load(os.environ.get(CONFIG_ENV) or None, os.getcwd())


def load_file() -> dict:
    return _loaded()[0]


load_file.cache_clear = _load.cache_clear  # type: ignore[attr-defined]


def config_dir() -> Path | None:
    """Directory of the config file in use (None without one)."""
    return _loaded()[1]


def get(section: str, key: str, env: str | None = None, default=None):
    """Read one setting: environment variable, then config file, then default."""
    if env and os.environ.get(env):
        return os.environ[env]
    return load_file().get(section, {}).get(key, default)


def get_path(section: str, key: str, env: str | None, default: str | Path | None) -> Path | None:
    """Like get(), for paths: file values are relative to the config file, others to the current dir."""
    if env and os.environ.get(env):
        p = Path(os.environ[env])
        return p if p.is_absolute() else Path(os.getcwd()) / p
    data, base = _loaded()
    v = data.get(section, {}).get(key)
    if v not in (None, ""):
        p = Path(str(v))
        return p if p.is_absolute() or base is None else base / p
    return None if default is None else Path(default)


def gpu_lock_spec(arg=None):
    """The GPU lock folder and its source (render_qa.lock_path: arg, env, machine config, per-user default).

    `paths.gpu_lock` in render-qa.toml is no longer a source: it depends on the current directory, so two processes
    started from different folders could take different locks. If it is still set and names another folder than the
    resolved one, the run stops (exit 3) instead of using one of them silently."""
    from . import lock_path
    spec = lock_path.resolve_gpu_lock(arg)
    data, base = _loaded()
    v = data.get("paths", {}).get("gpu_lock")
    if v not in (None, ""):
        p = Path(str(v))
        legacy = p if p.is_absolute() or base is None else base / p
        if not lock_path.same_path(legacy, spec.path):
            raise lock_path.LockSetupError(
                lock_path.RC_LOCK_SETUP,
                f"paths.gpu_lock = {v!r} in {CONFIG_FILE} no longer selects the GPU lock folder (it depends on the "
                f"current directory) and differs from the resolved one: {spec.describe()}. Set RENDER_QA_GPU_LOCK or "
                f"write the machine config {lock_path.machine_config_path()} with the folder you want, then remove "
                f"paths.gpu_lock from {CONFIG_FILE}")
    return spec


def gpu_lock_dir() -> Path:
    return gpu_lock_spec().path


def work_dir() -> Path:
    return get_path("paths", "work_dir", "RENDER_QA_WORK_DIR", Path("out") / "render-qa")


def font_dir() -> Path | None:
    return get_path("paths", "font_dir", "RENDER_QA_FONT_DIR", None)


def font_files() -> tuple[str, str]:
    """(regular, bold) font file names inside font_dir."""
    return (get("fonts", "regular", None, "JetBrainsMono-Regular.ttf"),
            get("fonts", "bold", None, "JetBrainsMono-Bold.ttf"))


# seek-parity default: seek forward to 29 (within the first second at 30 fps), back to 1, then into the middle
DEFAULT_SEEK_FRAMES = "29,1,15"


def seek_parity_defaults() -> dict:
    return {
        "project": str(get_path("seek_parity", "project", "RENDER_QA_REMOTION_PROJECT", ".")),
        "gl": get("seek_parity", "gl", None, "angle"),
        "chromium_flags": get("seek_parity", "chromium_flags", "RENDER_QA_CHROMIUM_FLAGS",
                              '{"force_high_performance_gpu":true}'),
        "fps": float(get("seek_parity", "fps", None, 30.0)),
        "frames": str(get("seek_parity", "frames", None, DEFAULT_SEEK_FRAMES)),
    }


def key_aliases() -> dict[str, str]:
    """Input JSON key renames ([input.key_aliases] old = "new"), applied to dumps, trajectories and event lists
    so data written with other key names can be read without converting the files."""
    return {str(k): str(v) for k, v in load_file().get("input", {}).get("key_aliases", {}).items()}


def palette() -> dict[str, str]:
    """Named colors for color-check palette mode ([color_check.palette] name = "#RRGGBB")."""
    return dict(load_file().get("color_check", {}).get("palette", {}))
