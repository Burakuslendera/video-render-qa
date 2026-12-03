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
import functools
from functools import lru_cache
from pathlib import Path

CONFIG_ENV = "RENDER_QA_CONFIG"
CONFIG_FILE = "render-qa.toml"
RC_LOCK_SETUP = 3          # exit code: an opted-in GPU lock cannot be set up (folder not creatable, bad setting)


class LockSetupError(Exception):
    """The GPU lock was asked for (opt-in) but cannot be set up. Never answered by running unlocked: the tools
    exit with code 3 (a stage is NOT MEASURED) and print `message`."""

    code = RC_LOCK_SETUP

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ConfigError(LockSetupError):
    """The config file cannot be used (not valid TOML, not readable). Nothing is measured: the tools print one
    line and exit 3 (a stage is NOT MEASURED), never a traceback and never a silent fall back to defaults.
    It is a LockSetupError, so every handler that already turns that into exit 3 covers it."""


def guard(main):
    """Decorator for a tool's `main`. The config file is read (and so checked) before anything else runs, for every
    tool, whether or not a setting from it is used: a file that is not valid TOML is one line on stderr and exit 3
    (nothing run), never skipped. A ConfigError that surfaces later has the same result."""
    @functools.wraps(main)
    def wrapper(*a, **k):
        try:
            try:
                load_file()
            except SystemExit:
                pass          # a missing RENDER_QA_CONFIG file: each tool reports that itself, as before
            return main(*a, **k)
        except ConfigError as e:
            print(f"render-qa: {e.message}", file=sys.stderr, flush=True)
            return RC_LOCK_SETUP
    return wrapper


def _state_dir() -> Path:
    """Per-user state directory shared by all checkouts (pipeline-run keeps its output-path locks here)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "render-qa"
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "render-qa"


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
    try:
        with open(p, "rb") as f:
            return tomllib.load(f), p.resolve().parent
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        why = " ".join(str(e).split())
        raise ConfigError(f"the config file {p} is not valid TOML ({why}); fix it or remove it, nothing was run") from None
    except OSError as e:
        raise ConfigError(f"the config file {p} cannot be read ({e.strerror or e}); nothing was run") from None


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


def state_dir() -> Path:
    return _state_dir()


def gpu_lock_setting() -> Path | None:
    """The GPU lock directory the user chose, or None. There is NO default: without the environment variable
    RENDER_QA_GPU_LOCK (non-blank) or the config key paths.gpu_lock (non-blank), no GPU lock is used and every
    job runs unlocked. A blank value counts as not set. Relative paths: see get_path."""
    v = os.environ.get("RENDER_QA_GPU_LOCK")
    if v is not None and v.strip():
        p = Path(v.strip())
        return p if p.is_absolute() else Path(os.getcwd()) / p
    data, base = _loaded()
    v = data.get("paths", {}).get("gpu_lock")
    if v is None or v is False or (isinstance(v, str) and not v.strip()):
        return None
    if not isinstance(v, str):
        raise LockSetupError(f"paths.gpu_lock in the config file must be a path string, not {type(v).__name__}")
    p = Path(v.strip())
    return p if p.is_absolute() or base is None else base / p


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
