"""Where the GPU lock lives: ONE resolver, so every process on a machine takes the same folder.

Resolution order (first hit wins; identical in the engine, the studio Python tools and the studio Node scripts):

  1. arg             an explicit folder given by the caller (`--gpu-lock DIR`, `gpu-run --lock DIR`, `lock=`)
  2. env             `RENDER_QA_GPU_LOCK` (empty counts as unset)
  3. machine-config  `gpu_lock` in the per-machine config file (a JSON object), see `machine_config_path()`
  4. default         the per-user platform default, see `default_lock_path()`

Files and paths:
  machine config   Windows  %LOCALAPPDATA%\\render-qa\\machine.json        (never roams)
                   POSIX    $XDG_CONFIG_HOME/render-qa/machine.json, else ~/.config/render-qa/machine.json
  default folder   Windows  %LOCALAPPDATA%\\render-qa\\gpu.lock
                   POSIX    $XDG_STATE_HOME/render-qa/gpu.lock, else ~/.local/state/render-qa/gpu.lock
                   (macOS follows POSIX)
  machine.json     {"gpu_lock": "<absolute folder>"}   other keys are ignored

Rules:
  * Values from env and from the machine config must be absolute: a relative lock folder depends on the current
    directory, which is exactly how two processes end up with two locks. A relative value is an error, never a guess.
  * A machine config that exists but cannot be read, is not a JSON object, or has a bad `gpu_lock` is an error
    (exit 3). It is never skipped: skipping it would silently move this process to another folder.
  * The result carries its `source`, which is written to the lock owner record and to the run output.
  * Nothing is created or written here.

The studio Node implementation (scripts/gpu_lock_path.mjs) follows this file; both are tested against the same
golden vectors (python/tests/data/lock_path_vectors.json). Change one, change the other.
`python -m render_qa.lock_path` prints the resolution as JSON.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

GPU_LOCK_PATH_CONTRACT = 1          # the studio checks for this marker to know the engine has the resolver
ENV_LOCK = "RENDER_QA_GPU_LOCK"
MACHINE_CONFIG_NAME = "machine.json"
APP_DIR = "render-qa"

SRC_ARG, SRC_ENV, SRC_MACHINE, SRC_DEFAULT = "arg", "env", "machine-config", "default"
SOURCES = (SRC_ARG, SRC_ENV, SRC_MACHINE, SRC_DEFAULT)
EXPLICIT_SOURCES = (SRC_ARG, SRC_ENV)   # chosen on purpose by the caller; the others are implicit

RC_LOCK_SETUP = 3      # the lock folder cannot be resolved / created / verified (same code as "setup problem" elsewhere)
RC_LOCK_SPLIT = 76     # a live lock exists under another folder than the one this process resolved


class LockSetupError(SystemExit):
    """A lock problem that must stop the run (exit `code`): it is printed once, when it is created, and is never
    caught as a lock timeout (its code is an int; the timeout is a SystemExit with a str)."""

    def __init__(self, code: int, message: str):
        super().__init__(code)
        self.message = message
        print(f"gpu-lock: {message}", file=sys.stderr, flush=True)

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class LockSpec:
    path: Path
    source: str
    detail: str = ""      # the env variable name, the machine config file, or empty

    @property
    def explicit(self) -> bool:
        return self.source in EXPLICIT_SOURCES

    def describe(self) -> str:
        return f"{self.path} (source: {self.source}{': ' + self.detail if self.detail else ''})"

    def as_dict(self) -> dict:
        return {"path": str(self.path), "source": self.source, "detail": self.detail}


def _is_win() -> bool:
    return sys.platform == "win32"


def state_dir() -> Path:
    """Per-user state directory (the default lock and the registry of live locks live here)."""
    if _is_win():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / APP_DIR


def config_dir() -> Path:
    if _is_win():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_DIR


def machine_config_path() -> Path:
    return config_dir() / MACHINE_CONFIG_NAME


def default_lock_path() -> Path:
    return state_dir() / "gpu.lock"


def is_absolute(p: str) -> bool:
    """Absolute on every platform; on Windows a drive or UNC root is required ("\\x" and "C:x" are not absolute)."""
    if not os.path.isabs(p):
        return False
    if _is_win():
        drive, _ = os.path.splitdrive(p)
        return bool(drive)
    return True


def normalize(p: str | os.PathLike) -> Path:
    return Path(os.path.abspath(os.fspath(p)))


def same_path(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    """Path equality as the file system sees it (case-insensitive on Windows)."""
    x, y = os.path.abspath(os.fspath(a)), os.path.abspath(os.fspath(b))
    return x.lower() == y.lower() if _is_win() else x == y


def _require_absolute(value: str, what: str) -> Path:
    if not is_absolute(value):
        raise LockSetupError(RC_LOCK_SETUP, f"{what} must be an absolute folder, got {value!r}: a relative lock folder "
                             f"depends on the current directory and would split the lock between processes")
    return normalize(value)


def read_machine_config() -> tuple[Path | None, Path]:
    """(lock folder from the machine config or None, the config file path). Errors loudly on a broken file."""
    f = machine_config_path()
    try:
        text = f.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, f
    except OSError as e:
        raise LockSetupError(RC_LOCK_SETUP, f"cannot read the machine config {f}: {e}") from None
    try:
        data = json.loads(text)
    except ValueError as e:
        raise LockSetupError(RC_LOCK_SETUP, f"the machine config {f} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise LockSetupError(RC_LOCK_SETUP, f"the machine config {f} must be a JSON object")
    v = data.get("gpu_lock")
    if v is None:
        return None, f
    if not isinstance(v, str) or not v.strip():
        raise LockSetupError(RC_LOCK_SETUP, f"gpu_lock in the machine config {f} must be a non-empty string")
    return _require_absolute(v, f"gpu_lock in the machine config {f}"), f


def resolve_gpu_lock(arg: str | os.PathLike | None = None) -> LockSpec:
    """The GPU lock folder for this process and where the choice came from (see the module text)."""
    if arg is not None and os.fspath(arg) != "":
        return LockSpec(normalize(arg), SRC_ARG)
    env = os.environ.get(ENV_LOCK)
    if env:
        return LockSpec(_require_absolute(env, f"${ENV_LOCK}"), SRC_ENV, ENV_LOCK)
    cfg, f = read_machine_config()
    if cfg is not None:
        return LockSpec(cfg, SRC_MACHINE, str(f))
    return LockSpec(default_lock_path(), SRC_DEFAULT)


def main(argv=None) -> int:
    """Print the resolution as JSON: {"path", "source", "detail"} or {"error", "code"}. Exit 0 / 3."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        spec = resolve_gpu_lock(argv[0] if argv else None)
    except LockSetupError as e:
        print(json.dumps({"error": e.message, "code": e.code}))
        return int(e.code)
    print(json.dumps(spec.as_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
