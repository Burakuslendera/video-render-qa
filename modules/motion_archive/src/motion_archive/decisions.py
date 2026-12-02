"""Per-user human-choice configuration: ``decisions init <path>`` and ``config set/get``.

The decisions file is chosen by the user. There is no default file name. Its path is stored only in the
git-ignored ``archive/.local.toml`` (a personal path must never be committed).
"""
from __future__ import annotations

from pathlib import Path

from . import human
from .config import MODES, Config, load_local, write_local
from .errors import ConfigError, UsageError
from .repo import inside_worktree_unignored, toplevel

KEYS = ("human-choice.mode", "human-choice.log-file", "human-choice.mark")


def _store(cfg: Config, updates: dict) -> None:
    data = load_local(cfg.local_path)
    hc = dict(data.get("human-choice", {}))
    hc.update(updates)
    write_local(cfg.local_path, {"human-choice": hc})
    cfg.reload_local()


def set_log_file(cfg: Config, path: str, *, create: bool = False, switch_mode: bool = True) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    if create and not p.exists():
        if not p.parent.is_dir():
            raise ConfigError("the folder of the decisions file does not exist")
        p.write_text("", encoding="utf-8")
    if not p.is_file():
        raise ConfigError("the decisions file does not exist (create it first or pass --create)")
    if inside_worktree_unignored(toplevel(cfg.base), p):
        raise ConfigError("the decisions file is inside the repository work tree and not ignored; "
                          "keep it outside the repository")
    upd: dict = {"log-file": str(p)}
    if switch_mode:
        upd["mode"] = "log"
    _store(cfg, upd)
    return p


def config_set(cfg: Config, key: str, value: str) -> None:
    if key == "human-choice.log-file":
        set_log_file(cfg, value, switch_mode=False)
    elif key == "human-choice.mode":
        if value not in MODES:
            raise ConfigError("human-choice.mode must be 'terminal' or 'log'")
        if value == "log" and cfg.log_file is None:
            raise ConfigError(human.UNSET_MESSAGE)
        _store(cfg, {"mode": value})
    elif key == "human-choice.mark":
        if value not in ("true", "false"):
            raise ConfigError("human-choice.mark must be true or false")
        _store(cfg, {"mark": value == "true"})
    else:
        raise ConfigError("unknown key; settable keys: " + ", ".join(KEYS))


def config_get(cfg: Config, key: str) -> str:
    if key == "human-choice.mode":
        return cfg.human_mode
    if key == "human-choice.mark":
        return "true" if cfg.mark_enabled else "false"
    if key == "human-choice.log-file":
        if cfg.log_file is None:
            raise ConfigError(human.UNSET_MESSAGE)
        return str(cfg.log_file)
    raise ConfigError("unknown key; readable keys: " + ", ".join(KEYS))
