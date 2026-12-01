"""``motion-archive.toml`` (shared, committed) and ``archive/.local.toml`` (per user, git-ignored).

Unknown keys are an error (exit 2). Named roots take their values from environment variables; an
undefined or empty variable is an error (exit 2) the moment the root is used. The per-user file holds the
only machine-specific values: ``[human-choice] mode`` and ``log-file`` (a path that must never be committed).
"""
from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError

CONFIG_NAME = "motion-archive.toml"
LOCAL_NAME = ".local.toml"
SCHEMA = "motion-archive-config/1"
MODES = ("terminal", "log")
NAME_RE = re.compile(r"[a-z0-9-]+")
FPS_RE = re.compile(r"[1-9][0-9]*/[1-9][0-9]*")

_T = {"str": str, "int": int, "bool": bool, "list": list, "num": (int, float), "table": dict}
# section -> key -> type tag (None: free table)
_SCHEMA: dict[str, dict[str, str] | None] = {
    "archive": {"schema": "str", "name": "str", "root": "str"},
    "roots": None,
    "gates": {"required": "list"},
    "lint": {"leak_guard_config": "str", "forbidden_words_file": "str", "private_patterns": "str"},
    "budget": {"lfs_quota_gib": "num"},
    "export": {"default_fps": "str", "lock_max_wait_s": "int"},
    "import": {"adapters": "list", "originals_zip_root": "table", "gates": "table", "applies": "table"},
    "context": {"sport": "list", "scene": "list", "camera": "list", "setting": "list", "style": "list",
                "character_profiles": "table"},
    "workflow": {"min_candidates": "int", "max_per_round": "int"},
    "human-choice": {"mode": "str", "mark": "bool"},
    "preview": {"fps": "str", "cell": "list", "default_camera": "str", "cameras": "table"},
    "generate": {"plugins": "list", "default": "str", "sweep_size": "int", "diversity": "str",
                 "gate_workers": "int"},
}
_LOCAL_SCHEMA = {"human-choice": {"mode": "str", "log-file": "str", "mark": "bool"}}

TEMPLATE = '''[archive]
schema = "motion-archive-config/1"
name = "{name}"
root = "{root}"

[gates]
required = []

[human-choice]
mode = "terminal"
mark = true
'''


def _check_table(data: dict, schema: dict, where: str) -> None:
    for sec, val in data.items():
        if sec not in schema:
            raise ConfigError(f"{where}: unknown section [{sec}]")
        spec = schema[sec]
        if not isinstance(val, dict):
            raise ConfigError(f"{where}: [{sec}] must be a table")
        if spec is None:
            continue
        for k, v in val.items():
            if k not in spec:
                raise ConfigError(f"{where}: unknown key {sec}.{k}")
            want = _T[spec[k]]
            if isinstance(v, bool) and spec[k] in ("int", "num"):
                raise ConfigError(f"{where}: {sec}.{k} has the wrong type")
            if not isinstance(v, want):
                raise ConfigError(f"{where}: {sec}.{k} has the wrong type")


@dataclass
class Config:
    path: Path                      # the motion-archive.toml file
    data: dict
    local: dict = field(default_factory=dict)

    # -- locations -------------------------------------------------------------------------------
    @property
    def base(self) -> Path:
        return self.path.parent

    @property
    def archive_dir(self) -> Path:
        return self.base / self.data["archive"]["root"]

    @property
    def catalog_dir(self) -> Path:
        return self.archive_dir / "catalog"

    @property
    def objects_dir(self) -> Path:
        return self.archive_dir / "objects" / "sha256"

    @property
    def local_path(self) -> Path:
        return self.archive_dir / LOCAL_NAME

    @property
    def name(self) -> str:
        return self.data["archive"]["name"]

    # -- values ----------------------------------------------------------------------------------
    def section(self, name: str) -> dict:
        return self.data.get(name, {})

    @property
    def required_gates(self) -> list[str]:
        return list(self.section("gates").get("required", []))

    @property
    def lfs_quota_gib(self) -> float:
        return self.section("budget").get("lfs_quota_gib", 10)

    @property
    def default_fps(self) -> dict:
        s = self.section("export").get("default_fps", "30000/1001")
        n, d = s.split("/")
        return {"num": int(n), "den": int(d)}

    def applies(self, kind: str) -> list[str]:
        t = self.section("import").get("applies", {})
        if kind not in t:
            raise ConfigError(f"import.applies has no entry for kind {kind!r}")
        return list(t[kind])

    def context_vocab(self, key: str) -> list[str]:
        return list(self.section("context").get(key, []))

    @property
    def human_mode(self) -> str:
        """Per-user ``.local.toml`` wins over the shared file; default ``terminal``."""
        m = self.local.get("human-choice", {}).get("mode") or self.section("human-choice").get("mode", "terminal")
        return m

    @property
    def mark_enabled(self) -> bool:
        if "mark" in self.local.get("human-choice", {}):
            return bool(self.local["human-choice"]["mark"])
        return bool(self.section("human-choice").get("mark", True))

    @property
    def log_file(self) -> Path | None:
        v = self.local.get("human-choice", {}).get("log-file")
        return Path(v) if v else None

    def named_root(self, name: str) -> Path:
        spec = self.section("roots").get(name)
        if not isinstance(spec, dict) or not isinstance(spec.get("env"), str):
            raise ConfigError(f"named root {name!r} is not defined in [roots]")
        val = os.environ.get(spec["env"], "")
        if not val.strip():
            raise ConfigError(f"environment variable {spec['env']} of root {name!r} is undefined or empty")
        return Path(val)

    def reload_local(self) -> None:
        self.local = load_local(self.local_path)


def load_local(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError) as e:
        raise ConfigError(f"{LOCAL_NAME}: cannot parse ({type(e).__name__})") from None
    _check_table(data, _LOCAL_SCHEMA, LOCAL_NAME)
    m = data.get("human-choice", {}).get("mode")
    if m is not None and m not in MODES:
        raise ConfigError(f"{LOCAL_NAME}: human-choice.mode must be one of {MODES}")
    return data


def load(path: Path) -> Config:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path.name}: {type(e).__name__}", code=3) from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path.name}: cannot parse TOML ({e})") from None
    _check_table(data, _SCHEMA, path.name)
    a = data.get("archive")
    if not a or a.get("schema") != SCHEMA:
        raise ConfigError(f"{path.name}: [archive] schema must be {SCHEMA!r}")
    if not isinstance(a.get("name"), str) or not NAME_RE.fullmatch(a["name"]):
        raise ConfigError(f"{path.name}: [archive] name must match [a-z0-9-]+")
    root = a.get("root", "archive")
    if not isinstance(root, str) or not root or Path(root).is_absolute() or ".." in Path(root).parts:
        raise ConfigError(f"{path.name}: [archive] root must be a relative path inside the repository")
    a.setdefault("root", "archive")
    if data.get("lint", {}).get("private_patterns", "required") not in ("required", "off"):
        raise ConfigError(f"{path.name}: lint.private_patterns must be 'required' or 'off'")
    fps = data.get("export", {}).get("default_fps")
    if fps is not None and not FPS_RE.fullmatch(fps):
        raise ConfigError(f"{path.name}: export.default_fps must be an integer fraction like 30000/1001")
    mode = data.get("human-choice", {}).get("mode")
    if mode is not None and mode not in MODES:
        raise ConfigError(f"{path.name}: human-choice.mode must be one of {MODES}")
    for g in data.get("gates", {}).get("required", []):
        if not isinstance(g, str):
            raise ConfigError(f"{path.name}: gates.required must list gate ids")
    for kind, ids in data.get("import", {}).get("applies", {}).items():
        if kind not in ("take", "motion", "reference") or not isinstance(ids, list):
            raise ConfigError(f"{path.name}: import.applies has a bad entry")
    for k, spec in data.get("roots", {}).items():
        if not isinstance(spec, dict) or set(spec) != {"env"} or not isinstance(spec["env"], str):
            raise ConfigError(f"{path.name}: root {k!r} must be {{ env = \"NAME\" }}")
    cfg = Config(path=path, data=data)
    cfg.reload_local()
    return cfg


def discover(archive: str | None = None, cwd: Path | None = None) -> Path:
    """``--archive DIR`` > ``$MOTION_ARCHIVE`` > the nearest ``motion-archive.toml`` from the current
    folder up to the repository root. DIR is the folder that holds ``motion-archive.toml``."""
    chosen = archive or os.environ.get("MOTION_ARCHIVE")
    if chosen:
        p = Path(chosen) / CONFIG_NAME
        if not p.is_file():
            raise ConfigError(f"no {CONFIG_NAME} in the given archive location")
        return p
    d = Path(cwd or Path.cwd()).resolve()
    for cand in [d, *d.parents]:
        p = cand / CONFIG_NAME
        if p.is_file():
            return p
        if (cand / ".git").exists():
            break
    raise ConfigError(f"no {CONFIG_NAME} found (use --archive, $MOTION_ARCHIVE or run inside the repository)")


def render_template(name: str, root: str) -> str:
    return TEMPLATE.format(name=name, root=root)


def write_local(path: Path, data: dict) -> None:
    """Rewrite ``.local.toml`` (tiny fixed schema, written by hand to avoid a TOML writer dependency)."""
    lines = []
    hc = data.get("human-choice", {})
    if hc:
        lines.append("[human-choice]")
        if "mode" in hc:
            lines.append(f'mode = "{hc["mode"]}"')
        if "log-file" in hc:
            if "'" in str(hc["log-file"]) or "\n" in str(hc["log-file"]):
                raise ConfigError("the decisions file path may not contain a quote or a line break")
            lines.append("log-file = '" + str(hc["log-file"]) + "'")
        if "mark" in hc:
            lines.append("mark = " + ("true" if hc["mark"] else "false"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
