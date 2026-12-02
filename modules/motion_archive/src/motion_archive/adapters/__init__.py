"""Legacy-record adapters: scan a tree, load one record into ``motion-l1/1`` arrays plus sidecar accounting.

An adapter implements ``scan(root) -> [Candidate]`` and ``load(candidate) -> LegacyRecord`` (``scan`` is called
first and remembers the root). Adapters configured in ``[import] adapters`` are ``relative/path.py:ClassName``
entries, relative to the configuration file (an absolute path is a usage error). The engine ships
``physanim-clip`` and ``reference600``; studio-specific adapters live in the target repository.
"""
from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from ..errors import ArchiveError, ConfigError, UsageError
from ..normalise import KeyMap

KINDS = ("take", "motion", "reference")
NAME_RE = re.compile(r"[a-z0-9-]+")


class AdapterError(ArchiveError):
    """One record cannot be loaded (missing sidecar, off-grid time base, ...). The command collects these and exits 1."""
    code = 1


class UntranslatedKey(AdapterError):
    """The adapter met a key it has no English name for. The message carries a hash prefix, never the key."""

    def __init__(self, name: str):
        import hashlib
        self.name = name
        super().__init__("untranslated key " + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8])


@dataclass(frozen=True)
class Candidate:
    rel_path: str                                   # relative to the named root, forward slashes
    kind: Literal["take", "motion", "reference"]


@dataclass
class MotionPart:
    label: str
    arrays: dict                                    # motion-l1/1 members: t_tick, qpos, qvel, [ctrl, act_force, contact_flags, contact_names]
    joint_names: list


@dataclass
class LegacyRecord:
    take_file: Path | None                          # copied byte for byte (kind take)
    motions: list                                   # [MotionPart]
    l0: dict                                        # l0-source/1, English keys only (model_sha256 is filled in by the importer)
    events: list                                    # events/1 entries: {kind, t_tick, fields}
    originals: list                                 # every original file: the O1 zip, the plan hashes
    key_map: dict                                   # original JSON path -> KeyMap
    value_map: dict                                 # new pointer -> {old value: new value}
    alias: str
    provenance: dict                                # partial; unknown values are null + reason
    model_xml: Path | None = None                   # model file (needed by L0; the A1 add takes it as a file)
    rig: dict | None = None                         # scene-l2/1 when the adapter can dump one (needs a model library)
    extra: dict = field(default_factory=dict)


class Adapter(Protocol):
    name: str

    def scan(self, root: Path) -> list: ...
    def load(self, c: Candidate) -> LegacyRecord: ...


def load_plugin(path_spec: str, base: Path):
    rel, sep, cls = path_spec.partition(":")
    if not sep or not cls:
        raise ConfigError("an adapter entry must look like relative/path.py:ClassName")
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise UsageError("an adapter path must be relative to the configuration file (no absolute path, no ..)")
    p = (base / rel).resolve()
    if not p.is_file():
        raise ConfigError("an adapter file does not exist")
    spec = importlib.util.spec_from_file_location("motion_archive_adapter_" + re.sub(r"\W", "_", rel), p)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:                           # plugin import failure is the plugin's error, not an internal error
        raise ConfigError(f"adapter {rel} failed to import ({type(e).__name__})") from None
    obj = getattr(mod, cls, None)
    if obj is None:
        raise ConfigError("an adapter class was not found in its file")
    inst = obj()
    if not (isinstance(getattr(inst, "name", None), str) and NAME_RE.fullmatch(inst.name)):
        raise ConfigError("an adapter needs a name matching [a-z0-9-]+")
    return inst


def resolve(name: str, cfg) -> "Adapter":
    from .physanim_clip import PhysanimClipAdapter
    from .reference600 import Reference600Adapter
    builtin = {a.name: a for a in (PhysanimClipAdapter, Reference600Adapter)}
    for spec in cfg.section("import").get("adapters", []):
        inst = load_plugin(spec, cfg.base)
        if inst.name == name:
            return inst
    if name in builtin:
        return builtin[name]()
    raise UsageError("unknown adapter name")
