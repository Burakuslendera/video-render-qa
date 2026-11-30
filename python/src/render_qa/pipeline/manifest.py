"""Pipeline manifest (TOML): parsing and validation. Every problem is a ``ManifestError`` with a clear message;
nothing here ever lets a bad manifest through (exit code 2 in the CLI).

Example::

    [pipeline]
    name = "clip"
    repo = "."                      # directory inside the git repository whose source tree is part of every key
    env_allow = ["MY_BACKEND_*"]    # extra variables hashed into every key (NAME or PREFIX*); see keying.BUILTIN_ENV
    env_ignore = ["OMP_*"]          # built-in keyed variables to leave out

    [[stage]]
    name = "track"
    command = ["python", "tools/track.py", "--in", "{in:clip}", "--out", "{out:track}"]
    inputs = { clip = "data/clip.npz" }
    outputs = { track = "out/track.bin" }

    [[stage]]
    name = "audit"
    command = ["python", "tools/audit.py", "{in:track}", "--json", "{out:report}"]
    inputs = { track = "out/track.bin" }
    outputs = { report = "out/audit.json" }
    gate = "report"                 # a gate-result/1 file; FAIL or NOTM in it fails the stage

    [[stage]]
    name = "render"
    command = ["node", "scripts/render.mjs", "--out", "{out:video}"]
    inputs = ["out/track.bin"]
    outputs = { video = "out/clip.mp4" }
    lock = "gpu"

``command`` is an argument list, never a shell string. ``{in:NAME}`` is replaced by the absolute path of a
declared input; ``{out:NAME}`` by a temporary name next to the declared output, which the pipeline renames
after the stage succeeded. All paths are relative to the manifest directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\*?")
PLACEHOLDER_RE = re.compile(r"\{(in|out):([^{}]+)\}")

PIPELINE_KEYS = {"name", "repo", "studio_repo", "python", "blender", "ffmpeg", "env_allow", "env_ignore",
                 "hash_undeclared", "tools"}
STAGE_KEYS = {"name", "command", "inputs", "outputs", "gate", "lock", "timeout_s", "env", "env_allow", "env_ignore",
              "hash_undeclared", "atomic", "after", "tools"}
LOCKS = ("none", "gpu")
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class ManifestError(ValueError):
    """The manifest is unusable. ``errors`` lists every problem found."""

    def __init__(self, errors: list[str] | str):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class Stage:
    name: str
    command: tuple[str, ...]
    inputs: Mapping[str, Path]          # name -> absolute path
    outputs: Mapping[str, Path]         # name -> absolute final path
    gate: str | None                    # name of the output that is a gate-result/1 document
    lock: str
    timeout_s: float | None
    env: Mapping[str, str]
    env_allow: tuple[str, ...]
    env_ignore: tuple[str, ...]
    hash_undeclared: bool
    atomic: bool
    after: tuple[str, ...]
    tools: tuple[str, ...] = ()           # programs looked up on PATH at run time and keyed by file hash
    deps: tuple[str, ...] = ()          # after + producers of the inputs (filled in by load)

    def definition(self, base: Path) -> str:
        """sha256 of everything that defines the stage (not of the files). Used by --resume."""
        def rel(p: Path) -> str:
            try:
                return p.relative_to(base).as_posix()
            except ValueError:
                return p.as_posix()
        d = {"name": self.name, "command": list(self.command),
             "inputs": {k: rel(v) for k, v in sorted(self.inputs.items())},
             "outputs": {k: rel(v) for k, v in sorted(self.outputs.items())},
             "gate": self.gate, "lock": self.lock, "timeout_s": self.timeout_s, "env": dict(sorted(self.env.items())),
             "env_allow": list(self.env_allow), "env_ignore": list(self.env_ignore), "hash_undeclared": self.hash_undeclared, "atomic": self.atomic,
             "tools": list(self.tools)}
        return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Manifest:
    path: Path
    base: Path
    name: str
    repo: Path
    studio_repo: Path | None
    python: str | None
    blender: str | None
    ffmpeg: str | None
    env_allow: tuple[str, ...]
    env_ignore: tuple[str, ...]
    hash_undeclared: bool
    stages: tuple[Stage, ...]           # in run order (dependencies first)
    sha256: str = ""
    producers: Mapping[str, str] = field(default_factory=dict)   # normalised output path -> stage name
    tools: tuple[str, ...] = ()

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(name)


def norm_path(p: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(p)))


def _expect(errors: list[str], where: str, d: Any, keys: set[str]) -> bool:
    if not isinstance(d, dict):
        errors.append(f"{where} must be a table")
        return False
    for k in d:
        if k not in keys:
            errors.append(f"{where}: unknown key {k!r} (allowed: {', '.join(sorted(keys))})")
    return True


def _str(errors: list[str], where: str, v: Any) -> str | None:
    if not isinstance(v, str) or not v.strip() or "\0" in v:
        errors.append(f"{where} must be a non-empty string")
        return None
    return v


def _bool(errors: list[str], where: str, v: Any, default: bool) -> bool:
    if v is None:
        return default
    if not isinstance(v, bool):
        errors.append(f"{where} must be true or false")
        return default
    return v


def _env_patterns(errors: list[str], where: str, v: Any) -> tuple[str, ...]:
    if v is None:
        return ()
    if not isinstance(v, list):
        errors.append(f"{where} must be an array of names")
        return ()
    out = []
    for x in v:
        if not isinstance(x, str) or not ENV_RE.fullmatch(x):
            errors.append(f"{where}: {x!r} is not a variable name (NAME or PREFIX*)")
        else:
            out.append(x)
    return tuple(out)


def _tool_names(errors: list[str], where: str, v: Any) -> tuple[str, ...]:
    if v is None:
        return ()
    if not isinstance(v, list):
        errors.append(f"{where} must be an array of program names")
        return ()
    out = []
    for x in v:
        if not isinstance(x, str) or not x or x != x.strip() or "{" in x:
            errors.append(f"{where}: {x!r} is not a program name")
        elif x not in out:
            out.append(x)
    return tuple(out)


def _list_name(x: Any) -> str:
    """Name of a file declared in array form: the path with every other character turned into ``_``."""
    if not isinstance(x, str):
        return str(x)
    n = re.sub(r"[^A-Za-z0-9_.-]+", "_", x).lstrip("._-") or "f"
    if len(n) > 64:
        n = n[:48] + "-" + hashlib.sha256(x.encode("utf-8")).hexdigest()[:8]
    return n


def _files(errors: list[str], where: str, v: Any, base: Path) -> dict[str, Path]:
    """Inputs or outputs: an array of paths (the name is the sanitised path) or a table name -> path."""
    if v is None:
        return {}
    items: list[tuple[str, Any]]
    if isinstance(v, list):
        items = [(_list_name(x), x) for x in v]
    elif isinstance(v, dict):
        items = list(v.items())
    else:
        errors.append(f"{where} must be an array of paths or a table name = path")
        return {}
    out: dict[str, Path] = {}
    seen_lower: set[str] = set()
    for name, path in items:
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            errors.append(f"{where}: bad name {name!r} (letters, digits, _ . - only)")
            continue
        if not isinstance(path, str) or not path.strip() or "\0" in path:
            errors.append(f"{where}[{name!r}] must be a non-empty path string")
            continue
        if name.lower() in seen_lower:
            errors.append(f"{where}: duplicate name {name!r}")
            continue
        seen_lower.add(name.lower())
        p = Path(path)
        out[name] = Path(os.path.realpath(p if p.is_absolute() else base / p))
    return out


def _command(errors: list[str], where: str, v: Any) -> tuple[str, ...]:
    if isinstance(v, str):
        errors.append(f"{where} must be an array of arguments, not a shell string")
        return ()
    if not isinstance(v, list) or not v:
        errors.append(f"{where} is missing or empty (an array of arguments is required)")
        return ()
    bad = [x for x in v if not isinstance(x, str) or "\0" in x]
    if bad or not v[0].strip():
        errors.append(f"{where} must be an array of strings with a non-empty program name")
        return ()
    return tuple(v)


def parse(text: str, path: Path, sha256: str = "") -> Manifest:
    """Parse and validate manifest text. Raises ManifestError."""
    path = Path(path)
    base = Path(os.path.realpath(path.parent))
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ManifestError(f"invalid TOML: {e}") from e
    errors: list[str] = []
    for k in doc:
        if k not in ("pipeline", "stage"):
            errors.append(f"unknown top-level key {k!r} (allowed: pipeline, stage)")
    pl = doc.get("pipeline", {})
    _expect(errors, "[pipeline]", pl, PIPELINE_KEYS)
    pl = pl if isinstance(pl, dict) else {}
    raw_stages = doc.get("stage")
    if not isinstance(raw_stages, list) or not raw_stages:
        errors.append("no [[stage]] entries: a pipeline needs at least one stage")
        raw_stages = []

    def opt_str(key: str) -> str | None:
        return _str(errors, f"[pipeline].{key}", pl[key]) if key in pl else None

    name = opt_str("name") or path.stem
    repo_s, studio_s = opt_str("repo"), opt_str("studio_repo")
    pl_env = _env_patterns(errors, "[pipeline].env_ignore", pl.get("env_ignore"))
    pl_allow = _env_patterns(errors, "[pipeline].env_allow", pl.get("env_allow"))
    pl_hash = _bool(errors, "[pipeline].hash_undeclared", pl.get("hash_undeclared"), False)
    pl_tools = _tool_names(errors, "[pipeline].tools", pl.get("tools"))

    stages: list[Stage] = []
    names: set[str] = set()
    for i, rs in enumerate(raw_stages):
        sname = rs.get("name") if isinstance(rs, dict) else None
        where = f"stage #{i + 1}" + (f" ({sname})" if isinstance(sname, str) else "")
        if not _expect(errors, where, rs, STAGE_KEYS):
            continue
        n = _str(errors, f"{where}: name", rs.get("name")) if "name" in rs else None
        if "name" not in rs:
            errors.append(f"{where}: name is missing")
        if n is not None:
            if not NAME_RE.fullmatch(n) or n.endswith((".", " ")):
                errors.append(f"{where}: name {n!r} must match {NAME_RE.pattern} and not end with a dot")
                n = None
            elif n.split(".")[0].upper() in WINDOWS_RESERVED:
                errors.append(f"{where}: name {n!r} is a reserved Windows device name")
                n = None
            elif n.lower() in names:
                errors.append(f"duplicate stage name {n!r}")
                n = None
            else:
                names.add(n.lower())
        if "command" not in rs:
            errors.append(f"{where}: command is missing")
        cmd = _command(errors, f"{where}: command", rs.get("command")) if "command" in rs else ()
        ins = _files(errors, f"{where}: inputs", rs.get("inputs"), base)
        outs = _files(errors, f"{where}: outputs", rs.get("outputs"), base)
        gate = rs.get("gate")
        if gate is not None and (not isinstance(gate, str) or gate not in outs):
            errors.append(f"{where}: gate {gate!r} must be the name of a declared output")
            gate = None
        lock = rs.get("lock", "none")
        if lock not in LOCKS:
            errors.append(f"{where}: lock must be one of {', '.join(LOCKS)}, got {lock!r}")
            lock = "none"
        timeout = rs.get("timeout_s")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                    or not math.isfinite(timeout) or timeout <= 0):
            errors.append(f"{where}: timeout_s must be a finite positive number")
            timeout = None
        env = rs.get("env", {})
        if not isinstance(env, dict) or any(not isinstance(k, str) or not ENV_RE.fullmatch(k) or "*" in k
                                            or not isinstance(v, str) or "\0" in v for k, v in env.items()):
            errors.append(f"{where}: env must be a table of NAME = \"value\" strings")
            env = {}
        atomic = _bool(errors, f"{where}: atomic", rs.get("atomic"), True)
        after = rs.get("after", [])
        if not isinstance(after, list) or any(not isinstance(a, str) for a in after):
            errors.append(f"{where}: after must be an array of stage names")
            after = []
        # placeholders must name declared files; every output of an atomic stage must be written via {out:...}
        used_in, used_out = set(), set()
        for tok in cmd:
            for kind, nm in PLACEHOLDER_RE.findall(tok):
                if kind == "in":
                    used_in.add(nm)
                    if nm not in ins:
                        errors.append(f"{where}: {{in:{nm}}} is not a declared input")
                else:
                    used_out.add(nm)
                    if nm not in outs:
                        errors.append(f"{where}: {{out:{nm}}} is not a declared output")
        if atomic:
            for nm in outs:
                if nm not in used_out:
                    errors.append(f"{where}: output {nm!r} is not written through {{out:{nm}}}; use it in the command "
                                  f"(atomic rename) or set atomic = false to let the command write the final path")
        if n is None:
            continue
        stages.append(Stage(n, cmd, ins, outs, gate, lock, None if timeout is None else float(timeout),
                            dict(env), _env_patterns(errors, f"{where}: env_allow", rs.get("env_allow")),
                            _env_patterns(errors, f"{where}: env_ignore", rs.get("env_ignore")),
                            _bool(errors, f"{where}: hash_undeclared", rs.get("hash_undeclared"), pl_hash),
                            atomic, tuple(after),
                            tools=tuple(dict.fromkeys((*pl_tools, *_tool_names(errors, f"{where}: tools", rs.get("tools")))))))

    producers: dict[str, str] = {}
    for s in stages:
        for nm, p in s.outputs.items():
            key = norm_path(p)
            if key in producers:
                errors.append(f"output path of {s.name}.{nm} is also an output of stage {producers[key]}")
            producers[key] = s.name
        ins = {norm_path(p) for p in s.inputs.values()}
        for nm, p in s.outputs.items():
            if norm_path(p) in ins:
                errors.append(f"stage {s.name}: output {nm!r} is also one of its inputs")
    by_name = {s.name.lower(): s for s in stages}
    for s in stages:
        for a in s.after:
            if a.lower() not in by_name:
                errors.append(f"stage {s.name}: after refers to unknown stage {a!r}")
            elif a.lower() == s.name.lower():
                errors.append(f"stage {s.name}: after refers to itself")
    if errors:
        raise ManifestError(errors)

    deps: dict[str, list[str]] = {}
    for s in stages:
        d = [by_name[a.lower()].name for a in s.after]
        for p in s.inputs.values():
            prod = producers.get(norm_path(p))
            if prod and prod not in d:
                d.append(prod)
        deps[s.name] = d
    order = _toposort(stages, deps)
    ordered = tuple(replace(s, deps=tuple(deps[s.name])) for s in order)

    def rel_repo(v: str | None) -> Path | None:
        if v is None:
            return None
        p = Path(v)
        return Path(os.path.realpath(p if p.is_absolute() else base / p))

    return Manifest(path=path, base=base, name=name, repo=rel_repo(repo_s) or base, studio_repo=rel_repo(studio_s),
                    python=opt_str("python"), blender=opt_str("blender"), ffmpeg=opt_str("ffmpeg"),
                    env_allow=pl_allow, env_ignore=pl_env, hash_undeclared=pl_hash, stages=ordered, sha256=sha256, producers=producers,
                    tools=pl_tools)


def _toposort(stages: list[Stage], deps: Mapping[str, list[str]]) -> list[Stage]:
    """Dependencies first, manifest order otherwise. A cycle is a ManifestError naming the stages in it."""
    done: list[Stage] = []
    placed: set[str] = set()
    pending = list(stages)
    while pending:
        for s in pending:
            if all(d in placed for d in deps[s.name]):
                done.append(s)
                placed.add(s.name)
                pending.remove(s)
                break
        else:
            raise ManifestError("cyclic stage dependencies among: " + ", ".join(s.name for s in pending))
    return done


def load(path: str | Path) -> Manifest:
    """Read and validate a manifest file. ManifestError for content problems, OSError for an unreadable file."""
    p = Path(path)
    data = p.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ManifestError(f"manifest is not valid UTF-8: {e}") from e
    return parse(text, p, hashlib.sha256(data).hexdigest())
