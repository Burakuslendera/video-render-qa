"""provenance: write and read ``run.json`` and assert that the running tools match the recorded ones.

``run.json`` (schema ``run-provenance/1``) records what produced an output: the sha256 of every input and
output file, lock-file hashes, a display command line plus the sha256 of the unsanitised command (``command_sha256``), tool versions (Python, numpy, MuJoCo, mujoco-warp,
warp-lang, ffmpeg, Node, render_qa, optionally Blender), the git state of the engine repository (and of a
studio repository when given) with a hash of the source tree including uncommitted content, and the platform.
Every tool that could not be measured is ``null`` AND has an explicit reason in ``tool_notes``.

``check`` compares a record with the running environment and returns a ``gate-result/1`` document built with
``render_qa.gates``:

* P01 MuJoCo version: recorded != running is FAIL (exit 1). Any side that cannot be measured is NOTM (never a
  pass); neither side has MuJoCo: SKIP with a note. Use ``--python PATH`` to read the versions from the
  interpreter that runs the physics.
* P02 other tool versions: a difference is WARN; a recorded tool that cannot be measured now (including a
  requested ``--blender`` that fails) is NOTM.
* P03 git (engine, and studio when recorded): dirty tree, another commit or other source-tree content is WARN;
  a repository on one side only is NOTM; no repository on either side is SKIP.
* P04 input hashes, P05 output hashes: a changed or unreadable file is FAIL; a recorded file that was not
  re-hashed is NOTM; nothing recorded and nothing given is SKIP.
* P06 lock files: a changed lock file is WARN; a recorded one that is missing now is NOTM.

``digest`` is the sha256 of the deterministic part of a record: inputs, ``command_sha256``, tools, lock
hashes, repository commits, dirty flags and source-tree hashes, platform identity (OS and machine). Outputs,
timestamps and notes are not part of it. Two records of the same inputs, command, tools and source tree have
equal digests, and uncommitted changes change it, so it is safe as a cache key (``cacheable`` is false when a
repository is missing).

Exit codes of the CLI follow ``render_qa.gates``: 0 PASS/WARN, 1 FAIL/NOTM, 2 usage or bad record, 3 I/O or a
requested tool that cannot be measured, 4 internal error.

Cross-platform: pathlib only, LF line endings, ASCII-only JSON, no absolute paths in the record.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import uuid
from importlib import metadata as _md
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from . import __version__, gates
from .blender_run import kill_tree
from .winjob import popen_in_job
from .config import guard as _config_guard

SCHEMA = "run-provenance/1"
TOOL = "provenance"
GIT_TIMEOUT = 60
VERSION_TIMEOUT = 20
TOOL_KEYS = ("python", "numpy", "mujoco", "mujoco_warp", "warp_lang", "ffmpeg", "blender", "node", "render_qa")
PY_KEYS = ("python", "numpy", "mujoco", "mujoco_warp", "warp_lang")
_DIST = {"numpy": "numpy", "mujoco": "mujoco", "mujoco_warp": "mujoco-warp", "warp_lang": "warp-lang"}
LOCK_CANDIDATES = ("uv.lock", "requirements.lock", "python/uv.lock", "modules/physanim/uv.lock")
STATE_DIRS = (".pipeline",)  # never counted as uncommitted source
_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/|~)")

_PY_SCRIPT = "\n".join([
    "import json, platform",
    "from importlib import metadata as m",
    "def v(n):",
    "    try:",
    "        return m.version(n)",
    "    except m.PackageNotFoundError:",
    "        return None",
    "print(json.dumps({'python': platform.python_version(), 'numpy': v('numpy'), 'mujoco': v('mujoco'),"
    " 'mujoco_warp': v('mujoco-warp'), 'warp_lang': v('warp-lang')}))",
])


class ProvenanceError(ValueError):
    """Bad usage or a record that does not follow run-provenance/1 (exit 2)."""


class ToolProbeError(OSError):
    """A tool that was explicitly requested could not be measured (exit 3)."""


# ---------------------------------------------------------------- names and command line

def normalize_name(name: str) -> str:
    """Input/output name: forward slashes, lower case, relative. Absolute names and '..' are rejected."""
    n = str(name).replace("\\", "/").strip()
    while n.startswith("./"):
        n = n[2:]
    if not n or _ABS_RE.match(n) or ".." in n.split("/"):
        raise ProvenanceError(f"bad input name {name!r}: must be a relative name without '..'")
    return n.lower()


def _base(s: str) -> str:
    parts = [p for p in re.split(r"[\\/]+", s) if p]
    return parts[-1] if parts else s


_ABS_VALUE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_PATH_START = re.compile(r"^(?:\.\.?[\\/]|~|file:|[A-Za-z]:)", re.I)
_NAME_KEY = re.compile(r"^[^\\/:]+$")


def _norm(p: str) -> str:
    p = p.replace("\\", "/").rstrip("/")
    return p.casefold() if sys.platform == "win32" else p


def _is_real_path(v: str) -> bool:
    """Only real path-like tokens are touched: absolute, `./` `../` `~` `file:` or drive prefixed, containing a
    backslash, or existing on disk. A value such as 30000/1001, 3/4, scale=iw/2:ih/2 or 2026/11/29 is not one."""
    if not v:
        return False
    return bool(_ABS_VALUE.match(v) or _PATH_START.match(v) or "\\" in v or os.path.exists(v))


def _display_value(v: str) -> str:
    """Display form of one value: a real path is reduced to its file name; a home directory becomes `~`;
    an absolute or climbing path without a file extension (a directory, whose name may be a user name)
    becomes `<dir>`. Used for the readable `command` only, never for the cache key."""
    if not _is_real_path(v):
        return v
    absolute = bool(_ABS_VALUE.match(v)) or v.lower().startswith("file:")
    v = re.sub(r"^file:/*", "", v, flags=re.I)
    v = re.sub(r"^[A-Za-z]:(?![\\/])", "", v)  # drive-relative: the drive letter goes too
    home = _norm(str(Path.home()))
    if re.fullmatch(r"~[^\\/]*", v) or _norm(v) == home or _norm("/" + v) == home:
        return "~"
    base = _base(v)
    if (absolute or v.startswith("..")) and ("." not in base or base in (".", "..")):
        return "<dir>"
    return base


def _map_token(arg: str, fn) -> str:
    """Apply ``fn`` to the value part of a token: glued short option (-iPATH), --opt=VALUE, NAME=VALUE or the token."""
    m = re.match(r"^(-[A-Za-z])(.+)$", arg)
    if m and not arg.startswith("--") and _is_real_path(m.group(2)):
        return m.group(1) + fn(m.group(2))
    k, sep, v = arg.partition("=")
    if sep and _NAME_KEY.match(k):
        return f"{k}={fn(v)}"
    return fn(arg)


def _tool_name(argv0: str) -> str:
    head = _base(str(argv0))
    for suf in (".py", ".exe"):
        if head.lower().endswith(suf):
            head = head[: -len(suf)]
    return head


def _argv_tokens(argv: Sequence[str]) -> list[str]:
    """Raw arguments after argv[0], without the run.json path (``-o/--out``: not an input of the run)."""
    out: list[str] = []
    skip = False
    for a in (str(x) for x in argv[1:]):
        if skip:
            skip = False
        elif a in ("-o", "--out"):
            skip = True
        elif a.startswith("--out=") or (a.startswith("-o") and not a.startswith("--") and len(a) > 2):
            continue
        else:
            out.append(a)
    return out


def sanitize_command(argv: Sequence[str]) -> list[str]:
    """Readable command for display: tool name plus the arguments with real paths reduced (see
    ``_display_value``). It is NOT the cache key: see ``command_key``."""
    if not argv:
        return []
    return [_tool_name(argv[0])] + [_map_token(a, _display_value) for a in _argv_tokens(argv)]


def _abs_string(v: str) -> str | None:
    """The value as a forward-slash absolute path string, or None when it is not an absolute path."""
    if v.lower().startswith("file:"):
        v = re.sub(r"^file:(//)?", "", v, flags=re.I)
        if re.match(r"^/[A-Za-z]:", v):
            v = v[1:]
    if _ABS_VALUE.match(v):
        return v.replace("\\", "/")
    return None


def _canon(p: str) -> str:
    """One spelling of a path for the key (#46 item 4): symlinks, 8.3 short names and ``..`` resolved with
    ``os.path.realpath``, forward slashes, and the whole path case-folded on Windows. Two spellings of one file
    get one key; a spurious miss between spellings is gone, and nothing distinct is merged (realpath, not a
    lexical ``..`` collapse, so ``a/../b`` is not taken for ``b`` when ``a`` is a link)."""
    r = os.path.realpath(p).replace("\\", "/")
    if len(r) > 1:
        r = r.rstrip("/") or "/"
    return r.casefold() if sys.platform == "win32" else r


def _key_value(v: str, root: Path | None) -> str:
    s = _abs_string(v)
    if s is None:
        # a relative path-like token (``./a/../b``, ``sub\x``, an existing relative file) is keyed like an absolute
        # one: resolved against the working directory, then made root-relative. ``~...`` stays as written.
        if v.startswith("~") or not _is_real_path(v):
            return v
        s = v
    s = _canon(s)
    if root is not None:
        r = _canon(str(root))
        if s == r:
            return "."
        if s.startswith(r.rstrip("/") + "/"):
            return s[len(r.rstrip("/")) + 1:]
    return "abs:" + s


def command_key(argv: Sequence[str], root: Path | None = None, *, verbatim: bool = False) -> str:
    """sha256 of the UNsanitised argv with absolute paths made relative to ``root`` (the repository or work root).
    Nothing readable is stored: only this hash. Different fps, ratios or config paths give different keys.

    ``verbatim=True`` is for an external command that is only run (pipeline stages): nothing is dropped
    (``-o`` / ``--out`` values are part of the key, ``s -o a.mp4`` and ``s -o b.mp4`` differ) and argv[0] keeps
    its directory. The default form drops the run.json path, which only makes sense for provenance's own argv."""
    if not argv:
        return hashlib.sha256(b"[]").hexdigest()
    if verbatim:
        toks = [_key_value(str(argv[0]), root)] + [_map_token(str(a), lambda v: _key_value(v, root)) for a in argv[1:]]
    else:
        toks = [_tool_name(argv[0])] + [_map_token(a, lambda v: _key_value(v, root)) for a in _argv_tokens(argv)]
    return hashlib.sha256(json.dumps(toks, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


def env_fingerprint(env: Mapping[str, str | None]) -> str:
    """sha256 of an environment slice: ``{NAME: value or None}``. ``None`` (unset) differs from ``""`` (empty).
    Only this hash is stored, never a value."""
    items = {str(k): (None if v is None else str(v)) for k, v in env.items()}
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode("ascii")).hexdigest()


def parse_files(specs: Sequence[str | Path]) -> dict[str, Path]:
    """``NAME=PATH`` or ``PATH`` (the name is then the file name). Names are normalised; duplicates are an error."""
    out: dict[str, Path] = {}
    for s in specs:
        s = str(s)
        name, sep, p = s.partition("=")
        if sep and name and not Path(s).exists():
            path = Path(p)
        else:
            path, name = Path(s), Path(s).name
        key = normalize_name(name)
        if key in out:
            raise ProvenanceError(f"duplicate name {key!r}; use NAME=PATH to disambiguate")
        out[key] = path
    return out


parse_inputs = parse_files


def hash_files(files: Mapping[str, str | Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, p in files.items():
        key = normalize_name(name)
        if key in out:
            raise ProvenanceError(f"duplicate name {key!r} after normalisation")
        out[key] = gates.sha256_file(p)
    return dict(sorted(out.items()))


hash_inputs = hash_files


# ---------------------------------------------------------------- probing tools

def _probe(cmd: Sequence[str], timeout: float = VERSION_TIMEOUT, cwd: str | Path | None = None) -> str:
    """Run a short query command; a timeout ends the whole process tree. Raises ToolProbeError."""
    try:
        p, job, _mode = popen_in_job([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     cwd=None if cwd is None else str(cwd))
    except OSError as e:
        raise ToolProbeError(f"{_base(str(cmd[0]))}: cannot start ({type(e).__name__})") from e
    try:
        out, _err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(p, job)
        try:
            p.communicate(timeout=10)
        except Exception:
            pass
        raise ToolProbeError(f"{_base(str(cmd[0]))}: timed out after {timeout:g} s") from None
    finally:
        if job is not None:
            job.close()
    if p.returncode != 0:
        raise ToolProbeError(f"{_base(str(cmd[0]))}: exit code {p.returncode}")
    return out


def dist_version(dist: str) -> str | None:
    try:
        return _md.version(dist)
    except _md.PackageNotFoundError:
        return None


def probe_python(exe: str | Path) -> dict[str, str | None]:
    """Versions of python / numpy / mujoco / mujoco-warp / warp-lang as installed for another interpreter
    (package metadata only: nothing is imported, no GPU is touched)."""
    out = _probe([str(exe), "-I", "-c", _PY_SCRIPT])
    try:
        data = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        raise ToolProbeError("python: could not parse the version query output") from e
    return {k: (data.get(k) if isinstance(data.get(k), str) else None) for k in PY_KEYS}


def ffmpeg_version(exe: str = "ffmpeg") -> str | None:
    out = _probe([exe, "-version"])
    m = re.search(r"^ffmpeg version (\S+)", out, re.M)
    if m:
        return m.group(1)
    raise ToolProbeError("ffmpeg: could not parse the version")


def node_version(exe: str = "node") -> str | None:
    out = _probe([exe, "--version"]).strip().splitlines()
    if out and out[0].strip():
        return out[0].strip()
    raise ToolProbeError("node: empty version output")


def blender_version(exe: str | Path) -> str:
    out = _probe([str(exe), "--version"])
    m = re.search(r"^Blender\s+(\S+)", out, re.M)
    if not m:
        raise ToolProbeError("blender: could not parse the version")
    return m.group(1)


def tool_versions(blender: str | Path | None = None, ffmpeg: str | None = None,
                  python: str | Path | None = None) -> tuple[dict, dict, dict]:
    """Return ``(tools, notes, errors)``. ``tools`` maps every key of TOOL_KEYS to a version or None. ``notes``
    gives a reason for every None. ``errors`` lists tools that were explicitly requested (``blender``,
    ``ffmpeg``, ``python`` = the five interpreter keys) but could not be measured."""
    tools: dict[str, str | None] = dict.fromkeys(TOOL_KEYS)
    notes: dict[str, str] = {}
    errors: dict[str, str] = {}
    tools["render_qa"] = __version__
    if python:
        try:
            tools.update(probe_python(python))
        except ToolProbeError as e:
            for k in PY_KEYS:
                errors[k] = str(e)
        where = "the --python interpreter"
    else:
        tools["python"] = platform.python_version()
        for k, dist in _DIST.items():
            tools[k] = dist_version(dist)
        where = "this interpreter (pass --python PATH to read another one)"
    for k in PY_KEYS:
        if tools[k] is None and k not in errors:
            notes[k] = f"not installed in {where}"
    try:
        tools["ffmpeg"] = ffmpeg_version(ffmpeg or "ffmpeg")
    except ToolProbeError as e:
        if ffmpeg:
            errors["ffmpeg"] = str(e)
        else:
            notes["ffmpeg"] = f"not measured: {e}"
    try:
        tools["node"] = node_version()
    except ToolProbeError as e:
        notes["node"] = f"not measured: {e}"
    if blender:
        try:
            tools["blender"] = blender_version(blender)
        except ToolProbeError as e:
            errors["blender"] = str(e)
    else:
        notes["blender"] = "not requested (pass --blender)"
    for k, msg in errors.items():
        notes[k] = f"unmeasured: {msg}"
    return tools, notes, errors


def platform_info() -> dict[str, str]:
    """Stable identity: OS and machine (no kernel release, which changes on every update)."""
    return {"system": platform.system(), "machine": platform.machine()}


# ---------------------------------------------------------------- git

def _git(args: Sequence[str], cwd: Path) -> bytes | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, cwd=str(cwd), timeout=GIT_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_root(repo: str | Path | None = None) -> Path | None:
    out = _git(["rev-parse", "--show-toplevel"], Path(repo) if repo else Path.cwd())
    if not out or not out.strip():
        return None
    return Path(out.decode("utf-8", "replace").strip())


def _rel_posix(root: Path, p: str | Path) -> str | None:
    try:
        rel = Path(p).resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return None
    return PurePosixPath(*rel.parts).as_posix() if rel.parts else None


def _is_tracked(root: Path, p: str | Path) -> bool:
    rel = _rel_posix(root, p)
    return rel is not None and _git(["ls-files", "--error-unmatch", "--", f":(literal){rel}"], root) is not None


def _excludes(root: Path, exclude: Sequence[str | Path]) -> list[str]:
    """Literal exclude pathspecs (no glob magic: a file called ``gen[a-z].txt`` hides only itself) for untracked
    paths only: a tracked file is never excluded, so a real source change cannot be hidden. One git call
    decides which of the paths hold tracked files."""
    specs = [f":(exclude,literal){d}" for d in STATE_DIRS]
    rels = [r for r in (_rel_posix(root, e) for e in exclude) if r is not None]
    tracked: set[str] = set()
    if rels:
        out = _git(["ls-files", "-z", "--", *[f":(literal){r}" for r in rels]], root)
        names = [n for n in (out or b"").decode("utf-8", "surrogateescape").split("\0") if n]
        for r in rels:
            if any(n == r or n.startswith(r + "/") for n in names):
                tracked.add(r)
    for rel in rels:
        if rel not in tracked:
            specs.append(f":(exclude,literal){rel}")
    return specs


def git_state(repo: str | Path | None = None, exclude: Sequence[str | Path] = ()) -> dict[str, Any]:
    """Git state of the repository containing ``repo`` (default: current directory).

    ``commit``: HEAD or None outside a repository. ``dirty``: modified or staged tracked files or untracked
    files that are not ignored (``.gitignore`` is respected); the paths in ``exclude`` and ``.pipeline/``
    are left out so writing run.json never dirties the tree. ``tree_hash``: sha256 over the HEAD tree id,
    the bytes of ``git diff HEAD`` and the name and content hash of every untracked file.
    """
    none = {"commit": None, "dirty": None, "tree_hash": None}
    root = git_root(repo)
    if root is None:
        return none
    ids = _git(["rev-parse", "HEAD", "HEAD^{tree}"], root)
    parts = ids.decode().split() if ids else []
    if len(parts) != 2:
        return none
    commit_s, tree_s = parts
    spec = ["--", ".", *_excludes(root, exclude)]
    diff = _git(["diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv", *spec], root)
    names = _git(["ls-files", "--others", "--exclude-standard", "-z", *spec], root)
    if diff is None or names is None:
        return {"commit": commit_s, "dirty": None, "tree_hash": None}
    h = hashlib.sha256(diff)
    untracked = sorted(n for n in names.decode("utf-8", "surrogateescape").split("\0") if n)
    for n in untracked:
        p = root / n
        try:
            fh = gates.sha256_file(p) if p.is_file() else "not-a-file"
        except OSError:
            fh = "unreadable"
        h.update(f"\0{n}\0{fh}\n".encode("utf-8", "surrogateescape"))
    dirty = bool(diff) or bool(untracked)
    content = h.hexdigest() if dirty else ""
    tree_hash = hashlib.sha256(f"{tree_s}\n{content}".encode("ascii")).hexdigest()
    return {"commit": commit_s, "dirty": dirty, "tree_hash": tree_hash}


def discover_locks(root: Path | None, extra: Mapping[str, str | Path] | None = None) -> dict[str, str]:
    """sha256 of the known lock files under the repository root (relative posix names) plus ``extra``."""
    out: dict[str, str] = {}
    if root is not None:
        for rel in LOCK_CANDIDATES:
            p = root / rel
            if p.is_file():
                out[rel] = gates.sha256_file(p)
    if extra:
        out.update(hash_files(extra))
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- collecting

def measure_running(*, blender=None, ffmpeg=None, python=None, repo=None, studio_repo=None,
                    locks: Mapping[str, str | Path] | None = None, exclude: Sequence[str | Path] = ()) -> dict:
    """The running environment in record shape (plus ``tool_errors`` for requested tools that failed)."""
    tools, notes, errors = tool_versions(blender, ffmpeg, python)
    repos = {"engine": git_state(repo, exclude)}
    if studio_repo:
        repos["studio"] = git_state(studio_repo, exclude)
    return {"tools": tools, "tool_notes": notes, "tool_errors": errors, "repos": repos,
            "locks": discover_locks(git_root(repo), locks)}


def collect(inputs: Mapping[str, str | Path] | None = None, *, outputs: Mapping[str, str | Path] | None = None,
            locks: Mapping[str, str | Path] | None = None, command: Sequence[str] | None = None,
            blender: str | Path | None = None, ffmpeg: str | None = None, python: str | Path | None = None,
            repo: str | Path | None = None, studio_repo: str | Path | None = None,
            exclude: Sequence[str | Path] = (), no_command: bool = False,
            verbatim_command: bool = False, env: Mapping[str, str | None] | None = None,
            implicit: Mapping[str, str] | None = None, running: Mapping[str, Any] | None = None) -> dict:
    """Build a record for the running environment. ``command`` defaults to ``sys.argv`` (sanitised).
    Raises ToolProbeError when an explicitly requested tool cannot be measured.

    Extra keys for callers that run an external command (pipeline-run); all are optional and, when absent, the
    record and its digest are exactly what they were before:

    * ``verbatim_command``: key the command without dropping ``-o`` / ``--out`` (see ``command_key``).
    * ``env``: an allow-listed environment slice (``{NAME: value or None}``); stored as ``env_sha256`` and part
      of the digest.
    * ``implicit``: ``{name: hash string}`` of things the command reads without declaring them (an interpreter,
      an undeclared file whose content was hashed); stored as ``implicit`` and part of the digest.
    * ``running``: an environment already measured with ``measure_running`` (the tools are then not probed
      again); the caller owns the exclusions it used."""
    argv = sys.argv if command is None else command
    root = git_root(repo)
    for name, op in (outputs or {}).items():
        if root is not None and _is_tracked(root, op):
            raise ProvenanceError(f"output {name!r} is a tracked file: excluding it would hide a source change")
    exclude = [*exclude, *(outputs or {}).values()]  # declared untracked outputs are hashed under "outputs"
    run = running if running is not None else measure_running(
        blender=blender, ffmpeg=ffmpeg, python=python, repo=repo, studio_repo=studio_repo, locks=locks,
        exclude=exclude)
    if run["tool_errors"]:
        raise ToolProbeError("; ".join(sorted(set(run["tool_errors"].values()))))
    rec = {
        "schema": SCHEMA,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [] if no_command else sanitize_command(argv),
        "command_sha256": command_key(argv, root or Path.cwd(), verbatim=verbatim_command),
        "inputs": hash_files(inputs or {}),
        "outputs": hash_files(outputs or {}),
        "locks": run["locks"],
        "tools": run["tools"],
        "tool_notes": run["tool_notes"],
        "repos": run["repos"],
        "platform": platform_info(),
    }
    if env is not None:
        rec["env_sha256"] = env_fingerprint(env)
    if implicit:
        rec["implicit"] = dict(sorted((str(k), str(v)) for k, v in implicit.items()))
    rec["cacheable"] = is_cacheable(rec["repos"])
    rec["digest"] = digest(rec)
    return rec


def is_cacheable(repos: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when every repository has a source-tree hash. It does not mean the tree is clean: uncommitted
    content is inside the hash, so a dirty run has a valid key but is only a preliminary result."""
    return all(r.get("tree_hash") for r in repos.values())


def digest(rec: Mapping[str, Any]) -> str:
    """sha256 of the deterministic part of a record (see the module docstring)."""
    repos = {k: {"commit": r.get("commit"), "dirty": r.get("dirty"), "tree_hash": r.get("tree_hash")}
             for k, r in (rec.get("repos") or {}).items()}
    plat = rec.get("platform") or {}
    part = {"inputs": rec.get("inputs", {}), "command_sha256": rec.get("command_sha256"), "tools": rec.get("tools", {}),
            "cacheable": rec.get("cacheable"),
            "locks": rec.get("locks", {}), "repos": repos,
            "platform": {"system": plat.get("system"), "machine": plat.get("machine")}}
    if rec.get("env_sha256") is not None:  # only when present: records written before it keep their digest
        part["env_sha256"] = rec["env_sha256"]
    if rec.get("implicit"):
        part["implicit"] = rec["implicit"]
    text = json.dumps(part, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# ---------------------------------------------------------------- read / write

def validate_record(rec: Any) -> dict:
    if not isinstance(rec, Mapping):
        raise ProvenanceError("run.json is not an object")
    if rec.get("schema") != SCHEMA:
        raise ProvenanceError(f"schema must be {SCHEMA!r}, got {rec.get('schema')!r}")
    for key, typ in (("inputs", Mapping), ("tools", Mapping), ("repos", Mapping), ("command", list)):
        if not isinstance(rec.get(key), typ):
            raise ProvenanceError(f"{key!r} is missing or has the wrong type")
    if not isinstance(rec["repos"].get("engine"), Mapping):
        raise ProvenanceError("repos.engine is missing")
    for sect in ("inputs", "outputs", "locks"):
        for name, h in (rec.get(sect) or {}).items():
            if not isinstance(h, str) or not h:
                raise ProvenanceError(f"{sect}[{name!r}] must be a hash string")
    if not isinstance(rec.get("command_sha256"), str):
        raise ProvenanceError("'command_sha256' is missing")
    if rec.get("env_sha256") is not None and not isinstance(rec["env_sha256"], str):
        raise ProvenanceError("'env_sha256' must be a hash string")
    imp = rec.get("implicit")
    if imp is not None and (not isinstance(imp, Mapping) or
                            any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in imp.items())):
        raise ProvenanceError("'implicit' must map names to hash strings")
    if rec.get("cacheable") is not is_cacheable(rec["repos"]):
        raise ProvenanceError("cacheable does not match the recorded repositories (edited by hand?)")
    if not isinstance(rec.get("digest"), str) or rec["digest"] != digest(rec):
        raise ProvenanceError("digest does not match the record content (edited by hand?)")
    return dict(rec)


def write(path: str | Path, rec: Mapping[str, Any]) -> None:
    validate_record(rec)
    text = json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    p = Path(path)
    # unique per call (pid, thread, random): two threads or two calls on one path never share a temp file
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())        # the content is on disk before the rename makes it the record
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


def read(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise ProvenanceError(f"invalid JSON: {e}") from e
    return validate_record(data)


# ---------------------------------------------------------------- checking

def _g(gid, name, status, value=None, threshold=None, detail=None):
    return gates.make_gate(gid, name, status, value, threshold, None, detail)


def _unknown(v: Any) -> bool:
    return isinstance(v, str) and v.strip().lower() in ("", "unknown")


def _gate_mujoco(rec: Mapping, running: Mapping) -> dict:
    name = "MuJoCo version matches the record"
    rm, nm = rec["tools"].get("mujoco"), running["tools"].get("mujoco")
    err = (running.get("tool_errors") or {}).get("mujoco")
    notes = {"recorded": (rec.get("tool_notes") or {}).get("mujoco"),
             "running": (running.get("tool_notes") or {}).get("mujoco")}
    notes = {k: v for k, v in notes.items() if v}
    val = {"recorded": rm, "running": nm}
    if err:
        return _g("P01", name, gates.NOTM, val, "recorded == running", {"error": err})
    if _unknown(rm) or _unknown(nm):
        return _g("P01", name, gates.NOTM, val, "recorded == running", {"note": "a version is unknown", **notes})
    if rm is None and nm is None:
        return _g("P01", name, gates.SKIP, None, "recorded == running",
                  {"note": "MuJoCo is not recorded and not installed", **notes})
    if rm is None or nm is None:
        return _g("P01", name, gates.NOTM, val, "recorded == running",
                  {"note": "one side has no MuJoCo version to compare (pass --python PATH?)", **notes})
    return _g("P01", name, gates.PASS if rm == nm else gates.FAIL, val, "recorded == running")


def _gate_tools(rec: Mapping, running: Mapping) -> dict:
    tr, tn = rec["tools"], running["tools"]
    errs = running.get("tool_errors") or {}
    diffs: dict[str, Any] = {}
    unmeasured: dict[str, str] = {}
    for k in sorted(set(tr) | set(tn)):
        if k == "mujoco":
            continue
        a, b = tr.get(k), tn.get(k)
        if k in errs:
            unmeasured[k] = errs[k]
        elif a is None and b is None:
            continue
        elif b is None:
            unmeasured[k] = "recorded, but not measured in this run"
        elif a != b:
            diffs[k] = {"recorded": a, "running": b}
    status = gates.NOTM if unmeasured else (gates.WARN if diffs else gates.PASS)
    detail = {"unmeasured": unmeasured} if unmeasured else None
    return _g("P02", "other tool versions match the record", status, diffs or None, "recorded == running", detail)


def _repo_status(r: Mapping, n: Mapping | None) -> tuple[str, list[str]]:
    if n is None:
        return gates.NOTM, ["this repository was not given to check (--repo / --studio-repo)"]
    rc, nc = r.get("commit"), n.get("commit")
    if rc is None and nc is None:
        return gates.SKIP, ["no repository on either side"]
    if rc is None:
        return gates.NOTM, ["the record has no commit: the code version cannot be verified"]
    if nc is None:
        return gates.NOTM, ["no git repository at the working directory"]
    notes = []
    if r.get("dirty"):
        notes.append("the record was made on a dirty tree")
    if n.get("dirty"):
        notes.append("the running tree is dirty")
    if rc != nc:
        notes.append("the running commit differs from the recorded one")
    elif r.get("tree_hash") is None or n.get("tree_hash") is None:
        return gates.NOTM, ["the source tree could not be hashed on at least one side"]
    elif r.get("tree_hash") != n.get("tree_hash"):
        notes.append("the source tree content differs from the recorded one")
    return (gates.WARN if notes else gates.PASS), notes


def _gate_git(rec: Mapping, running: Mapping) -> dict:
    order = {gates.SKIP: 0, gates.PASS: 1, gates.WARN: 2, gates.NOTM: 3}
    worst, per, notes = gates.SKIP, {}, {}
    for name, r in sorted(rec["repos"].items()):
        n = (running.get("repos") or {}).get(name)
        st, nt = _repo_status(r, n)
        per[name] = {"recorded_commit": r.get("commit"), "running_commit": (n or {}).get("commit"),
                     "recorded_dirty": r.get("dirty"), "running_dirty": (n or {}).get("dirty"),
                     "status": st}
        if nt:
            notes[name] = nt
        if order[st] > order[worst]:
            worst = st
    return _g("P03", "git tree is clean and at the recorded commit", worst, per, "clean, same commit",
              {"notes": notes} if notes else None)


def _gate_hashes(gid: str, name: str, recorded: Mapping[str, str], given: Mapping[str, str | Path] | None) -> dict:
    given = {normalize_name(k): v for k, v in (given or {}).items()}
    bad: dict[str, Any] = {}
    for n, p in sorted(given.items()):
        want = recorded.get(n)
        try:
            got = gates.sha256_file(p)
        except OSError as e:
            bad[n] = {"recorded": want, "running": None, "error": type(e).__name__}
            continue
        if want is None or want != got:
            bad[n] = {"recorded": want, "running": got}
    unchecked = sorted(n for n in recorded if n not in given)
    if bad:
        status = gates.FAIL
    elif unchecked:
        status = gates.NOTM
    elif not recorded and not given:
        status = gates.SKIP
    else:
        status = gates.PASS
    return _g(gid, name, status, bad or None, "sha256 equal", {"not_checked": unchecked} if unchecked else None)


def _gate_locks(rec: Mapping, running: Mapping) -> dict:
    rl, nl = rec.get("locks") or {}, running.get("locks") or {}
    diffs = {k: {"recorded": rl[k], "running": nl.get(k)} for k in sorted(rl) if k in nl and rl[k] != nl[k]}
    for k in sorted(nl):
        if k not in rl:
            diffs[k] = {"recorded": None, "running": nl[k]}
    missing = sorted(k for k in rl if k not in nl)
    if missing:
        st = gates.NOTM
    elif diffs:
        st = gates.WARN
    elif not rl and not nl:
        st = gates.SKIP
    else:
        st = gates.PASS
    return _g("P06", "lock files match the record", st, diffs or None, "sha256 equal",
              {"missing_now": missing} if missing else None)


def check(rec: Mapping[str, Any], *, running: Mapping[str, Any] | None = None,
          inputs: Mapping[str, str | Path] | None = None,
          outputs: Mapping[str, str | Path] | None = None) -> dict:
    """Compare a record with the running environment; returns a ``gate-result/1`` document.

    ``running`` has the shape of ``measure_running`` (default: measured now, no Blender, and WITHOUT any
    path exclusion: library callers that use the default must pass ``running=measure_running(exclude=[...])``
    themselves, listing the run.json they read, their own result file and every declared output; the CLI does
    this). Recorded inputs and
    outputs that are not given are reported as NOTM, never skipped silently."""
    rec = validate_record(rec)
    if running is None:
        running = measure_running()
    rows = [_gate_mujoco(rec, running), _gate_tools(rec, running), _gate_git(rec, running),
            _gate_hashes("P04", "input hashes match the record", rec["inputs"], inputs),
            _gate_hashes("P05", "output hashes match the record", rec.get("outputs") or {}, outputs),
            _gate_locks(rec, running)]
    return gates.make_result(TOOL, __version__, rows, rec["inputs"])


# ---------------------------------------------------------------- CLI

def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-i", "--input", action="append", default=[], help="input file, PATH or NAME=PATH (repeatable)")
    p.add_argument("--artifact", action="append", default=[], help="output file, PATH or NAME=PATH (repeatable)")
    p.add_argument("--lock", action="append", default=[], help="extra lock file, PATH or NAME=PATH (repeatable)")
    p.add_argument("--blender", help="Blender executable whose version is measured")
    p.add_argument("--ffmpeg", help="ffmpeg executable (default: ffmpeg on PATH)")
    p.add_argument("--python", help="interpreter whose mujoco / numpy / warp versions are read")
    p.add_argument("--repo", help="directory inside the engine git repository (default: current directory)")
    p.add_argument("--studio-repo", help="directory inside the studio git repository")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="provenance", description="Record and check run.json provenance.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="write run.json for the running environment")
    r.add_argument("-o", "--out", default="run.json")
    r.add_argument("--no-command", action="store_true", help="do not store the command line")
    _common(r)
    c = sub.add_parser("check", help="compare run.json with the running environment")
    c.add_argument("run_json")
    c.add_argument("--out", help="also write the gate-result/1 document here")
    _common(c)
    return ap


@_config_guard
def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        x = build_parser().parse_args(args)
    except SystemExit as e:
        return gates.EXIT_USAGE if e.code not in (0, None) else gates.EXIT_OK
    try:
        if x.cmd == "record":
            rec = collect(parse_files(x.input), outputs=parse_files(x.artifact), locks=parse_files(x.lock),
                          command=["provenance", *args], blender=x.blender, ffmpeg=x.ffmpeg, python=x.python,
                          repo=x.repo, studio_repo=x.studio_repo, exclude=[x.out], no_command=x.no_command)
            write(x.out, rec)
            print(f"wrote run.json digest={rec['digest']} cacheable={str(rec['cacheable']).lower()}")
            return gates.EXIT_OK
        rec = read(x.run_json)
        running = measure_running(blender=x.blender, ffmpeg=x.ffmpeg, python=x.python, repo=x.repo,
                                  studio_repo=x.studio_repo, locks=parse_files(x.lock),
                                  exclude=[x.run_json, *([x.out] if x.out else []),
                                           *parse_files(x.artifact).values()])
        doc = check(rec, running=running, inputs=parse_files(x.input), outputs=parse_files(x.artifact))
        text = gates.dumps(doc)
        if x.out:
            gates.write(x.out, doc)
        print(text)
        return gates.exit_code(doc)
    except ProvenanceError as e:
        print(f"provenance: {e}", file=sys.stderr)
        return gates.EXIT_USAGE
    except OSError as e:
        print(f"provenance: {e}", file=sys.stderr)
        return gates.EXIT_IO
    except Exception as e:  # noqa: BLE001  internal error: never mixed with FAIL (1)
        print(f"provenance: internal error: {type(e).__name__}: {e}", file=sys.stderr)
        return gates.EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
