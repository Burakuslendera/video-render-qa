"""What goes into a stage's cache key, and what makes a stage not cacheable (issues #46, #49).

The key itself is the ``digest`` of a ``render_qa.provenance`` record (inputs, command, tools, repositories,
platform) extended with:

* ``env_sha256`` (A2): the WHOLE environment of the stage command, minus a small documented deny-list of
  volatile variables, hashed with the values (unset differs from empty). Only the hash is stored.
* ``implicit`` (A1): the program the command really starts (resolved the way the pipeline runs it), the
  installed distributions of a Python interpreter, and every undeclared file or directory whose content is
  hashed (``hash_undeclared``).
* the command is keyed verbatim (A3): ``-o`` / ``--out`` values are part of it.

A stage is NOT cacheable (it always runs, the table says why) when:

* a path-like command token is neither a declared input or output, nor a file git sees in a repository whose
  source-tree hash is in the key, nor hashed (``hash_undeclared``);
* a command token is a directory (git-ignored files inside would not be in the hash) and ``hash_undeclared`` is off;
* a ``PYTHONPATH`` entry is outside the repositories and ``hash_undeclared`` is off (module code is not keyed).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from .. import provenance
from .manifest import PLACEHOLDER_RE, Stage, norm_path

# Variables that change on every run or session without changing what a command computes. Everything else in
# the environment is part of the key (PATH, PYTHONPATH, VIRTUAL_ENV, backend selectors, ...), so a changed
# environment is a cache miss: a spurious miss is safe, a stale hit is not.
VOLATILE_ENV = ("PWD", "OLDPWD", "SHLVL", "_", "TMP", "TEMP", "TMPDIR", "PROMPT", "LINES", "COLUMNS",
                "PYTEST_CURRENT_TEST", "STUDIO_GPU_LOCK_HELD", "WT_SESSION", "WT_PROFILE_ID", "TERM_SESSION_ID",
                "SESSIONNAME", "COMP_WORDBREAKS", "SSH_AUTH_SOCK")
MAX_HASH_BYTES = 64 * 1024 * 1024   # a larger executable is fingerprinted by size and mtime instead of content
PROBE_TIMEOUT = 60


def _upper(name: str) -> str:
    return name.upper() if sys.platform == "win32" else name  # Windows variable names are case-insensitive


def child_env(stage: Stage, parent: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment the stage command runs with: the parent's plus the stage's own ``env`` table."""
    env = dict(os.environ if parent is None else parent)
    if sys.platform == "win32":
        env = {k.upper(): v for k, v in env.items()}
    for k, v in stage.env.items():
        env[_upper(k)] = v
    return env


def env_slice(env: Mapping[str, str], ignore: Sequence[str]) -> dict[str, str]:
    """The keyed part of ``env``: everything except the volatile variables and the ``ignore`` patterns
    (``NAME`` or ``PREFIX*``)."""
    pats = [_upper(p) for p in (*VOLATILE_ENV, *ignore)]

    def skipped(name: str) -> bool:
        n = _upper(name)
        return any(n.startswith(p[:-1]) if p.endswith("*") else n == p for p in pats)
    return dict(sorted((_upper(k), v) for k, v in env.items() if not skipped(k)))


def ignore_patterns(manifest_ignore: Sequence[str], stage: Stage) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*manifest_ignore, *stage.env_ignore)))


def expand(stage: Stage, *, outputs: Mapping[str, Path]) -> list[str]:
    """The command with ``{in:NAME}`` replaced by the input's absolute path and ``{out:NAME}`` by ``outputs[NAME]``
    (the final path for the key, a temp path for running)."""
    def sub(m: re.Match) -> str:
        return str(stage.inputs[m.group(2)]) if m.group(1) == "in" else str(outputs[m.group(2)])
    return [PLACEHOLDER_RE.sub(sub, tok) for tok in stage.command]


def fingerprint_file(path: str | Path) -> str:
    """sha256 of the content, or ``stat:SIZE:MTIME_NS`` for a file above MAX_HASH_BYTES."""
    p = Path(path)
    st = p.stat()
    if st.st_size > MAX_HASH_BYTES:
        return f"stat:{st.st_size}:{st.st_mtime_ns}"
    return provenance.gates.sha256_file(p)


def hash_tree(root: str | Path) -> str:
    """sha256 over the relative names and contents of every file below ``root``, git-ignored ones included
    (``__pycache__`` directories are skipped). Raises OSError."""
    root = Path(root)
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            p = Path(dirpath) / f
            rel = p.relative_to(root).as_posix()
            h.update(f"{chr(0)}{rel}{chr(0)}{fingerprint_file(p)}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def resolve_program(argv0: str, env: Mapping[str, str], cwd: Path) -> str | None:
    """The file the command really starts, resolved with the CHILD's PATH from the stage working directory.
    The pipeline runs this absolute path, so what is measured is what runs (a bare ``python`` is not resolved
    by CreateProcess from the parent's own directory first)."""
    if os.path.dirname(argv0) or os.path.isabs(argv0):
        p = Path(argv0) if os.path.isabs(argv0) else cwd / argv0
        if p.is_file():
            return str(p)
        if sys.platform == "win32":
            for ext in os.environ.get("PATHEXT", ".EXE").split(os.pathsep):
                if ext and Path(str(p) + ext).is_file():
                    return str(p) + ext
        return None
    old = os.getcwd()
    try:
        os.chdir(cwd)
        return shutil.which(argv0, path=env.get("PATH"))
    finally:
        os.chdir(old)


def is_python(exe: str) -> bool:
    return re.fullmatch(r"pythonw?(\d+(\.\d+)*)?(\.exe)?", Path(exe).name.lower()) is not None


DIST_SCRIPT = ("import importlib.metadata as m,sys\n"
               "print(sys.version.split()[0])\n"
               "for d in sorted((x.metadata['Name'] or '').lower() + '==' + x.version for x in m.distributions()):\n"
               "    print(d)\n")


def python_distributions(exe: str) -> str:
    """sha256 of the interpreter version and every installed distribution (name==version) of ``exe``.
    Raises OSError / subprocess errors when the interpreter cannot be asked."""
    r = subprocess.run([exe, "-I", "-c", DIST_SCRIPT], capture_output=True, timeout=PROBE_TIMEOUT)
    if r.returncode != 0:
        raise OSError(f"interpreter query failed (exit {r.returncode})")
    return hashlib.sha256(r.stdout).hexdigest()


def _covered_by_repo(path: Path, roots: Sequence[Path]) -> bool:
    """The path is a FILE that git sees (tracked, or untracked and not ignored) in one of ``roots``: its content
    is inside the source-tree hash of the key."""
    if not path.is_file():
        return False
    for root in roots:
        rel = provenance._rel_posix(root, path)
        if rel is None:
            continue
        out = provenance._git(["ls-files", "--cached", "--others", "--exclude-standard", "-z", "--",
                               f":(literal){rel}"], root)
        if out and out.strip(b"\x00"):
            return True
    return False


def _inside_a_root(path: Path, roots: Sequence[Path]) -> bool:
    return any(provenance._rel_posix(r, path) is not None for r in roots)


def path_tokens(argv: Sequence[str]) -> list[str]:
    """Path-like values in the command arguments (not argv[0]): the same detection provenance uses to reduce
    paths in the displayed command, including glued ``-iPATH``, ``--opt=PATH`` and ``NAME=PATH``. Relative
    names are tested against the current directory, so call this with the stage's working directory current."""
    found: list[str] = []

    def see(v: str) -> str:
        if provenance._is_real_path(v):
            found.append(v)
        return v
    for a in argv[1:]:
        provenance._map_token(str(a), see)
    return found


def _token_path(v: str, base: Path) -> Path:
    v = re.sub(r"^file:/*", "", v, flags=re.I) if v.lower().startswith("file:") else v
    p = Path(os.path.expanduser(v))
    return p if p.is_absolute() else base / p


def _short(p: Path) -> str:
    return hashlib.sha256(norm_path(p).encode("utf-8", "surrogateescape")).hexdigest()[:16]


def analyze(stage: Stage, argv: Sequence[str], *, exe: str | None, env: Mapping[str, str], base: Path,
            declared: set[str], roots: Sequence[Path], hash_undeclared: bool,
            dist_cache: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Return ``(implicit, reasons)``: hashes of what the command reads without declaring them, and the reasons
    (possibly none) why the stage cannot be cached. Run with the stage's working directory current."""
    implicit: dict[str, str] = {}
    reasons: list[str] = []
    if exe is not None:
        name = Path(exe).name.lower()
        if not _covered_by_repo(Path(exe), roots):
            try:
                implicit["exe/" + name] = fingerprint_file(exe)
            except OSError as e:
                reasons.append(f"program {name} cannot be read: {e}")
        if is_python(exe):
            cache = dist_cache if dist_cache is not None else {}
            try:
                if exe not in cache:
                    cache[exe] = python_distributions(exe)
                implicit["pydists/" + name] = cache[exe]
            except (OSError, subprocess.SubprocessError) as e:
                reasons.append(f"the installed packages of {name} cannot be read ({e}); package changes are not keyed")
    for entry in [e for e in env.get("PYTHONPATH", "").split(os.pathsep) if e]:
        p = _token_path(entry, base)
        if _inside_a_root(p, roots):
            continue
        if hash_undeclared and p.is_dir():
            try:
                implicit["pythonpath/" + _short(p)] = hash_tree(p)
            except OSError as e:
                reasons.append(f"PYTHONPATH entry {p.name} cannot be read: {e}")
        else:
            reasons.append(f"PYTHONPATH entry {p.name or entry} is outside the repositories; its code is not keyed "
                           f"(set hash_undeclared to hash it)")
    for tok in dict.fromkeys(path_tokens(argv)):
        p = _token_path(tok, base)
        shown = PurePosixPath(*Path(tok).parts[-2:]).as_posix() if Path(tok).parts else tok
        if norm_path(p) in declared:
            continue
        if p.is_dir():
            if hash_undeclared:
                try:
                    implicit["dir/" + _short(p)] = hash_tree(p)
                except OSError as e:
                    reasons.append(f"undeclared directory {shown} cannot be read: {e}")
            else:
                reasons.append(f"undeclared directory token {shown}: git-ignored files inside are not in the "
                               f"source-tree hash; set hash_undeclared to hash the whole tree")
            continue
        if _covered_by_repo(p, roots):
            continue
        if hash_undeclared and p.is_file():
            try:
                implicit["file/" + _short(p)] = fingerprint_file(p)
            except OSError as e:
                reasons.append(f"undeclared file {shown} cannot be read: {e}")
            continue
        why = "does not exist" if not p.exists() else "is not covered by the repository hash: outside it, or git-ignored"
        reasons.append(f"undeclared path-like token {shown} ({why}); declare it as an input or set hash_undeclared")
    return implicit, reasons
