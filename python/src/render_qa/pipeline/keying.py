"""What goes into a stage's cache key, and what makes a stage not cacheable (issue #46).

The key itself is the ``digest`` of a ``render_qa.provenance`` record (inputs, command, tools, repositories,
platform) extended with:

* ``env_sha256`` (A2): the allow-listed environment variables, hashed with their values. ``None`` (unset) differs
  from an empty value.
* ``implicit`` (A1): the executable, and every undeclared file whose content is hashed (``hash_undeclared``).
* the command is keyed verbatim (A3): ``-o`` / ``--out`` values are part of it.

A stage is NOT cacheable (it always runs, the table says why) when a path-like command token is neither a
declared input or output, nor a file of a git repository whose source-tree hash is in the key, nor hashed.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from .. import provenance
from .manifest import PLACEHOLDER_RE, Stage, norm_path

DEFAULT_ENV_ALLOW = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "MUJOCO_GL", "PYTHONHASHSEED", "AUDIT_TEST_RUNS", "CUDA_VISIBLE_DEVICES", "STUDIO_*")
MAX_HASH_BYTES = 64 * 1024 * 1024   # a larger executable is fingerprinted by size and mtime instead of content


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


def env_slice(env: Mapping[str, str], patterns: Sequence[str]) -> dict[str, str | None]:
    """The allow-listed part of ``env``. An exact name that is unset maps to None; a ``PREFIX*`` pattern
    contributes the variables that exist."""
    out: dict[str, str | None] = {}
    for pat in patterns:
        p = _upper(pat)
        if p.endswith("*"):
            for k, v in env.items():
                if _upper(k).startswith(p[:-1]):
                    out[_upper(k)] = v
        else:
            out[p] = env.get(p)
    return dict(sorted(out.items()))


def allow_patterns(manifest_allow: Sequence[str], stage: Stage) -> tuple[str, ...]:
    """Default list plus the pipeline's and the stage's additions, plus every variable the stage sets itself."""
    seen: dict[str, None] = {}
    for p in (*DEFAULT_ENV_ALLOW, *manifest_allow, *stage.env_allow, *stage.env):
        seen[_upper(p)] = None
    return tuple(seen)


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


def _covered_by_repo(path: Path, roots: Sequence[Path]) -> bool:
    """The path is a file or directory that git sees (tracked, or untracked and not ignored) in one of ``roots``:
    its content is inside the source-tree hash of the key."""
    for root in roots:
        rel = provenance._rel_posix(root, path)
        if rel is None:
            continue
        out = provenance._git(["ls-files", "--cached", "--others", "--exclude-standard", "-z", "--",
                               f":(literal){rel}"], root)
        if out and out.strip(b"\0"):
            return True
    return False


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


def analyze(stage: Stage, argv: Sequence[str], *, base: Path, declared: set[str], roots: Sequence[Path],
            hash_undeclared: bool) -> tuple[dict[str, str], list[str]]:
    """Return ``(implicit, reasons)``: hashes of what the command reads without declaring it, and the reasons
    (possibly none) why the stage cannot be cached. Run with the stage's working directory current."""
    implicit: dict[str, str] = {}
    reasons: list[str] = []
    exe = shutil.which(argv[0]) if not os.path.isabs(argv[0]) else argv[0]
    if exe and os.path.isfile(exe) and not _covered_by_repo(Path(exe), roots):
        try:
            implicit["exe/" + Path(exe).name.lower()] = fingerprint_file(exe)
        except OSError as e:
            reasons.append(f"executable {Path(exe).name} cannot be read: {e}")
    for tok in dict.fromkeys(path_tokens(argv)):
        p = _token_path(tok, base)
        shown = PurePosixPath(*Path(tok).parts[-2:]).as_posix() if Path(tok).parts else tok
        if norm_path(p) in declared:
            continue
        if (p.exists() and _covered_by_repo(p, roots)):
            continue
        if hash_undeclared and p.is_file():
            try:
                real = norm_path(p).replace("\\", "/")
                name = "file/" + hashlib.sha256(real.encode("utf-8", "surrogateescape")).hexdigest()[:16]
                implicit[name] = fingerprint_file(p)
            except OSError as e:
                reasons.append(f"undeclared file {shown} cannot be read: {e}")
            continue
        why = "does not exist" if not p.exists() else ("is a directory" if p.is_dir() else "is not covered by the repository hash: outside it, or git-ignored")
        reasons.append(f"undeclared path-like token {shown} ({why}); declare it as an input or set hash_undeclared")
    return implicit, reasons
