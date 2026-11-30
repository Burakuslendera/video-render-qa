"""What goes into a stage's cache key, and what makes a stage not cacheable (issues #46, #49).

The key itself is the ``digest`` of a ``render_qa.provenance`` record (inputs, command, tools, repositories,
platform) extended with:

* ``env_sha256`` (A2): an explicit allow set of the environment (the stage's declared env, ``env_allow``, and a
  small built-in list, see BUILTIN_ENV), hashed with the values (unset differs from empty). Only the hash is stored.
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

# The environment part of a key is an explicit ALLOW set, never "the whole environment": a process environment
# carries session ids, sockets, tokens, shell and terminal details that differ between two sessions or between
# Git Bash and PowerShell without changing what a command computes. Keying all of it would make every cache miss
# across sessions (and would hash secrets). The keyed variables are exactly:
#   1. the stage's own ``env`` table (declared in the manifest),
#   2. the names or ``PREFIX*`` patterns in ``env_allow`` of the manifest and of the stage,
#   3. BUILTIN_ENV: variables known to change what a command computes.
# ``env_ignore`` removes names from 2 and 3 (not from 1). PATH is not keyed as a value: what it selects is keyed
# through the resolved program and the installed packages of a Python interpreter.
BUILTIN_ENV = ("OMP_*", "OPENBLAS_*", "MKL_*", "NUMEXPR_*", "VECLIB_*", "MUJOCO_*", "PYOPENGL_*", "CUDA_*", "CUBLAS_*",
               "NVIDIA_TF32_*", "WARP_*", "PYTHONHASHSEED", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONUTF8",
               "AUDIT_*", "STUDIO_*", "RENDER_*", "SDL_VIDEODRIVER", "LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER",
               "__GL_*", "VK_*", "TZ", "SOURCE_DATE_EPOCH")
# Never keyed even when a pattern above matches (they change per run or hold local paths or secrets).
NEVER_KEYED = ("STUDIO_GPU_LOCK_HELD", "RENDER_QA_GPU_LOCK", "RENDER_QA_CONFIG", "RENDER_QA_WORK_DIR",
               "*TOKEN*", "*SECRET*", "*PASSWORD*", "*_API_KEY", "*CREDENTIAL*")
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


def _matches(name: str, pat: str) -> bool:
    n, p = _upper(name), _upper(pat)
    if p.startswith("*") and p.endswith("*") and len(p) > 2:
        return p[1:-1] in n
    if p.startswith("*"):
        return n.endswith(p[1:])
    if p.endswith("*"):
        return n.startswith(p[:-1])
    return n == p


def env_slice(env: Mapping[str, str], allow: Sequence[str] = (), ignore: Sequence[str] = (),
              declared: Sequence[str] = ()) -> dict[str, str]:
    """The keyed part of ``env``: the ``declared`` names (the stage's own env table), plus the ``allow`` and
    BUILTIN_ENV patterns minus ``ignore`` and NEVER_KEYED."""
    decl = {_upper(d) for d in declared}

    def keyed(name: str) -> bool:
        if _upper(name) in decl:
            return True
        if any(_matches(name, p) for p in ignore):
            return False
        if any(_matches(name, p) for p in allow):
            return True                      # asked for by name in the manifest, even a secret-looking one
        return (any(_matches(name, p) for p in BUILTIN_ENV)
                and not any(_matches(name, p) for p in NEVER_KEYED))
    return dict(sorted((_upper(k), v) for k, v in env.items() if keyed(k)))


def merged(manifest_names: Sequence[str], stage_names: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*manifest_names, *stage_names)))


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


DIST_SCRIPT = r"""
import hashlib, importlib.metadata as m, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("V", sys.version.split()[0])
paths = set()
for d in sorted(m.distributions(), key=lambda x: ((x.metadata["Name"] or "").lower(), x.version)):
    rec = ""
    try:
        t = d.read_text("RECORD")
        rec = hashlib.sha256(t.encode("utf-8", "replace")).hexdigest()[:16] if t else ""
    except Exception:
        pass
    print("D", (d.metadata["Name"] or "").lower() + "==" + d.version, rec)
    try:
        t = d.read_text("direct_url.json")
        j = json.loads(t) if t else {}
        if (j.get("dir_info") or {}).get("editable") and str(j.get("url", "")).startswith("file:"):
            paths.add(j["url"])
    except Exception:
        pass
for sp in sys.path:
    if not os.path.isdir(sp):
        continue
    for f in sorted(os.listdir(sp)):
        if not f.endswith(".pth"):
            continue
        try:
            lines = open(os.path.join(sp, f), encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        print("F", f)
        for ln in lines:
            ln = ln.strip()
            if ln and not ln.startswith(("#", "import ", "import\t")):
                paths.add(os.path.normpath(os.path.join(sp, ln)))
for x in sorted(paths):
    print("P", x)
"""


def python_probe(exe: str) -> tuple[str, list[str]]:
    """Ask the interpreter ``exe`` (isolated mode) what it can import: ``(hash, extra_code_paths)``.

    The hash covers the version, every installed distribution as ``name==version`` plus the hash of its RECORD
    file (so a rebuild with the same version but other file contents differs), and the ``.pth`` files found.
    ``extra_code_paths`` are directories outside site-packages that the interpreter imports code from: entries of
    ``.pth`` files and editable installs (``direct_url.json``). Raises OSError / subprocess errors."""
    r = subprocess.run([exe, "-I", "-c", DIST_SCRIPT], capture_output=True, timeout=PROBE_TIMEOUT)
    if r.returncode != 0:
        raise OSError(f"interpreter query failed (exit {r.returncode})")
    extra = []
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("P "):
            v = line[2:].strip()
            if v.lower().startswith("file:"):
                from urllib.parse import unquote, urlparse
                from urllib.request import url2pathname
                u = urlparse(v)
                v = url2pathname(unquote(u.path)) if not u.netloc else v
            extra.append(v)
    return hashlib.sha256(r.stdout).hexdigest(), extra


def python_distributions(exe: str) -> str:
    """The hash part of ``python_probe``."""
    return python_probe(exe)[0]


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


def _code_path(entry: str, what: str, base: Path, roots: Sequence[Path], hash_undeclared: bool,
               implicit: dict[str, str], reasons: list[str]) -> None:
    """A directory the program imports code from (PYTHONPATH, .pth, editable install): inside a repository it is
    in the source-tree hash; elsewhere its content must be hashed (``hash_undeclared``) or the stage is not
    cacheable."""
    p = _token_path(entry, base)
    if _inside_a_root(p, roots):
        return
    if hash_undeclared and p.is_dir():
        try:
            implicit["code/" + _short(p)] = hash_tree(p)
        except OSError as e:
            reasons.append(f"{what} {p.name} cannot be read: {e}")
    else:
        reasons.append(f"{what} {p.name or entry} is outside the repositories; its code is not keyed "
                       f"(set hash_undeclared to hash it)")


def analyze(stage: Stage, argv: Sequence[str], *, exe: str | None, env: Mapping[str, str], base: Path,
            declared: set[str], roots: Sequence[Path], hash_undeclared: bool,
            dist_cache: dict[str, tuple[str, list[str]]] | None = None) -> tuple[dict[str, str], list[str]]:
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
                    cache[exe] = python_probe(exe)
                implicit["pydists/" + name] = cache[exe][0]
                for entry in cache[exe][1]:
                    _code_path(entry, f"a .pth or editable-install path of {name}", base, roots, hash_undeclared,
                               implicit, reasons)
            except (OSError, subprocess.SubprocessError) as e:
                reasons.append(f"the installed packages of {name} cannot be read ({e}); package changes are not keyed")
    for entry in [e for e in env.get("PYTHONPATH", "").split(os.pathsep) if e]:
        _code_path(entry, "PYTHONPATH entry", base, roots, hash_undeclared, implicit, reasons)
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
