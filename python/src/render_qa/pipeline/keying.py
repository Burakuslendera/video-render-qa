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
import tempfile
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
# through the resolved program, the declared ``tools`` and the installed packages of a Python interpreter.
#
# THE RULE: every input is either in the key, or observed and surfaced; nothing is silently ignored. The
# environment that is not keyed is OBSERVED (hash per variable, minus OBSERVE_SKIP): on a cache hit a change is
# reported as drift in the table and makes the run preliminary (``--strict-cache``: it re-runs the stage).
BUILTIN_ENV = ("OMP_*", "OPENBLAS_*", "MKL_*", "NUMEXPR_*", "VECLIB_*", "MUJOCO_*", "PYOPENGL_*", "CUDA_*", "CUBLAS_*",
               "NVIDIA_TF32_*", "WARP_*", "PYTHONHASHSEED", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONUTF8",
               "AUDIT_*", "STUDIO_*", "RENDER_*", "SDL_VIDEODRIVER", "LIBGL_ALWAYS_SOFTWARE", "GALLIUM_DRIVER",
               "__GL_*", "VK_*", "TZ", "SOURCE_DATE_EPOCH", "PYTHONUSERBASE", "PYTHONNOUSERSITE", "FFMPEG", "BLENDER_*",
               "JAX_*", "XLA_*")
# Never keyed even when a pattern above matches (they change per run or hold local paths or secrets).
NEVER_KEYED = ("STUDIO_GPU_LOCK_HELD", "RENDER_QA_GPU_LOCK", "RENDER_QA_CONFIG", "RENDER_QA_WORK_DIR",
               "*TOKEN*", "*SECRET*", "*PASSWORD*", "*_API_KEY", "*CREDENTIAL*")
# Not observed either: ids of a session, pids, prompt and terminal variables, shell identity, temp locations and
# secrets. Kept minimal on purpose; everything else that is not keyed is observed.
OBSERVE_SKIP = ("CLAUDE*", "*SESSION*", "*_PID", "PID", "PPID", "PWD", "OLDPWD", "SHLVL", "_", "PROMPT", "PS1", "PS2",
                "LINES", "COLUMNS", "TERM", "TERM_*", "WT_*", "VSCODE_*", "SSH_*", "PYTEST_CURRENT_TEST",
                "STUDIO_GPU_LOCK_HELD", "RENDER_QA_GPU_LOCK", "MSYSTEM", "SHELL", "EXEPATH", "PSMODULEPATH",
                "ORIGINAL_PATH", "SESSIONNAME", "COMP_WORDBREAKS", "TMP", "TEMP", "TMPDIR", "GCM_INTERACTIVE", "GIT_ASKPASS", "GIT_TERMINAL_PROMPT", "NO_COLOR",
                "PATHEXT", "PLINK_PROTOCOL", "PSEXECUTIONPOLICYPREFERENCE",
                "*TOKEN*", "*SECRET*", "*PASSWORD*", "*_API_KEY", "*CREDENTIAL*")
# Every input category a verdict rests on; each one must be keyed, observed, or named as a reason not to cache.
# A category is set by the probe that looks at it, never pre-filled: ``keyed``, ``observed``, ``absent`` (probed:
# this stage has no such input) or ``uncacheable`` (with a reason). A probe that did not run leaves a hole.
CATEGORIES = ("command", "inputs", "source_tree", "tool_versions", "env_declared", "env_other", "program", "tools",
              "interpreter", "packages", "code_paths", "node_deps", "path_tokens")
COVERAGE = ("keyed", "observed", "absent", "uncacheable")
NODE_PROGRAMS = ("node", "nodejs", "npx", "npm", "bun", "deno", "tsx", "ts-node", "yarn", "pnpm")
NODE_SCRIPT_SUFFIXES = (".mjs", ".cjs", ".js", ".ts", ".mts", ".cts", ".jsx", ".tsx")
NODE_MAX_FILES = 400_000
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


def observed_env(env: Mapping[str, str], keyed_names: Sequence[str], ignore: Sequence[str] = (),
                 salt: str = "") -> dict[str, str]:
    """Per-variable hash (names are shown, values never; salted per work directory) of every variable that is
    neither keyed, nor in OBSERVE_SKIP, nor named by ``env_ignore`` (which silences the observation too)."""
    keyed = {_upper(k) for k in keyed_names}
    return {_upper(k): hashlib.sha256((salt + "\0" + _upper(k) + "\0" + v).encode("utf-8", "surrogateescape")).hexdigest()[:16]
            for k, v in sorted(env.items())
            if _upper(k) not in keyed and not any(_matches(k, p) for p in (*OBSERVE_SKIP, *ignore))}


def drift(then: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    """Names (only) whose observed value changed, appeared or disappeared."""
    return sorted(k for k in {*then, *now} if then.get(k) != now.get(k))


def assert_coverage(cov: Mapping[str, str], reasons: Sequence[str]) -> None:
    """Invariant checked right before a verdict: every input category is keyed, observed or an
    uncacheable reason (and an ``uncacheable`` category comes with at least one reason)."""
    missing = [c for c in CATEGORIES if c not in cov]       # a probe that never ran
    bad = {c: v for c, v in cov.items() if v not in COVERAGE or c not in CATEGORIES}
    if missing or bad or ("uncacheable" in cov.values() and not reasons):
        raise AssertionError(f"input coverage broken: missing={missing} invalid={bad} reasons={len(reasons)}")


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
    def fail(e: OSError):                     # an unreadable subdirectory must not be skipped silently
        try:
            where = Path(e.filename).relative_to(root).as_posix() if e.filename else "?"
        except ValueError:
            where = Path(str(e.filename)).name
        raise OSError(e.errno, f"subdirectory {where} cannot be read ({e.strerror})") from e
    for dirpath, dirnames, filenames in os.walk(root, onerror=fail):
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
import sys
sys.path[:] = [p for p in sys.path if p not in ("", ".")]   # the working directory must not shadow the standard library
import csv, hashlib, importlib.metadata as m, json, os, site
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("V", sys.version.split()[0])
print("S", os.path.normcase(os.path.realpath(sys.prefix)), os.path.normcase(os.path.realpath(sys.base_prefix)))
try:
    print("U", site.ENABLE_USER_SITE, os.path.normcase(site.getusersitepackages()) if site.ENABLE_USER_SITE else "")
except Exception:
    print("U", "unknown")
paths = set()


def tree_hash(d, h):
    found = False
    if os.path.isdir(d):
        for dp, dn, fn in os.walk(d):
            dn[:] = sorted(x for x in dn if x != "__pycache__")
            for f in sorted(fn):
                h.update(os.path.relpath(os.path.join(dp, f), d).encode("utf-8", "replace"))
                h.update(open(os.path.join(dp, f), "rb").read())
                found = True
    elif os.path.isfile(d):
        h.update(open(d, "rb").read())
        found = True
    return found


for d in sorted(m.distributions(), key=lambda x: ((x.metadata["Name"] or "").lower(), x.version)):
    name = (d.metadata["Name"] or "").lower() + "==" + d.version
    rec = ""
    try:
        t = d.read_text("RECORD")
        if t:
            # the RECORD file plus size and mtime of every file it lists: a file patched in place is a change too
            h, root = hashlib.sha256(t.encode("utf-8", "replace")), str(d.locate_file(""))
            for row in csv.reader(t.splitlines()):
                if row and not row[0].endswith(".pyc") and "__pycache__" not in row[0]:
                    try:
                        st = os.stat(os.path.join(root, row[0]))
                        h.update(f"{row[0]}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", "replace"))
                    except OSError:
                        h.update(row[0].encode("utf-8", "replace") + b"?")
            rec = h.hexdigest()[:16]
    except Exception:
        pass
    if not rec:
        # no RECORD: hash the files of its top-level packages instead, or say that the files are not keyed
        h, found = hashlib.sha256(), False
        try:
            for tn in (d.read_text("top_level.txt") or "").split():
                for cand in (d.locate_file(tn), d.locate_file(tn + ".py")):
                    found = tree_hash(str(cand), h) or found
        except Exception:
            found = False
        if found:
            rec = "T" + h.hexdigest()[:16]
        else:
            print("N", name)
    print("D", name, rec)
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
            if ln and not ln.startswith(("#", "import ", "import\\t")):
                paths.add(os.path.normpath(os.path.join(sp, ln)))
for x in sorted(paths):
    print("P", x)
"""


def python_probe(exe: str, env: Mapping[str, str] | None = None) -> tuple[str, list[str], list[str]]:
    """Ask the interpreter ``exe`` what it can import, the way the stage will run it (same user-site settings,
    without ``PYTHONPATH``, which is keyed on its own): ``(hash, extra_code_paths, unkeyed_distributions)``.

    The hash covers the version, ``sys.prefix`` and ``sys.base_prefix`` (two venvs are two interpreters even when
    their launchers are byte-identical), the user site, every installed distribution as ``name==version`` plus the
    hash of its RECORD file (or of the files of its top-level packages when it has none), and the ``.pth`` files.
    ``extra_code_paths`` are directories outside site-packages that the interpreter imports code from: entries of
    ``.pth`` files and editable installs. ``unkeyed_distributions`` have neither RECORD nor readable top-level
    files: their code is not in the hash. Raises OSError / subprocess errors."""
    penv = {k: v for k, v in (os.environ if env is None else env).items() if k.upper() != "PYTHONPATH"}
    r = subprocess.run([exe, "-c", DIST_SCRIPT], capture_output=True, timeout=PROBE_TIMEOUT, env=penv,
                       cwd=tempfile.gettempdir())
    if r.returncode != 0:
        raise OSError(f"interpreter query failed (exit {r.returncode})")
    extra: list[str] = []
    unkeyed: list[str] = []
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("N "):
            unkeyed.append(line[2:].strip())
        if line.startswith("P "):
            v = line[2:].strip()
            if v.lower().startswith("file:"):
                from urllib.parse import unquote, urlparse
                from urllib.request import url2pathname
                u = urlparse(v)
                v = url2pathname(unquote(u.path)) if not u.netloc else v
            extra.append(v)
    return hashlib.sha256(r.stdout).hexdigest(), extra, unkeyed


def python_distributions(exe: str) -> str:
    """The hash part of ``python_probe``."""
    return python_probe(exe)[0]


def fingerprint_tool(name: str, env: Mapping[str, str], cwd: Path, versions: dict | None = None,
                     allow_run: bool = True) -> tuple[str | None, str | None]:
    """``(value, reason)`` for a declared tool: the file the child's PATH selects (path and sha256) and the hash
    of its ``--version`` output. The version is asked once per file content (``versions`` maps sha256 to it);
    with ``allow_run`` false (dry run) an unknown version is ``?`` and the tool is not started. A tool that is
    not found is a reason not to cache."""
    exe = resolve_program(name, env, cwd)
    if exe is None:
        return None, f"declared tool {name!r} is not on the stage's PATH"
    try:
        sha = fingerprint_file(exe)
    except OSError as e:
        return None, f"declared tool {name!r} cannot be read: {e}"
    vc = versions if versions is not None else {}
    if sha not in vc:
        if not allow_run:
            return f"{norm_path(Path(exe))}|{sha}|?", None
        ver = ""
        try:
            r = subprocess.run([exe, "--version"], capture_output=True, timeout=10, env=dict(env), cwd=str(cwd),
                               stdin=subprocess.DEVNULL)
            ver = hashlib.sha256(r.stdout + r.stderr).hexdigest()[:16]
        except (OSError, subprocess.SubprocessError):
            pass                              # the file hash is enough
        vc[sha] = ver
    return f"{norm_path(Path(exe))}|{sha}|{vc[sha]}", None


def node_modules_signature(d: Path) -> str:
    """sha256 over relative name, size and mtime of every file below ``d`` (links are not followed). Cheap
    enough to run on every key (measured), and it sees an ignored dependency that was installed or patched.
    Raises OSError (also for an unreadable subdirectory or more than NODE_MAX_FILES files)."""
    entries: list[str] = []
    stack = [d]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    else:
                        st = e.stat(follow_symlinks=False)
                        entries.append(f"{os.path.relpath(e.path, d)}|{st.st_size}|{st.st_mtime_ns}")
        except OSError as e:
            raise OSError(e.errno, f"subdirectory {os.path.relpath(cur, d)} cannot be read ({e.strerror})") from e
        if len(entries) > NODE_MAX_FILES:
            raise OSError(0, f"more than {NODE_MAX_FILES} files")
    entries.sort()
    h = hashlib.sha256()
    for x in entries:
        h.update(x.encode("utf-8", "surrogateescape") + b"\n")
    return h.hexdigest()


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


class _Probe:
    """What one analysis of a stage collects; every ``_probe_*`` sets its own category through ``mark``."""

    def __init__(self, stage, argv, exe, env, base, declared, roots, hash_undeclared, dist_cache, tools, versions,
                 allow_run):
        self.stage, self.argv, self.exe, self.env, self.base = stage, argv, exe, env, base
        self.declared, self.roots, self.hash_undeclared = declared, roots, hash_undeclared
        self.dist_cache = dist_cache if dist_cache is not None else {}
        self.tools, self.versions, self.allow_run = tools, versions, allow_run
        self.implicit: dict[str, str] = {}
        self.reasons: list[str] = []
        self.cov: dict[str, str] = {}
        self.extra: list[str] = []          # code directories the interpreter reported (.pth, editable)

    def mark(self, cat: str, status: str, why: str | None = None) -> None:
        if status == "uncacheable":
            self.reasons.append(why or f"{cat} cannot be keyed")
        if self.cov.get(cat) != "uncacheable":
            self.cov[cat] = status


def _probe_program(pc: _Probe) -> None:
    if pc.exe is None:
        pc.mark("program", "absent")                    # not found: the stage will not start (NOTM)
        return
    name = Path(pc.exe).name.lower()
    if _covered_by_repo(Path(pc.exe), pc.roots):
        pc.mark("program", "keyed")                     # in the source-tree hash
        return
    try:
        pc.implicit["exe/" + name] = fingerprint_file(pc.exe)
        pc.mark("program", "keyed")
    except OSError as e:
        pc.mark("program", "uncacheable", f"program {name} cannot be read: {e}")


def _probe_python(pc: _Probe) -> None:
    if pc.exe is None or not is_python(pc.exe):
        pc.mark("interpreter", "absent")
        pc.mark("packages", "absent")
        return
    name = Path(pc.exe).name.lower()
    env = pc.env
    ckey = (pc.exe, env.get("PYTHONUSERBASE", ""), env.get("PYTHONNOUSERSITE", ""), env.get("PYTHONHOME", ""))
    try:
        if ckey not in pc.dist_cache:
            pc.dist_cache[ckey] = python_probe(pc.exe, env)
        h, extra, unkeyed = pc.dist_cache[ckey]
    except (OSError, subprocess.SubprocessError) as e:
        why = f"the installed packages of {name} cannot be read ({e}); package changes are not keyed"
        pc.mark("interpreter", "uncacheable", why)
        pc.mark("packages", "uncacheable", why)
        return
    pc.implicit["pydists/" + name] = h
    pc.extra = list(extra)
    pc.mark("interpreter", "keyed")
    pc.mark("packages", "keyed")
    for u in unkeyed:
        pc.mark("packages", "uncacheable", f"distribution {u} of {name} has no RECORD and no readable top-level "
                                           f"files: its code is not keyed")


def _probe_code_paths(pc: _Probe) -> None:
    entries = [(e, "PYTHONPATH entry") for e in pc.env.get("PYTHONPATH", "").split(os.pathsep) if e]
    entries += [(e, "a .pth or editable-install path of the interpreter") for e in pc.extra]
    if not entries:
        pc.mark("code_paths", "absent")
        return
    pc.mark("code_paths", "keyed")
    for entry, what in entries:
        before = len(pc.reasons)
        _code_path(entry, what, pc.base, pc.roots, pc.hash_undeclared, pc.implicit, pc.reasons)
        if len(pc.reasons) > before:
            pc.cov["code_paths"] = "uncacheable"


def _probe_tools(pc: _Probe) -> None:
    if not pc.tools:
        pc.mark("tools", "absent")
        return
    pc.mark("tools", "keyed")
    for t in dict.fromkeys(pc.tools):
        val, why = fingerprint_tool(t, pc.env, pc.base, pc.versions, pc.allow_run)
        if val is not None:
            pc.implicit["tool/" + t] = val
        else:
            pc.mark("tools", "uncacheable", why or f"declared tool {t!r} cannot be fingerprinted")


def _node_dirs(pc: _Probe) -> list[Path]:
    """``node_modules`` directories a node program would resolve: upwards from the stage directory and from the
    directory of every script argument."""
    starts = [pc.base]
    for a in pc.argv[1:]:
        if str(a).lower().endswith(NODE_SCRIPT_SUFFIXES):
            starts.append(_token_path(str(a), pc.base).parent)
    found: dict[str, Path] = {}
    for s in starts:
        for d in (s, *s.parents):
            nm = d / "node_modules"
            if nm.is_dir():
                found[norm_path(nm)] = nm
    return list(found.values())


def _probe_node(pc: _Probe) -> None:
    uses_node = (pc.exe is not None and re.sub(r"\.(exe|cmd|bat)$", "", Path(pc.exe).name.lower()) in NODE_PROGRAMS) \
        or any(str(a).lower().endswith(NODE_SCRIPT_SUFFIXES) for a in pc.argv[1:])
    dirs = _node_dirs(pc) if uses_node else []
    if not dirs:
        pc.mark("node_deps", "absent")
        return
    pc.mark("node_deps", "keyed")
    for d in dirs:
        try:
            pc.implicit["node/" + _short(d)] = node_modules_signature(d)
        except OSError as e:
            pc.mark("node_deps", "uncacheable", f"node_modules {d.parent.name}/node_modules cannot be keyed: {e}")


def _probe_tokens(pc: _Probe) -> None:
    argv, base, declared, roots = pc.argv, pc.base, pc.declared, pc.roots
    hash_undeclared, implicit, reasons = pc.hash_undeclared, pc.implicit, pc.reasons
    toks = list(dict.fromkeys(path_tokens(argv)))
    before = len(reasons)
    pc.mark("path_tokens", "keyed" if toks else "absent")
    for tok in toks:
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
    if len(reasons) > before:
        pc.cov["path_tokens"] = "uncacheable"


PROBES = ("_probe_program", "_probe_python", "_probe_code_paths", "_probe_tools", "_probe_node", "_probe_tokens")


def analyze(stage: Stage, argv: Sequence[str], *, exe: str | None, env: Mapping[str, str], base: Path,
            declared: set[str], roots: Sequence[Path], hash_undeclared: bool, dist_cache: dict | None = None,
            tools: Sequence[str] = (), versions: dict | None = None,
            allow_run: bool = True) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Return ``(implicit, reasons, coverage)``: hashes of what the command reads without declaring them, the
    reasons (possibly none) why the stage cannot be cached, and for every input category the probe that looked
    at it: keyed, absent or uncacheable. Run with the stage's working directory current. The probes are looked
    up by name at call time so that a test can remove one and watch ``assert_coverage`` fail."""
    pc = _Probe(stage, argv, exe, env, base, declared, roots, hash_undeclared, dist_cache, tools, versions, allow_run)
    g = globals()
    for name in PROBES:
        g[name](pc)
    return pc.implicit, pc.reasons, pc.cov
