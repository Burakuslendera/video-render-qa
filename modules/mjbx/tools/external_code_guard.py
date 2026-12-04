"""Enforce docs/EXTERNAL_CODE.md: no server, no code execution, provenance for every imported file.

``python -I modules/mjbx/tools/external_code_guard.py`` exits 0 when clean, 1 with findings, 2 when the registry cannot
be read as JSON. Only the standard library is used. The scan reads syntax trees; it never imports or runs scanned code.

What is checked
* Every text file in the repository that carries an ``external-code: <id>`` comment line (any path) must be registered,
  must be Python, and is scanned in strict mode. Every registered file is scanned in strict mode too.
* Strict mode (imported code): import allow-list, no reference to a code-execution or process name (resolved through
  import aliases, so ``import os as o; o.system`` and ``e = exec`` are seen), no string key naming such a name.
* The Blender bridge sources (``modules/mjbx/blender/mjbx_blender``) get the ban list without the allow-list.
* Registry entries: https source, tag or commit version, SPDX id on the allow list, files inside the repository,
  test and mutation-test files that exist, are distinct and name the piece, upstream hash, ``bpy.app.background`` guard.
"""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BRIDGE_REL = "modules/mjbx/blender/mjbx_blender"
LAUNCHER_REL = BRIDGE_REL + "/bridge.py"
MARKER_RE = re.compile(r"^[ \t]*(?:#|//|--|/\*|\*)[ \t]*external-code:[ \t]*(\S+)", re.M)
ALLOWED_SPDX = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Zlib"}
PY_SUFFIXES = {".py", ".pyw"}
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache"}
TEXT_SUFFIXES = {".py", ".pyw", ".toml", ".json", ".md", ".txt", ".js", ".mjs", ".ts", ".rs", ".c", ".h", ".cpp",
                 ".yml", ".yaml", ".sh", ".ps1", ".cfg", ".ini"}
MAX_TEXT = 2 * 1024 * 1024

#: any import of these (or a submodule) is a finding; ``subprocess`` is handled apart (host launcher only)
BANNED_MODULES = {"socket", "_socket", "socketserver", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp",
                  "asyncio", "ssl", "xmlrpc", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "websocket",
                  "websockets", "wsgiref", "multiprocessing", "select", "selectors", "pydoc", "webbrowser", "cgi",
                  "pickle", "cPickle", "marshal", "shelve", "ctypes", "_ctypes", "cffi", "runpy", "importlib",
                  "zipimport", "pkgutil", "imp", "code", "codeop", "pty", "_winapi", "nt", "posix", "_posixsubprocess",
                  "builtins", "__builtin__", "os.system", "os.popen", "os.startfile", "os.fork", "os.posix_spawn",
                  "os.posix_spawnp"}
#: dotted names (after alias resolution) that are findings when referenced, call or not
BANNED_DOTTED = {"bpy.utils.execfile", "bpy.ops.script.python_file_run", "os.system", "os.popen", "os.startfile",
                 "os.fork", "os.forkpty", "os.posix_spawn", "os.posix_spawnp", "sys.modules"}
BANNED_DOTTED_RE = re.compile(r"^os\.(exec|spawn)[a-z]*$")
#: builtin names whose bare reference is a finding (aliasing ``e = exec`` is a reference)
BANNED_NAMES = {"exec", "eval", "compile", "__import__", "breakpoint", "execfile", "__builtins__", "__builtin__",
                "builtins"}
#: attribute names that are a finding on any object
BANNED_ATTRS = {"as_module", "python_file_run", "execfile", "__builtins__"}
#: exact string constants that are a finding in strict code (getattr(x, "exec"), table["eval"], ...)
BANNED_STRINGS = BANNED_NAMES | BANNED_ATTRS | {"system", "popen", "startfile", "spawnl", "execv", "posix_spawn"}
STRICT_IMPORT_ALLOW = {"bpy", "bmesh", "mathutils", "bpy_extras", "math", "json", "re", "dataclasses", "typing",
                       "numpy", "collections", "itertools", "functools", "enum", "abc", "copy", "operator", "fractions",
                       "decimal", "struct", "array", "hashlib", "time", "os", "sys", "pathlib", "io", "contextlib",
                       "logging", "traceback", "ast", "__future__"}
VERSION_RE = re.compile(r"^(?:v?\d+(?:\.\d+){1,3}(?:[-+.][0-9A-Za-z.]+)?|[0-9a-f]{7,40})$")
REQUIRED = ("id", "source", "version", "spdx", "files", "tests", "mutation_tests", "downloads", "upstream_sha256")


def _aliases(tree):
    """name -> dotted origin for every import in the tree (``import a.b as c``, ``from a import b as c``)."""
    amap = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                amap[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                amap[a.asname or a.name] = f"{n.module}.{a.name}"
    return amap


def _dotted(node, amap):
    """The dotted spelling of a Name/Attribute chain with its root resolved through ``amap``; None otherwise."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(amap.get(node.id, node.id))
    return ".".join(reversed(parts))


def _banned_dotted(d):
    return d in BANNED_DOTTED or bool(BANNED_DOTTED_RE.match(d))


def scan_source(text, name="<src>", allow_subprocess=False, strict=False):
    """Findings (strings) for one Python source text. ``strict`` is for imported code."""
    try:
        tree = ast.parse(text.lstrip("﻿"))
    except (SyntaxError, ValueError) as e:
        return [f"{name}: does not parse: {getattr(e, 'msg', e)}"]
    amap = _aliases(tree)
    out = []

    def add(n, msg):
        out.append(f"{name}:{getattr(n, 'lineno', 0)}: {msg}")

    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                mods = []
            else:
                mods = [n.module or ""] + [f"{n.module}.{a.name}" for a in n.names]
        for m in mods:
            top = m.split(".")[0]
            if top in BANNED_MODULES or any(m == b or m.startswith(b + ".") for b in BANNED_MODULES):
                add(n, f"forbidden import {m}")
            if top == "subprocess" and not allow_subprocess:
                add(n, "subprocess outside the host launcher")
        if strict and isinstance(n, (ast.Import, ast.ImportFrom)):
            roots = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [
                "." if n.level else (n.module or "").split(".")[0]]
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                add(n, "star import in imported code")
            for r in roots:
                if r not in STRICT_IMPORT_ALLOW and r not in BANNED_MODULES and r != "subprocess":
                    add(n, f"import {r} is not on the allow-list for imported code")
        if isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            add(n, f"forbidden name {n.id}")
        if isinstance(n, ast.Attribute):
            d = _dotted(n, amap)
            if n.attr in BANNED_ATTRS:
                add(n, f"forbidden attribute {n.attr}")
            elif n.attr in BANNED_NAMES and n.attr != "builtins":
                if d != "re.compile":
                    add(n, f"forbidden attribute {n.attr}")
            elif d and _banned_dotted(d):
                add(n, f"forbidden reference {d}")
        if isinstance(n, ast.Name) and n.id in amap and _banned_dotted(amap[n.id]):
            add(n, f"forbidden reference {amap[n.id]}")
        if strict:
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in BANNED_STRINGS:
                add(n, f"string names a forbidden construct: {n.value}")
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "setattr", "hasattr",
                                                                                         "vars", "globals", "locals"):
                if n.func.id in ("vars", "globals", "locals") or (len(n.args) >= 2 and not isinstance(n.args[1], ast.Constant)):
                    add(n, f"{n.func.id} with a computed name or namespace")
    return out


def _is_bpy_import(n):
    return (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "bpy" for a in n.names)) or (
        isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] == "bpy")


def uses_bpy(text):
    try:
        return any(_is_bpy_import(n) for n in ast.walk(ast.parse(text.lstrip("﻿"))))
    except (SyntaxError, ValueError):
        return True


def _exits(stmts):
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Raise):
                return True
            if isinstance(n, ast.Call):
                f = n.func
                nm = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if nm in ("exit", "_exit", "quit"):
                    return True
    return False


def has_background_guard(text):
    """True when the first statement after the imports (and a docstring) is
    ``if not bpy.app.background: <raise or exit>`` (or the same with an else branch)."""
    try:
        tree = ast.parse(text.lstrip("﻿"))
    except (SyntaxError, ValueError):
        return False
    amap = _aliases(tree)
    for i, s in enumerate(tree.body):
        if isinstance(s, (ast.Import, ast.ImportFrom)) or (
                i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)):
            continue
        if not isinstance(s, ast.If):
            return False
        t = s.test
        neg = isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not)
        inner = t.operand if neg else t
        if _dotted(inner, amap) != "bpy.app.background":
            return False
        return _exits(s.body if neg else s.orelse)
    return False


def _inside(repo, rel):
    """The resolved path of ``rel`` when it stays inside ``repo`` (symlinks and ``..`` resolved); else None."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return None
    root = Path(repo).resolve()
    p = (root / rel).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    return p


def _read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def _entry_findings(e, repo, tag):
    out = []
    for k in REQUIRED:
        if k not in e or e[k] in ("", None, [], {}) and k != "downloads":
            out.append(f"{tag}: {k} missing")
    ident = e.get("id")
    if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", ident):
        out.append(f"{tag}: id must be a simple string")
        ident = None
    if e.get("downloads") is not False:
        out.append(f"{tag}: downloads must be false (rule 7)")
    if e.get("spdx") not in ALLOWED_SPDX:
        out.append(f"{tag}: licence {e.get('spdx')!r} not on the allow list")
    if not str(e.get("source", "")).startswith("https://"):
        out.append(f"{tag}: source must be an https URL")
    v = e.get("version")
    if not isinstance(v, str) or not VERSION_RE.match(v):
        out.append(f"{tag}: version must be a release tag or a commit hash, not {v!r} (rule 4)")
    files, tests, muts = (e.get(k) for k in ("files", "tests", "mutation_tests"))
    for k, lst in (("files", files), ("tests", tests), ("mutation_tests", muts)):
        if not isinstance(lst, list) or not all(isinstance(x, str) for x in lst):
            out.append(f"{tag}: {k} must be a list of paths")
            return out
    if set(tests) & set(muts):
        out.append(f"{tag}: tests and mutation_tests must be different files (rule 5)")
    hashes = e.get("upstream_sha256")
    if not isinstance(hashes, dict):
        hashes = {}
        out.append(f"{tag}: upstream_sha256 must map each file to its upstream hash (rule 6)")
    opts = e.get("optimisations", [])
    if not isinstance(opts, list):
        out.append(f"{tag}: optimisations must be a list")
        opts = []
    opt_ok = bool(opts)
    for o in opts:
        m = _inside(repo, o.get("measurement")) if isinstance(o, dict) else None
        if m is None or not m.is_file() or m.name.lower().startswith("readme") or m.suffix not in {".md", ".json", ".txt"}:
            out.append(f"{tag}: optimisation needs a measurement file inside the repository, not a README (rule 6)")
            opt_ok = False
        elif ident and ident not in _read(m):
            out.append(f"{tag}: measurement file does not name the piece {ident}")
            opt_ok = False
    names = {Path(f).stem for f in files}
    for k, lst, pat in (("tests", tests, "test"), ("mutation_tests", muts, "mutation_test")):
        for p in lst:
            f = _inside(repo, p)
            if f is None or not f.is_file():
                out.append(f"{tag}: {k} path not found inside the repository: {p}")
                continue
            if f.suffix != ".py" or not re.match(r"^(test_.*|.*_test)\.py$", f.name):
                out.append(f"{tag}: {k} file must be a pytest file (test_*.py): {p}")
                continue
            t = _read(f)
            if not (ident and ident in t or any(s in t for s in names)):
                out.append(f"{tag}: {k} file {p} does not name the piece")
            if k == "mutation_tests" and not re.search(r"mutant|mutation", t, re.I):
                out.append(f"{tag}: mutation test file {p} mentions no mutant")
    for p in files:
        f = _inside(repo, p)
        if f is None or not f.is_file():
            out.append(f"{tag}: files path not found inside the repository: {p}")
            continue
        if f.suffix not in PY_SUFFIXES:
            out.append(f"{tag}: registered file {p} is not Python source; rules 1-3 cannot be checked, so it is rejected")
            continue
        try:
            t = _read(f)
        except (OSError, UnicodeDecodeError) as ex:
            out.append(f"{p}: unreadable: {ex}")
            continue
        out += scan_source(t, p, strict=True)
        m = MARKER_RE.search(t)
        if not m or m.group(1) != ident:
            out.append(f"{p}: marker 'external-code: {ident}' missing or names another entry")
        if not re.search(r"licen[cs]e", "\n".join(t.splitlines()[:60]), re.I):
            out.append(f"{p}: licence text missing from the file header (rule 4)")
        if uses_bpy(t) and not has_background_guard(t):
            out.append(f"{p}: no module-level 'if not bpy.app.background' guard after the imports (rule 3)")
        up = hashes.get(p)
        if not isinstance(up, str) or not re.fullmatch(r"[0-9a-f]{64}", up):
            out.append(f"{p}: upstream_sha256 missing or not a sha256 (rule 6)")
        elif up != hashlib.sha256(f.read_bytes()).hexdigest() and not opt_ok:
            out.append(f"{p}: differs from upstream and has no measured optimisation entry (rule 6)")
    return out


def check_registry(doc, repo=REPO):
    """Findings for a registry document; files are looked up under ``repo``."""
    if not isinstance(doc, dict) or doc.get("schema") != "external-code/1" or not isinstance(doc.get("entries"), list):
        return ["registry: schema must be external-code/1 with an entries list"]
    out, seen = [], set()
    for i, e in enumerate(doc["entries"]):
        tag = f"entry {i}"
        if not isinstance(e, dict):
            out.append(f"{tag}: not an object")
            continue
        ident = e.get("id")
        tag = f"entry {ident if isinstance(ident, str) else i}"
        try:
            if not isinstance(ident, str) or not ident or ident in seen:
                out.append(f"{tag}: id missing or duplicated")
            else:
                seen.add(ident)
            out += _entry_findings(e, repo, tag)
        except Exception as ex:  # a broken entry is a finding, never a crash
            out.append(f"{tag}: could not be checked: {type(ex).__name__}")
    return out


def _walk(repo):
    repo = Path(repo)
    stack = [repo]
    while stack:
        d = stack.pop()
        try:
            kids = sorted(d.iterdir())
        except OSError:
            continue
        for k in kids:
            if k.is_symlink():
                continue
            if k.is_dir():
                if k.name not in SKIP_DIRS:
                    stack.append(k)
            elif k.is_file():
                yield k


def manifest_findings(text, name):
    """``network`` in a ``[permissions]`` table of a Blender extension manifest."""
    m = re.search(r"^\[permissions\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    if m and re.search(r"^\s*network\s*=", m.group(1), re.M):
        return [f"{name}: manifest asks for the network permission (rule 1)"]
    return []


def check_repo(repo=REPO):
    repo = Path(repo)
    reg = repo / "docs" / "external_code.json"
    try:
        doc = json.loads(reg.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["registry: unreadable: %s" % e], 2
    out = check_registry(doc, repo)
    registered = set()
    for e in doc.get("entries", []) if isinstance(doc, dict) and isinstance(doc.get("entries"), list) else []:
        if isinstance(e, dict) and isinstance(e.get("files"), list):
            for p in e["files"]:
                r = _inside(repo, p)
                if r is not None:
                    registered.add(r.relative_to(repo.resolve()).as_posix())
    root = repo.resolve()
    for f in _walk(root):
        rel = f.relative_to(root).as_posix()
        in_bridge = rel.startswith(BRIDGE_REL + "/") and f.suffix in PY_SUFFIXES
        if not (in_bridge or f.suffix in TEXT_SUFFIXES or f.name == "blender_manifest.toml"):
            continue
        try:
            if f.stat().st_size > MAX_TEXT:
                continue
            t = _read(f)
        except (OSError, UnicodeDecodeError) as ex:
            if in_bridge:
                out.append(f"{rel}: unreadable: {ex}")
            continue
        if f.name == "blender_manifest.toml":
            out += manifest_findings(t, rel)
        if in_bridge:
            out += scan_source(t, rel, allow_subprocess=rel == LAUNCHER_REL)
        if f.suffix not in PY_SUFFIXES and f.suffix != ".md" and MARKER_RE.search(t):
            out.append(f"{rel}: carries the external-code marker but is not Python source (rejected)")
        elif f.suffix in PY_SUFFIXES and MARKER_RE.search(t):
            if rel not in registered:
                out.append(f"{rel}: carries the external-code marker but has no registry entry")
                out += scan_source(t, rel, strict=True)
    return out, 1 if out else 0


def main():
    out, code = check_repo(REPO)
    for line in out:
        print(line)
    print("external-code guard:", "FAIL" if out else "ok")
    return code


if __name__ == "__main__":
    sys.exit(main())
