"""Enforce docs/EXTERNAL_CODE.md: no server, no code execution, provenance for every imported file.

``python -I modules/mjbx/tools/external_code_guard.py`` exits 0 when clean, 1 with findings, 2 on a bad registry.
Only the standard library is used. The scan reads syntax trees; it never imports or runs the scanned code.
"""
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REGISTRY = REPO / "docs" / "external_code.json"
BRIDGE = REPO / "modules" / "mjbx" / "blender" / "mjbx_blender"
MARKER = "external-code:"
ALLOWED_SPDX = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Zlib"}
FORBIDDEN_MODULES = {"socket", "socketserver", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "asyncio",
                     "ssl", "xmlrpc", "ftplib", "smtplib", "telnetlib", "websocket", "websockets", "runpy", "importlib",
                     "code", "codeop", "pty", "multiprocessing.connection"}
FORBIDDEN_CALLS = {"exec", "eval", "compile", "__import__"}
SUBPROCESS_OK = {"bridge.py"}
REQUIRED = ("source", "version", "spdx", "files", "tests", "mutation_tests", "downloads")


def scan_source(text, name="<src>", allow_subprocess=False, strict=False):
    """Findings (strings) for one Python source text. ``strict`` (imported code) also rejects getattr with a computed name."""
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [f"{name}: does not parse: {e.msg}"]
    out = []
    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods = [n.module or ""] + [f"{n.module}.{a.name}" for a in n.names] if n.module else [a.name for a in n.names]
        for m in mods:
            if m.split(".")[0] in FORBIDDEN_MODULES or m in FORBIDDEN_MODULES:
                out.append(f"{name}:{n.lineno}: forbidden import {m}")
            if m.split(".")[0] == "subprocess" and not allow_subprocess:
                out.append(f"{name}:{n.lineno}: subprocess outside the host launcher")
        if isinstance(n, ast.Call):
            f = n.func
            fn = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
            if fn in FORBIDDEN_CALLS and not (isinstance(f, ast.Attribute) and fn == "compile"
                                              and isinstance(f.value, ast.Name) and f.value.id == "re"):
                out.append(f"{name}:{n.lineno}: forbidden call {fn}()")
            if strict and isinstance(f, ast.Name) and f.id == "getattr" and len(n.args) >= 2 and not isinstance(n.args[1], ast.Constant):
                out.append(f"{name}:{n.lineno}: getattr with a computed name")
    return out


def has_background_guard(text):
    """True when the file reads ``bpy.app.background`` and raises or exits on the false branch."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and "bpy.app.background" in ast.unparse(n.test):
            neg = isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not)
            body = n.body if neg else n.orelse
            if any(isinstance(b, (ast.Raise,)) or "exit" in ast.unparse(b) for b in body):
                return True
    return False


def check_registry(doc, repo=REPO):
    """Findings for a registry document; files are looked up under ``repo``."""
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != "external-code/1" or not isinstance(doc.get("entries"), list):
        return ["registry: schema must be external-code/1 with an entries list"]
    seen = set()
    for i, e in enumerate(doc["entries"]):
        tag = f"entry {i}"
        if not isinstance(e, dict):
            out.append(f"{tag}: not an object")
            continue
        tag = f"entry {e.get('id', i)}"
        if not e.get("id") or e["id"] in seen:
            out.append(f"{tag}: id missing or duplicated")
        seen.add(e.get("id"))
        for k in REQUIRED:
            if k not in e or e[k] in ("", None, []):
                out.append(f"{tag}: {k} missing")
        if e.get("downloads") is not False:
            out.append(f"{tag}: downloads must be false (rule 7)")
        if e.get("spdx") not in ALLOWED_SPDX:
            out.append(f"{tag}: licence {e.get('spdx')!r} not on the allow list")
        if not str(e.get("source", "")).startswith("https://"):
            out.append(f"{tag}: source must be an https URL")
        for k in ("files", "tests", "mutation_tests"):
            for p in e.get(k) or []:
                if not (Path(repo) / p).is_file():
                    out.append(f"{tag}: {k} path not found: {p}")
        for o in e.get("optimisations", []):
            if not isinstance(o, dict) or not o.get("measurement") or not (Path(repo) / o["measurement"]).is_file():
                out.append(f"{tag}: optimisation without an existing measurement file (rule 6)")
        for p in e.get("files") or []:
            f = Path(repo) / p
            if f.is_file() and f.suffix == ".py":
                t = f.read_text(encoding="utf-8")
                out += scan_source(t, p, strict=True)
                if f"{MARKER} {e.get('id')}" not in t:
                    out.append(f"{p}: marker '{MARKER} {e.get('id')}' missing")
                if "import bpy" in t and not has_background_guard(t):
                    out.append(f"{p}: no bpy.app.background guard (rule 3)")
    return out


def check_repo(repo=REPO):
    repo = Path(repo)
    out = []
    reg = repo / "docs" / "external_code.json"
    try:
        doc = json.loads(reg.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["registry: unreadable: %s" % e], 2
    out += check_registry(doc, repo)
    registered = {p for e in doc.get("entries", []) if isinstance(e, dict) for p in e.get("files") or []}
    bridge = repo / "modules" / "mjbx" / "blender" / "mjbx_blender"
    for f in sorted(bridge.rglob("*.py")):
        rel = f.relative_to(repo).as_posix()
        t = f.read_text(encoding="utf-8")
        out += scan_source(t, rel, allow_subprocess=f.name in SUBPROCESS_OK)
        if MARKER in t and rel not in registered:
            out.append(f"{rel}: carries the {MARKER} marker but has no registry entry")
    return out, 1 if out else 0


def main():
    out, code = check_repo(REPO)
    for line in out:
        print(line)
    print("external-code guard:", "FAIL" if out else "ok")
    return code


if __name__ == "__main__":
    sys.exit(main())
