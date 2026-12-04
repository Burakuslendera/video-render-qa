"""external_code_guard: every rule of docs/EXTERNAL_CODE.md has a test and a mutant that must be caught."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "external_code_guard.py"
spec = importlib.util.spec_from_file_location("external_code_guard", SRC)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

CLEAN = "import json\nimport ast\nx = ast.literal_eval('1')\nimport re\nr = re.compile('a')\n"
PIECE = ('# external-code: demo\n# License: MIT (c) upstream authors\nimport bpy\n'
         'if not bpy.app.background:\n    raise SystemExit("run with blender -b")\nx = 1\n')


# --- rule 1 and 2: the scanner ---------------------------------------------------------------------------------

def test_clean_source_passes():
    assert g.scan_source(CLEAN) == []
    assert g.scan_source(CLEAN, strict=True) == []


@pytest.mark.parametrize("src", [
    "import socket", "from socket import socket", "import socketserver", "import http.server", "from http import server",
    "import urllib.request", "from urllib import request", "import requests", "import asyncio", "import ssl",
    "import xmlrpc.server", "import importlib", "import runpy", "import websockets", "import multiprocessing.connection",
    "import _socket", "from wsgiref.simple_server import make_server", "from multiprocessing.managers import BaseManager",
    "import multiprocessing", "import select", "import selectors", "import pydoc", "import webbrowser",
])
def test_network_and_server_modules_are_caught(src):
    assert g.scan_source(src), src


@pytest.mark.parametrize("src", ["import pickle", "import marshal", "import ctypes", "from ctypes import CDLL",
                                 "import zipimport", "import code", "import _winapi", "import nt", "import builtins",
                                 "import _posixsubprocess", "import shelve"])
def test_unsafe_loader_and_native_modules_are_caught(src):
    assert g.scan_source(src), src


@pytest.mark.parametrize("src", [
    "exec('1')", "eval('1')", "compile('1','a','exec')", "__import__('os')", "breakpoint()",
    "e = exec\ne('1')", "list(map(exec, ['1']))", "@exec\ndef f(): pass", "f = lambda x=eval: x('1')",
    "import builtins\nbuiltins.exec('1')", "getattr(__builtins__, 'exec')", "__builtins__['exec']('1')",
    "vars(__builtins__)['eval']('1')", "x = obj.compile('a')", "obj.exec('a')",
])
def test_code_execution_references_are_caught(src):
    assert g.scan_source(src), src


def test_only_re_compile_is_exempt():
    assert g.scan_source("import re\nre.compile('a')") == []
    assert g.scan_source("import re as r\nr.compile('a')") == []
    assert g.scan_source("from re import compile as c\nc('a')") == []
    assert g.scan_source("obj.compile('a')")
    assert g.scan_source("import regex\nregex.compile('a')")


@pytest.mark.parametrize("src", [
    "import bpy\nbpy.utils.execfile('x.py')", "import bpy as b\nb.utils.execfile('x.py')",
    "from bpy import utils\nutils.execfile('x.py')", "import bpy\nbpy.data.texts['a'].as_module()",
    "import bpy\nbpy.ops.script.python_file_run(filepath='x')", "from bpy.ops import script\nscript.python_file_run()",
    "t.as_module()", "from bpy.utils import execfile\nexecfile('x')",
])
def test_blender_execution_entry_points_are_caught(src):
    assert g.scan_source(src), src


@pytest.mark.parametrize("src", [
    "import os\nos.system('x')", "import os\nos.popen('x')", "import os\nos.execv('a', [])", "import os\nos.execvp('a', [])",
    "import os\nos.spawnl(0, 'a')", "import os\nos.spawnvp(0, 'a', [])", "import os\nos.startfile('x')",
    "import os\nos.posix_spawn('a', [], {})", "import os as o\no.system('x')", "from os import system\nsystem('x')",
    "from os import system as s\ns('x')", "from os import popen", "import os\nos.fork()",
])
def test_process_launch_through_os_is_caught_including_aliases(src):
    assert g.scan_source(src), src


def test_os_path_and_getenv_are_fine():
    assert g.scan_source("import os\nos.path.join('a','b')\nos.getenv('X')") == []


def test_subprocess_only_for_the_launcher():
    for s in ("import subprocess", "from subprocess import run", "import subprocess as sp"):
        assert g.scan_source(s), s
        assert g.scan_source(s, allow_subprocess=True) == [], s


def test_strict_rejects_computed_getattr_only_for_imported_code():
    s = "getattr(o, name)"
    assert g.scan_source(s) == []
    assert g.scan_source(s, strict=True)
    assert g.scan_source("getattr(o, 'x')", strict=True) == []
    assert g.scan_source("globals()", strict=True)


@pytest.mark.parametrize("src", ["getattr(o, 'exec')", "d['eval']", "getattr(os, 'system')", "x = 'popen'"])
def test_strict_rejects_string_keys_naming_forbidden_constructs(src):
    assert g.scan_source(src, strict=True), src
    assert g.scan_source(src) == []  # bridge mode does not look at string constants


def test_strict_import_allow_list():
    assert g.scan_source("import bpy\nimport mathutils\nimport json", strict=True) == []
    assert g.scan_source("import numpy as np", strict=True) == []
    for s in ("import secrets", "import tempfile", "from . import x", "import shutil", "from x import *"):
        assert g.scan_source(s, strict=True), s
    assert g.scan_source("import secrets") == []


def test_syntax_error_is_a_finding_not_a_pass():
    assert g.scan_source("def (")


def test_bom_file_parses():
    assert g.scan_source("﻿import json\n") == []
    assert g.scan_source("﻿import socket\n")


# --- rule 3 ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("src,ok", [
    (PIECE, True),
    ("import bpy\nif bpy.app.background:\n    pass\nelse:\n    raise RuntimeError()\n", True),
    ("from bpy import app\nif not app.background:\n    raise SystemExit()\n", True),
    ("import bpy as b\nif not b.app.background:\n    import sys\n    sys.exit(1)\n", True),
    ('"""doc"""\nimport bpy\nif not bpy.app.background:\n    raise SystemExit()\n', True),
    ("import bpy\nx = bpy.app.background\n", False),
    ("import bpy\nif not bpy.app.background:\n    print('will not exit')\n", False),
    ("import bpy\nif not bpy.app.background:\n    pass\n", False),
    ("import bpy\n", False),
    ("import bpy\nbpy.ops.wm.save_mainfile()\nif not bpy.app.background:\n    raise SystemExit()\n", False),
    ("import bpy\ndef main():\n    if not bpy.app.background:\n        raise SystemExit()\n", False),
    ("import bpy\nif bpy.app.background:\n    raise SystemExit()\n", False),
    ("import bpy\nif not bpy.app.foreground_thing:\n    raise SystemExit()\n", False),
    ("def (", False),
])
def test_background_guard_detection(src, ok):
    assert g.has_background_guard(src) is ok


@pytest.mark.parametrize("src", ["import bpy", "from bpy import app", "import bpy.types", "from bpy.types import Operator",
                                 "import bpy as b"])
def test_every_bpy_import_form_counts_as_blender_code(src):
    assert g.uses_bpy(src)
    assert not g.uses_bpy("import json\nx = 'bpy'\n")


# --- registry --------------------------------------------------------------------------------------------------

def entry(**kw):
    e = {"id": "demo", "source": "https://example.com/x", "version": "1.2.3", "spdx": "MIT",
         "files": ["pkg/demo.py"], "tests": ["tests/test_demo.py"], "mutation_tests": ["tests/test_demo_mutants.py"],
         "downloads": False, "upstream_sha256": {"pkg/demo.py": hashlib.sha256(PIECE.encode()).hexdigest()}}
    e.update(kw)
    return e


def doc(*entries):
    return {"schema": "external-code/1", "entries": list(entries)}


@pytest.fixture
def repo(tmp_path):
    for n, t in (("pkg/demo.py", PIECE), ("tests/test_demo.py", "import demo\n"),
                 ("tests/test_demo_mutants.py", "# mutants of demo\n"), ("docs/meas.md", "demo: 1.0 s vs 2.0 s\n"),
                 ("docs/README.md", "demo\n")):
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(t.encode())
    return tmp_path


def test_good_entry_passes(repo):
    assert g.check_registry(doc(entry()), repo) == []


def test_changed_file_with_measured_optimisation_passes(repo):
    (repo / "pkg/demo.py").write_bytes((PIECE + "y = 2\n").encode())
    assert g.check_registry(doc(entry()), repo)
    ok = entry(optimisations=[{"measurement": "docs/meas.md"}])
    assert g.check_registry(doc(ok), repo) == []


def test_empty_registry_passes(repo):
    assert g.check_registry(doc(), repo) == []


MUTANTS = {
    "no source": lambda e: e.pop("source"),
    "http source": lambda e: e.update(source="http://example.com/x"),
    "no version": lambda e: e.update(version=""),
    "version latest": lambda e: e.update(version="latest"),
    "version main": lambda e: e.update(version="main"),
    "version v-less word": lambda e: e.update(version="stable"),
    "no licence": lambda e: e.pop("spdx"),
    "gpl licence": lambda e: e.update(spdx="GPL-3.0-only"),
    "downloads true": lambda e: e.update(downloads=True),
    "downloads missing": lambda e: e.pop("downloads"),
    "downloads string": lambda e: e.update(downloads="no"),
    "downloads zero": lambda e: e.update(downloads=0),
    "downloads null": lambda e: e.update(downloads=None),
    "no tests": lambda e: e.update(tests=[]),
    "no mutation tests": lambda e: e.pop("mutation_tests"),
    "missing test file": lambda e: e.update(tests=["tests/nope.py"]),
    "missing mutation file": lambda e: e.update(mutation_tests=["tests/nope.py"]),
    "missing file": lambda e: e.update(files=["pkg/nope.py"]),
    "tests is a README": lambda e: e.update(tests=["docs/README.md"]),
    "mutation tests is a README": lambda e: e.update(mutation_tests=["docs/README.md"]),
    "tests equal mutation tests": lambda e: e.update(mutation_tests=["tests/test_demo.py"]),
    "tests not naming the piece": lambda e: e.update(tests=["tests/test_other.py"]),
    "mutation file without the word": lambda e: e.update(mutation_tests=["tests/test_plain.py"]),
    "optimisation without measurement": lambda e: e.update(optimisations=[{"why": "faster"}]),
    "optimisation with missing file": lambda e: e.update(optimisations=[{"measurement": "docs/gone.md"}]),
    "optimisation measured by README": lambda e: e.update(optimisations=[{"measurement": "docs/README.md"}]),
    "optimisation not a list": lambda e: e.update(optimisations=True),
    "optimisation entry not a dict": lambda e: e.update(optimisations=["x"]),
    "no upstream hash": lambda e: e.pop("upstream_sha256"),
    "wrong upstream hash": lambda e: e.update(upstream_sha256={"pkg/demo.py": "0" * 64}),
    "malformed upstream hash": lambda e: e.update(upstream_sha256={"pkg/demo.py": "abc"}),
    "no id": lambda e: e.pop("id"),
    "id not a string": lambda e: e.update(id=["a"]),
    "files not a list": lambda e: e.update(files="pkg/demo.py"),
    "files holds a number": lambda e: e.update(files=[1]),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_registry_mutants_are_caught(repo, name):
    for p in ("tests/test_other.py", "tests/test_plain.py"):
        (repo / p).write_text("x = 1\n" if "plain" in p else "# mutant\n", encoding="utf-8")
    e = entry()
    MUTANTS[name](e)
    assert g.check_registry(doc(e), repo), name


def test_duplicate_ids_are_caught(repo):
    assert g.check_registry(doc(entry(), entry()), repo)


@pytest.mark.parametrize("bad", [None, [], {"schema": "x", "entries": []}, {"schema": "external-code/1"},
                                 {"schema": "external-code/1", "entries": {}}, doc("str"), doc(1), doc([])])
def test_malformed_registry_is_a_finding_not_a_crash(repo, bad):
    assert g.check_registry(bad, repo)


# M3: paths
def test_paths_outside_the_repository_are_rejected(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "o.py").write_text(PIECE, encoding="utf-8")
    for k in ("files", "tests", "mutation_tests"):
        for bad in ("../" + outside.name + "/o.py", str(outside / "o.py"), "pkg/../../" + outside.name + "/o.py"):
            e = entry()
            e[k] = [bad]
            assert g.check_registry(doc(e), repo), (k, bad)
    e = entry(optimisations=[{"measurement": str(outside / "o.py")}])
    assert g.check_registry(doc(e), repo)


def test_symlink_pointing_outside_is_rejected(repo, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "o.py").write_text(PIECE, encoding="utf-8")
    link = repo / "pkg" / "link.py"
    try:
        os.symlink(outside / "o.py", link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks need a privilege on this machine; the .. and absolute cases run everywhere")
    assert g.check_registry(doc(entry(files=["pkg/link.py"])), repo)


def test_inside_resolves_dotdot_that_stays_inside(repo):
    assert g._inside(repo, "pkg/../pkg/demo.py") is not None
    assert g._inside(repo, "pkg/../../x") is None
    assert g._inside(repo, "") is None and g._inside(repo, None) is None


# M2: registered non-python files
@pytest.mark.parametrize("name", ["lib.pyd", "lib.so", "lib.dll", "x.whl", "x.js", "x.py.txt"])
def test_registered_non_python_files_are_rejected(repo, name):
    (repo / "pkg" / name).write_bytes(b"MZ")
    e = entry(files=["pkg/" + name], upstream_sha256={"pkg/" + name: "0" * 64})
    out = g.check_registry(doc(e), repo)
    assert any("not Python" in x for x in out), out


# rule 3-4 on registered files
FILE_MUTANTS = {
    "socket": PIECE + "import socket\n",
    "exec": PIECE + "exec('1')\n",
    "alias exec": PIECE + "e = exec\n",
    "pickle": PIECE + "import pickle\n",
    "computed getattr": PIECE + "getattr(o, n)\n",
    "import not on the allow-list": PIECE + "import tempfile\n",
    "no background guard": PIECE.replace("if not bpy.app.background:\n    raise SystemExit(\"run with blender -b\")\n", ""),
    "from-bpy without guard": PIECE.replace("import bpy\n", "from bpy import app\n").replace(
        "if not bpy.app.background:\n    raise SystemExit(\"run with blender -b\")\n", ""),
    "guard after side effects": PIECE.replace("import bpy\n", "import bpy\nbpy.ops.wm.save_mainfile()\n"),
    "marker missing": PIECE.replace("# external-code: demo\n", ""),
    "marker names another id": PIECE.replace("demo", "dem", 1),
    "no licence in header": PIECE.replace("# License: MIT (c) upstream authors\n", ""),
}


@pytest.mark.parametrize("name", sorted(FILE_MUTANTS))
def test_imported_file_mutants_are_caught(repo, name):
    t = FILE_MUTANTS[name]
    (repo / "pkg/demo.py").write_bytes(t.encode("utf-8"))
    e = entry(upstream_sha256={"pkg/demo.py": hashlib.sha256(t.encode()).hexdigest()})
    assert g.check_registry(doc(e), repo), name


def test_marker_id_must_match_exactly_not_as_a_prefix(repo):
    (repo / "pkg/demo.py").write_text(PIECE.replace("external-code: demo", "external-code: demo2"), encoding="utf-8")
    assert g.check_registry(doc(entry(upstream_sha256={"pkg/demo.py": "0" * 64})), repo)


def test_bom_in_a_registered_file_is_accepted(repo):
    t = "﻿" + PIECE
    (repo / "pkg/demo.py").write_bytes(t.encode("utf-8"))
    e = entry(upstream_sha256={"pkg/demo.py": hashlib.sha256(t.encode("utf-8")).hexdigest()})
    assert g.check_registry(doc(e), repo) == []


def test_non_utf8_source_is_a_finding_not_a_crash(repo):
    (repo / "pkg/demo.py").write_bytes(b"# external-code: demo\nx = '\xff\xfe'\n")
    assert g.check_registry(doc(entry()), repo)


# --- whole repository (B1) ------------------------------------------------------------------------------------

def make_repo(tmp_path, files, registry=None):
    for n, t in files.items():
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(t.encode("utf-8"))
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "external_code.json").write_text(json.dumps(doc() if registry is None else registry), encoding="utf-8")
    return tmp_path


B = "modules/mjbx/blender/mjbx_blender"


def test_repo_check_clean(tmp_path):
    r = make_repo(tmp_path, {B + "/a.py": CLEAN, B + "/bridge.py": "import subprocess\n"})
    assert g.check_repo(r) == ([], 0)


@pytest.mark.parametrize("where", ["modules/mjbx/blender/addons/srv.py", "python/src/render_qa/ext.py", "x.py",
                                   "modules/physanim/blender/y.pyw", B + "/deep/er/z.py", "tools/t.py"])
def test_marked_file_anywhere_with_socket_and_exec_fails(tmp_path, where):
    r = make_repo(tmp_path, {where: "# external-code: x\nimport socket\nexec(input())\n"})
    out, code = g.check_repo(r)
    assert code == 1
    assert any("no registry entry" in x for x in out)
    assert any("socket" in x for x in out) and any("exec" in x for x in out)


def test_marked_non_python_file_is_rejected(tmp_path):
    for n in ("a.js", "b.toml", "c.rs"):
        r = make_repo(tmp_path, {"x/" + n: "// external-code: x\n" if n != "b.toml" else "# external-code: x\n"})
    out, code = g.check_repo(r)
    assert code == 1 and len([x for x in out if "not Python" in x]) == 3


def test_marker_words_in_a_doc_or_a_string_are_not_markers(tmp_path):
    r = make_repo(tmp_path, {"docs/x.md": "# external-code: x\n", "a.py": 'S = "# external-code: x"\n',
                             "b.py": "# see external-code: x in the docs\n"})
    assert g.check_repo(r) == ([], 0)


def test_registered_marked_file_in_the_repo_passes_end_to_end(tmp_path):
    files = {"pkg/demo.py": PIECE, "tests/test_demo.py": "import demo\n", "tests/test_demo_mutants.py": "# mutants of demo\n"}
    r = make_repo(tmp_path, files, doc(entry()))
    assert g.check_repo(r) == ([], 0)


def test_repo_check_bridge_findings(tmp_path):
    for src in ("import socket\n", "import subprocess\n", "import os\nos.system('x')\n", "import pickle\n"):
        r = make_repo(tmp_path, {B + "/a.py": src})
        assert g.check_repo(r)[1] == 1, src
        (tmp_path / B / "a.py").unlink()


def test_repo_check_scans_bridge_subfolders_and_pyw(tmp_path):
    r = make_repo(tmp_path, {B + "/sub/deeper/a.py": "import socket\n"})
    assert g.check_repo(r)[1] == 1
    r = make_repo(tmp_path / "w", {B + "/b.pyw": "import socket\n"})
    assert g.check_repo(r)[1] == 1


def test_subprocess_exemption_is_the_launcher_path_not_any_bridge_py(tmp_path):
    r = make_repo(tmp_path, {B + "/vendor/bridge.py": "import subprocess\n"})
    assert g.check_repo(r)[1] == 1
    r = make_repo(tmp_path / "ok", {B + "/bridge.py": "import subprocess\n"})
    assert g.check_repo(r)[1] == 0


def test_manifest_network_permission_is_rejected(tmp_path):
    ok = '[permissions]\nfiles = "x"\n\n[build]\nnetwork = 1\n'
    r = make_repo(tmp_path, {B + "/blender_manifest.toml": ok})
    assert g.check_repo(r) == ([], 0)
    r = make_repo(tmp_path / "bad", {B + "/blender_manifest.toml": '[permissions]\nfiles = "x"\nnetwork = "fetch"\n'})
    assert g.check_repo(r)[1] == 1
    r = make_repo(tmp_path / "bad2", {"elsewhere/blender_manifest.toml": '[permissions]\nnetwork = "x"\n'})
    assert g.check_repo(r)[1] == 1


def test_unreadable_registry_is_exit_2(tmp_path):
    (tmp_path / "docs").mkdir()
    assert g.check_repo(tmp_path)[1] == 2
    (tmp_path / "docs" / "external_code.json").write_text("{", encoding="utf-8")
    assert g.check_repo(tmp_path)[1] == 2


def test_schema_invalid_registry_is_exit_1(tmp_path):
    r = make_repo(tmp_path, {}, {"schema": "nope"})
    assert g.check_repo(r)[1] == 1
    r = make_repo(tmp_path / "l", {}, [])
    assert g.check_repo(r)[1] == 1


def test_non_utf8_bridge_file_is_a_finding(tmp_path):
    r = make_repo(tmp_path, {})
    (tmp_path / B).mkdir(parents=True)
    (tmp_path / B / "a.py").write_bytes(b"x = '\xff'\n")
    assert g.check_repo(r)[1] == 1


def test_main_prints_and_returns_the_code(capsys, monkeypatch):
    monkeypatch.setattr(g, "check_repo", lambda repo: (["x: bad"], 1))
    assert g.main() == 1
    assert "FAIL" in capsys.readouterr().out
    monkeypatch.setattr(g, "check_repo", lambda repo: ([], 0))
    assert g.main() == 0


# --- wiring (M1) -----------------------------------------------------------------------------------------------

def test_guard_is_wired_into_the_hook_and_ci():
    hook = (g.REPO / ".githooks" / "pre-commit").read_text(encoding="utf-8")
    assert "external_code_guard.py" in hook and "leak-guard" in hook
    assert "exit 1" in hook  # no interpreter is an error, not a skip
    wf = (g.REPO / ".github" / "workflows" / "external-code-guard.yml").read_text(encoding="utf-8")
    assert "external_code_guard.py" in wf and "test_external_code_guard.py" in wf


def test_docstring_exit_codes_match_the_code():
    d = g.__doc__
    assert "exits 0 when clean, 1 with findings, 2 when the registry cannot" in d


# --- the real repository --------------------------------------------------------------------------------------

def test_the_real_repository_is_clean():
    out, code = g.check_repo(g.REPO)
    assert out == [] and code == 0


def test_the_real_registry_is_empty_because_nothing_was_imported():
    d = json.loads((g.REPO / "docs" / "external_code.json").read_text(encoding="utf-8"))
    assert d == {"schema": "external-code/1", "entries": []}
