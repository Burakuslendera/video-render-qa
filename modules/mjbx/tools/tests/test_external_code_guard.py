"""external_code_guard: every rule of docs/EXTERNAL_CODE.md has a test and a mutant that must be caught."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "external_code_guard.py"
spec = importlib.util.spec_from_file_location("external_code_guard", SRC)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

CLEAN = "import json\nimport ast\nx = ast.literal_eval('1')\nimport re\nr = re.compile('a')\n"
GUARDED = ("import bpy\nif not bpy.app.background:\n    raise SystemExit('run with blender -b')\n"
           "# external-code: demo\n")


def test_clean_source_passes():
    assert g.scan_source(CLEAN) == []


@pytest.mark.parametrize("src", [
    "import socket", "from socket import socket", "import socketserver", "import http.server", "from http import server",
    "import urllib.request", "from urllib import request", "import requests", "import asyncio", "import ssl",
    "import xmlrpc.server", "import importlib", "import runpy", "import websockets", "import multiprocessing.connection",
])
def test_network_and_loader_imports_are_caught(src):
    assert g.scan_source(src), src


@pytest.mark.parametrize("src", ["exec('1')", "eval('1')", "compile('1','a','exec')", "__import__('os')",
                                 "import builtins\nbuiltins.exec('1')", "import builtins\nbuiltins.eval('1')"])
def test_code_execution_is_caught(src):
    assert g.scan_source(src), src


def test_subprocess_only_for_the_launcher():
    assert g.scan_source("import subprocess")
    assert g.scan_source("import subprocess", allow_subprocess=True) == []
    assert g.scan_source("from subprocess import run")


def test_strict_rejects_computed_getattr_only_for_imported_code():
    s = "getattr(o, name)"
    assert g.scan_source(s) == []
    assert g.scan_source(s, strict=True)
    assert g.scan_source("getattr(o, 'x')", strict=True) == []


def test_syntax_error_is_a_finding_not_a_pass():
    assert g.scan_source("def (")


def test_background_guard_detection():
    assert g.has_background_guard(GUARDED)
    assert g.has_background_guard("import bpy\nif bpy.app.background:\n    pass\nelse:\n    raise RuntimeError()\n")
    assert not g.has_background_guard("import bpy\nx = bpy.app.background\n")
    assert not g.has_background_guard("import bpy\nif not bpy.app.background:\n    print('hi')\n")
    assert not g.has_background_guard("import bpy\n")


def entry(**kw):
    e = {"id": "demo", "source": "https://example.com/x", "version": "1.2.3", "spdx": "MIT",
         "files": ["f.py"], "tests": ["t.py"], "mutation_tests": ["m.py"], "downloads": False}
    e.update(kw)
    return e


@pytest.fixture
def repo(tmp_path):
    for n, t in (("f.py", GUARDED), ("t.py", ""), ("m.py", ""), ("meas.txt", "x")):
        (tmp_path / n).write_text(t, encoding="utf-8")
    return tmp_path


def doc(*entries):
    return {"schema": "external-code/1", "entries": list(entries)}


def test_good_entry_passes(repo):
    assert g.check_registry(doc(entry()), repo) == []
    assert g.check_registry(doc(entry(optimisations=[{"measurement": "meas.txt"}])), repo) == []


def test_empty_registry_passes(repo):
    assert g.check_registry(doc(), repo) == []


# mutants of a good entry: each must produce a finding
MUTANTS = {
    "no source": lambda e: e.pop("source"),
    "http source": lambda e: e.update(source="http://example.com/x"),
    "no version": lambda e: e.update(version=""),
    "no licence": lambda e: e.pop("spdx"),
    "gpl licence": lambda e: e.update(spdx="GPL-3.0-only"),
    "downloads true": lambda e: e.update(downloads=True),
    "downloads missing": lambda e: e.pop("downloads"),
    "downloads truthy string": lambda e: e.update(downloads="no"),
    "no tests": lambda e: e.update(tests=[]),
    "no mutation tests": lambda e: e.pop("mutation_tests"),
    "missing test file": lambda e: e.update(tests=["nope.py"]),
    "missing mutation file": lambda e: e.update(mutation_tests=["nope.py"]),
    "missing file": lambda e: e.update(files=["nope.py"]),
    "optimisation without measurement": lambda e: e.update(optimisations=[{"why": "faster"}]),
    "optimisation with missing file": lambda e: e.update(optimisations=[{"measurement": "gone.txt"}]),
    "no id": lambda e: e.pop("id"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_registry_mutants_are_caught(repo, name):
    e = entry()
    MUTANTS[name](e)
    assert g.check_registry(doc(e), repo), name


def test_duplicate_ids_are_caught(repo):
    assert g.check_registry(doc(entry(), entry()), repo)


@pytest.mark.parametrize("bad", [None, [], {"schema": "x", "entries": []}, {"schema": "external-code/1"},
                                 {"schema": "external-code/1", "entries": {}}, doc("str")])
def test_malformed_registry_is_caught(repo, bad):
    assert g.check_registry(bad, repo)


FILE_MUTANTS = {
    "socket in imported file": GUARDED + "import socket\n",
    "exec in imported file": GUARDED + "exec('1')\n",
    "computed getattr": GUARDED + "getattr(o, n)\n",
    "no background guard": "import bpy\n# external-code: demo\n",
    "marker missing": GUARDED.replace("# external-code: demo", ""),
    "wrong marker id": GUARDED.replace("demo", "other"),
}


@pytest.mark.parametrize("name", sorted(FILE_MUTANTS))
def test_imported_file_mutants_are_caught(repo, name):
    (repo / "f.py").write_text(FILE_MUTANTS[name], encoding="utf-8")
    assert g.check_registry(doc(entry()), repo), name


def make_repo(tmp_path, bridge_files, registry):
    b = tmp_path / "modules" / "mjbx" / "blender" / "mjbx_blender"
    b.mkdir(parents=True)
    for n, t in bridge_files.items():
        (b / n).write_text(t, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "external_code.json").write_text(json.dumps(registry), encoding="utf-8")
    return tmp_path


def test_repo_check_clean(tmp_path):
    r = make_repo(tmp_path, {"a.py": CLEAN, "bridge.py": "import subprocess\n"}, doc())
    assert g.check_repo(r) == ([], 0)


def test_repo_check_unregistered_marker_fails(tmp_path):
    r = make_repo(tmp_path, {"a.py": "# external-code: x\n"}, doc())
    out, code = g.check_repo(r)
    assert code == 1 and out


def test_repo_check_bridge_socket_fails(tmp_path):
    r = make_repo(tmp_path, {"a.py": "import socket\n"}, doc())
    assert g.check_repo(r)[1] == 1


def test_repo_check_subprocess_outside_launcher_fails(tmp_path):
    r = make_repo(tmp_path, {"a.py": "import subprocess\n"}, doc())
    assert g.check_repo(r)[1] == 1


def test_repo_check_unreadable_registry_is_exit_2(tmp_path):
    (tmp_path / "docs").mkdir()
    assert g.check_repo(tmp_path)[1] == 2


def test_the_real_repository_is_clean():
    out, code = g.check_repo(g.REPO)
    assert out == [] and code == 0


def test_the_real_registry_is_empty_because_nothing_was_imported():
    d = json.loads((g.REPO / "docs" / "external_code.json").read_text(encoding="utf-8"))
    assert d == {"schema": "external-code/1", "entries": []}
