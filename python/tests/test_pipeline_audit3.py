"""Regression tests for round 3 of the independent audit of pipeline-run (PR #48, head bc00f49).

The class of error: an input outside the key gives a silent, stale CACHE. The rule these tests pin down:
every input either is in the key, or is observed and surfaced; nothing is silently ignored.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline_helpers import PY, Proj
from render_qa import gpu_lock as gl
from render_qa.pipeline import keying, runner
from test_pipeline_audit2 import _ascii_path, _dist, _make_venv, single

DOCS = Path(__file__).resolve().parents[2] / "docs" / "PIPELINE.md"


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


def stage_of(proj, name="s1"):
    return next(r for r in proj.table()["stages"] if r["stage"] == name)


def fake_tool(d: Path, text: str) -> Path:
    """A program called ``faketool`` that answers --version with ``text``."""
    d.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        f = d / "faketool.cmd"
        f.write_text(f"@echo {text}\r\n", encoding="utf-8")
    else:
        f = d / "faketool"
        f.write_text(f"#!/bin/sh\necho {text}\n", encoding="utf-8")
        f.chmod(0o755)
    return f


def with_path(monkeypatch, *dirs: Path):
    monkeypatch.setenv("PATH", os.pathsep.join([*(str(d) for d in dirs), os.environ["PATH"]]))


# ---------------------------------------------------------------- R3-M1: PATH-selected tools and interpreters

def test_a_declared_tool_that_changes_behind_the_same_name_is_a_miss(proj, capsys, monkeypatch):
    fake_tool(proj.side / "v6", "version-6")
    fake_tool(proj.side / "v7", "version-7")
    proj.write('[pipeline]\nrepo = "."\ntools = ["faketool"]\n' + single(proj).split("\n", 2)[2])
    with_path(monkeypatch, proj.side / "v6")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    monkeypatch.setenv("PATH", os.environ["PATH"].replace(str(proj.side / "v6"), str(proj.side / "v7")))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}        # not a stale CACHE


def test_a_declared_tool_that_cannot_be_found_makes_the_stage_not_cacheable(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\ntools = ["no-such-tool-xyz"]\n' + single(proj).split("\n", 2)[2])
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert any("no-such-tool-xyz" in n for n in stage_of(proj)["notes"])


def test_an_undeclared_path_change_is_drift_not_a_silent_cache(proj, capsys, monkeypatch):
    fake_tool(proj.side / "v6", "version-6")
    fake_tool(proj.side / "v7", "version-7")
    proj.write(single(proj))
    with_path(monkeypatch, proj.side / "v6")
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("PATH", os.environ["PATH"].replace(str(proj.side / "v6"), str(proj.side / "v7")))
    code, out, _ = proj.run(capsys)
    assert code == 0 and proj.statuses() == {"s1": "CACHE"}
    assert stage_of(proj)["drift"] == ["PATH"]
    assert "drift: PATH" in out
    assert proj.table()["label"] == "preliminary"
    assert proj.run(capsys, "--strict-cache")[0] == 0 and proj.statuses() == {"s1": "PASS"}   # drift -> RUN


def test_two_venvs_with_identical_packages_are_two_interpreters(tmp_path, capsys, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (pa, spa), (pb, spb) = _make_venv(a), _make_venv(b)
    assert keying.python_probe(str(pa))[0] != keying.python_probe(str(pb))[0]
    proj = Proj(tmp_path)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"},
                                                       prog=["python", "stage.py", "--out", "{out:o}"]))
    monkeypatch.setenv("PATH", str(pa.parent) + os.pathsep + os.environ["PATH"])
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    monkeypatch.setenv("PATH", str(pb.parent) + os.pathsep + os.environ["PATH"].split(os.pathsep, 1)[1])
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}        # the other venv: a miss


# ---------------------------------------------------------------- R3-M2: variables that are not keyed

@pytest.mark.parametrize("name", ["LC_ALL", "NODE_ENV", "DEBUG_OVERLAY", "D1_MODE", "ARENA_MOTION", "SWING"])
def test_a_variable_that_is_not_keyed_shows_up_as_drift(proj, capsys, monkeypatch, name):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv(name, "changed")
    code, out, _ = proj.run(capsys)
    assert code == 0 and proj.statuses() == {"s1": "CACHE"}
    assert stage_of(proj)["drift"] == [name]
    assert f"(drift: {name})" in out and "preliminary" in out
    assert "changed" not in (proj.root / ".pipeline" / "stages" / "s1" / "observed.json").read_text(encoding="utf-8")
    assert proj.run(capsys, "--strict-cache")[0] == 0 and proj.statuses() == {"s1": "PASS"}


@pytest.mark.parametrize("name", ["FFMPEG", "BLENDER_SITE", "BLENDER_USER_SCRIPTS", "JAX_PLATFORMS", "PYTHONUSERBASE"])
def test_variables_that_change_what_a_stage_computes_are_keyed_now(proj, capsys, monkeypatch, name):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv(name, "changed")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_a_missing_observation_record_counts_as_drift(proj, capsys):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    (proj.root / ".pipeline" / "stages" / "s1" / "observed.json").rename(proj.side / "moved.json")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    assert stage_of(proj)["drift"] and proj.table()["label"] == "preliminary"


def test_session_noise_is_not_drift(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    for k, v in {"CLAUDE_CODE_SESSION_ID": "x", "SSH_AUTH_SOCK": "y", "VSCODE_PID": "1", "PWD": "z", "MY_API_TOKEN": "t"}.items():
        monkeypatch.setenv(k, v)
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    assert stage_of(proj)["drift"] == [] and proj.table()["label"] == "final"


# ---------------------------------------------------------------- fail closed instead of silent

def test_user_site_is_probed_like_site_packages(tmp_path, monkeypatch):
    base = getattr(sys, "_base_executable", sys.executable)
    ub = tmp_path / "userbase"
    monkeypatch.setenv("PYTHONUSERBASE", str(ub))
    r = subprocess.run([base, "-c", "import site; print(site.ENABLE_USER_SITE); print(site.getusersitepackages())"],
                       capture_output=True, text=True, timeout=60, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0 or r.stdout.split()[0] != "True":
        pytest.skip("this interpreter has no user site")
    usp = Path(r.stdout.splitlines()[1])
    h1 = keying.python_probe(base, dict(os.environ))[0]
    _dist(usp, name="usermod", version="1.0", record="u1")
    assert keying.python_probe(base, dict(os.environ))[0] != h1


def test_a_distribution_without_record_is_keyed_by_its_files_or_named_as_unkeyed(tmp_path):
    py, sp = _make_venv(tmp_path)
    di = sp / "norec-1.0.dist-info"
    di.mkdir(parents=True)
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: norec\nVersion: 1.0\n", encoding="utf-8")
    (di / "top_level.txt").write_text("norec\n", encoding="utf-8")
    (sp / "norec.py").write_text("X = 1\n", encoding="utf-8")
    h1, _, unkeyed = keying.python_probe(str(py))
    assert unkeyed == []                                       # its files are in the hash
    (sp / "norec.py").write_text("X = 2\n", encoding="utf-8")
    assert keying.python_probe(str(py))[0] != h1
    (di / "top_level.txt").unlink()                            # nothing to hash: say so
    assert keying.python_probe(str(py))[2] == ["norec==1.0"]


def test_an_unkeyed_distribution_makes_the_stage_uncacheable_and_names_it(tmp_path, capsys):
    py, sp = _make_venv(tmp_path)
    di = sp / "ghost-2.0.dist-info"
    di.mkdir(parents=True)
    (di / "METADATA").write_text("Metadata-Version: 2.1\nName: ghost\nVersion: 2.0\n", encoding="utf-8")
    proj = Proj(tmp_path)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"},
                                                       prog=[str(py), "stage.py", "--out", "{out:o}"]))
    assert proj.run(capsys)[0] == 0 and proj.run(capsys)[0] == 0
    assert proj.statuses() == {"s1": "PASS"}
    assert any("ghost==2.0" in n and "RECORD" in n for n in stage_of(proj)["notes"])


def test_a_file_patched_in_place_inside_site_packages_changes_the_key(tmp_path):
    py, sp = _make_venv(tmp_path)
    _dist(sp, name="patched", version="1.0", record="same")
    (sp / "patched.py").write_text("A = 1\n", encoding="utf-8")
    (sp / "patched-1.0.dist-info" / "RECORD").write_text("patched.py,sha256=same,6\n", encoding="utf-8")
    h1 = keying.python_probe(str(py))[0]
    (sp / "patched.py").write_text("A = 2222\n", encoding="utf-8")      # RECORD untouched, content changed
    assert keying.python_probe(str(py))[0] != h1


def test_an_unreadable_subdirectory_is_never_dropped_silently(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    (root / "ok").mkdir(parents=True)
    (root / "locked").mkdir()
    (root / "ok" / "f.txt").write_text("x", encoding="utf-8")
    real = os.scandir

    def scandir(path="."):
        if os.fspath(path).endswith("locked"):
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(OSError) as e:
        keying.hash_tree(root)
    assert "locked" in str(e.value) and "cannot be read" in str(e.value)


def test_a_directory_token_with_an_unreadable_subdirectory_is_not_cacheable_and_names_it(proj, capsys, monkeypatch):
    d = proj.root / "ignored" / "cfg"
    (d / "locked").mkdir(parents=True)
    (d / "k.txt").write_text("1", encoding="utf-8")
    proj.write('[pipeline]\nrepo = "."\nhash_undeclared = true\n'
               + proj.stage("s1", ["--out", "{out:o}", "--cfg", str(d / "k.txt"), "--text", str(d)],
                            outputs={"o": "out/s1.txt"}))
    real = os.scandir

    def scandir(path="."):
        if os.fspath(path).endswith("locked"):
            raise PermissionError(13, "Access is denied", os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert any("locked" in n and "cannot be read" in n for n in stage_of(proj)["notes"])


def test_a_lock_record_without_a_start_time_is_never_an_ancestor():
    me = os.getppid()
    assert gl.descends_from({"pid": me}) is False                            # pid alone proves nothing
    assert gl.descends_from({"pid": me, "create_time": None}) is False
    assert gl.descends_from({"pid": 1, "tree": [{"pid": me}]}) is False


# ---------------------------------------------------------------- the invariant and the documented rule

def test_every_stage_covers_every_input_category(proj, capsys):
    proj.write(single(proj))
    r = runner.Runner(__import__("render_qa.pipeline.manifest", fromlist=["load"]).load(proj.manifest_path),
                      runner.Options())
    r.evaluate(r.m.stages[0])
    cov = r._cov["s1"]
    assert set(cov) == set(keying.CATEGORIES) and set(cov.values()) <= set(keying.COVERAGE)


def test_the_invariant_rejects_an_uncovered_or_unexplained_category():
    ok = {c: "keyed" for c in keying.CATEGORIES}
    keying.assert_coverage(ok, [])
    with pytest.raises(AssertionError):
        keying.assert_coverage({k: v for k, v in ok.items() if k != "env_other"}, [])     # a category nobody handled
    with pytest.raises(AssertionError):
        keying.assert_coverage({**ok, "tools": "ignored"}, [])                          # neither keyed nor observed
    with pytest.raises(AssertionError):
        keying.assert_coverage({**ok, "tools": "uncacheable"}, [])                      # no reason given


def test_a_run_whose_coverage_is_broken_is_an_internal_error(proj, capsys, monkeypatch):
    proj.write(single(proj))
    orig = keying.analyze

    def analyze(*a, **k):
        implicit, reasons, cov = orig(*a, **k)
        cov.pop("env_other")
        return implicit, reasons, cov
    monkeypatch.setattr(keying, "analyze", analyze)
    assert proj.run(capsys)[0] == 4


def test_the_rule_is_documented():
    text = DOCS.read_text(encoding="utf-8")
    assert "every input either is in the key, or is observed and surfaced; nothing is silently ignored" in text
    assert "is not keyed as a value: what it selects is keyed through the resolved program and the installed" not in text \
        or "tools" in text
    for word in ("--strict-cache", "drift", "observed.json", "tools ="):
        assert word in text
