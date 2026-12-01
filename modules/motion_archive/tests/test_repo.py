"""A1.24 (doctor) and sync: git and LFS handling. Uses a local bare remote and git-lfs; skipped without git-lfs."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import conftest
from conftest import entry_ids, gate, make_env, open_archive

needs_lfs = pytest.mark.skipif(shutil.which("git-lfs") is None, reason="git-lfs is not installed")


@pytest.fixture
def gitenv(tmp_path, monkeypatch):
    gc = tmp_path / "gitconfig"
    gc.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gc))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return tmp_path


def git(cwd, *args, check=True):
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, encoding="utf-8")
    if check:
        assert r.returncode == 0, (args, r.stderr)
    return r


def repo_env(tmp_path, *, lfs: bool) -> conftest.Env:
    e = make_env(tmp_path)
    git(e.base, "init", "-q", "-b", "main")
    git(e.base, "config", "user.name", "t")
    git(e.base, "config", "user.email", "t@users.noreply.github.com")
    git(e.base, "config", "core.autocrlf", "false")
    if lfs:
        git(e.base, "lfs", "install", "--local", "--skip-repo")
    return e


def run_doctor(e):
    p = e.work / "doctor.json"
    r = e.run("doctor", "--json", p)
    return r.code, json.loads(p.read_text(encoding="utf-8"))


@needs_lfs
def test_a1_24_doctor_lfs_filter_missing_fails_then_passes(gitenv):
    e = repo_env(gitenv, lfs=False)
    code, doc = run_doctor(e)
    assert code == 1 and gate(doc, "AD03")["status"] == "FAIL"
    assert "git lfs install --local --skip-repo" in gate(doc, "AD03")["detail"]["message"]
    git(e.base, "lfs", "install", "--local", "--skip-repo")
    code, doc = run_doctor(e)
    assert gate(doc, "AD03")["status"] == "PASS" and gate(doc, "AD04")["status"] == "PASS"
    assert code == 0, doc                                        # AD05 (no hook) is only a WARN
    assert gate(doc, "AD05")["status"] == "WARN"
    assert not any("sign" in g["name"].lower() or "key" in g["name"].lower() for g in doc["gates"])


def test_a1_24_doctor_outside_git_and_log_mode_with_unset_file(gitenv):
    e = make_env(gitenv)
    code, doc = run_doctor(e)
    assert gate(doc, "AD01")["status"] == "FAIL" and code == 1
    assert gate(doc, "AD08")["status"] == "PASS"                    # terminal is the default and needs nothing
    # log mode but the file is gone / unset
    local = e.base / "archive" / ".local.toml"
    local.write_text('[human-choice]\nmode = "log"\n', encoding="utf-8")
    code, doc = run_doctor(e)
    g = gate(doc, "AD08")
    assert g["status"] == "FAIL" and "decisions init" in g["detail"]["message"]
    local.write_text("[human-choice]\nmode = 'log'\nlog-file = '" + str(gitenv / "missing.txt") + "'\n", encoding="utf-8")
    assert gate(run_doctor(e)[1], "AD08")["status"] == "FAIL"
    f = gitenv / "dec.txt"
    f.write_text("x", encoding="utf-8")
    local.write_text("[human-choice]\nmode = 'log'\nlog-file = '" + str(f) + "'\n", encoding="utf-8")
    assert gate(run_doctor(e)[1], "AD08")["status"] == "PASS"


@needs_lfs
def test_sync_commits_only_lfs_pointers_and_pushes_with_remote_check(gitenv):
    e = repo_env(gitenv, lfs=True)
    remote = gitenv / "remote.git"
    git(gitenv, "init", "-q", "--bare", str(remote))
    git(e.base, "remote", "add", "origin", str(remote))
    for i in range(3):
        assert e.add(i).code == 0
    r = e.run("sync", "--message", "archive: test", "--push")
    assert r.code == 0, r
    res = json.loads(r.out)
    assert res["committed"] is True and res["pushed"] is True
    assert res["lfs_missing_remote"] is None                      # not measured: never reported as a clean 0
    assert "not measured" in res["remote_lfs_check"]
    # every committed object blob is a pointer, not the content
    names = git(e.base, "ls-tree", "-r", "--name-only", "HEAD").stdout.splitlines()
    objs = [n for n in names if "/objects/" in n]
    assert len(objs) >= 9
    for n in objs:
        blob = subprocess.run(["git", "-C", str(e.base), "cat-file", "blob", f"HEAD:{n}"], capture_output=True).stdout
        assert blob.startswith(b"version https://git-lfs") and len(blob) < 1024, n
    # the local-only files are not committed
    assert not any(n.endswith((".lock", ".writer_id", ".local.toml")) for n in names)
    # second sync with nothing new commits nothing
    assert json.loads(e.run("sync").out)["committed"] is False
    # the remote really holds the LFS objects (a clone with a fresh LFS store can pull them)
    dry = git(e.base, "lfs", "push", "--dry-run", "origin", "main").stdout
    assert "push " not in dry


@needs_lfs
def test_sync_refuses_without_lfs_filter_and_commits_nothing(gitenv):
    e = repo_env(gitenv, lfs=False)
    assert e.add(1).code == 0
    r = e.run("sync")
    assert r.code == 1 and "LFS filter" in r.err
    assert git(e.base, "rev-parse", "--verify", "HEAD", check=False).returncode != 0      # no commit exists
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""            # nothing staged


@needs_lfs
def test_sync_refuses_when_objects_would_enter_plain_git(gitenv):
    e = repo_env(gitenv, lfs=True)
    assert e.add(1).code == 0
    ga = e.base / ".gitattributes"
    ga.write_text(ga.read_text().replace("filter=lfs diff=lfs merge=lfs -text", "-text"), encoding="utf-8")
    r = e.run("sync")
    assert r.code == 1 and "not routed to LFS" in r.err
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""


def test_sync_outside_git_is_exit_1(gitenv):
    e = make_env(gitenv)
    assert e.run("sync").code == 1


@needs_lfs
def test_sync_refuses_a_staged_object_that_is_not_a_pointer(gitenv):
    """The attribute says lfs, but the filter is replaced by a pass-through: content would enter plain git."""
    e = repo_env(gitenv, lfs=True)
    git(e.base, "config", "filter.lfs.clean", "cat")
    git(e.base, "config", "filter.lfs.smudge", "cat")
    git(e.base, "config", "--unset", "filter.lfs.process")
    git(e.base, "config", "--unset", "filter.lfs.required")
    assert e.add(1).code == 0
    r = e.run("sync")
    assert r.code == 1 and "not LFS pointers" in r.err
    assert git(e.base, "diff", "--cached", "--name-only").stdout.strip() == ""      # unstaged again
    assert git(e.base, "rev-parse", "--verify", "HEAD", check=False).returncode != 0
