"""A1.13-A1.17: concurrent writers, Windows replace retry, crash injection, merge=union clones, lock timeout."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import conftest
from conftest import entry_ids, gate, make_env, open_archive, verify_doc
from motion_archive import store
from motion_archive.errors import ArchiveError
from motion_archive.lock import WriterLock

HERE = Path(__file__).resolve().parent


def spawn_workers(base: Path, groups):
    ps = [subprocess.Popen([sys.executable, str(HERE / "worker.py"), str(base), *map(str, g)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for g in groups]
    outs = [p.communicate(timeout=600) for p in ps]
    return [p.returncode for p in ps], outs


@pytest.fixture(scope="module")
def clip_dirs(tmp_path_factory):
    e = conftest.Env(tmp_path_factory.mktemp("clips") / "x")
    e.base.mkdir()
    return [e.clip_files(i) for i in range(100)]


def test_a1_13_two_writers_fifty_adds_each_twenty_repeats(tmp_path, clip_dirs):
    for rep in range(20):
        e = make_env(tmp_path, name=f"rep{rep}")
        codes, outs = spawn_workers(e.base, [clip_dirs[:50], clip_dirs[50:]])
        assert codes == [0, 0], outs
        lines = e.lines()
        assert len(lines) == 100, f"repeat {rep}: {len(lines)} lines"
        assert len({json.loads(x)["event_id"] for x in lines}) == 100
        assert len(entry_ids(e)) == 100                                 # lost adds: 0
        assert verify_doc(e, "--quick")[1]["gates"][0]["status"] == "PASS"   # AR01 clean in every repeat


# ---------------------------------------------------------------- A1.14

@pytest.mark.skipif(sys.platform != "win32", reason="an open reader blocks os.replace only on Windows")
def test_a1_14_reader_holds_part_then_releases_add_retries(env):
    env.add(1)
    part = env.parts()[0]
    f = open(part, "rb")                              # the reader: no DELETE share, blocks replace
    threading.Timer(0.6, f.close).start()
    t0 = time.monotonic()
    d = env.clip_files(2)
    r = env.run(*env.add_args(d))
    waited = time.monotonic() - t0
    assert r.code == 0, r
    assert waited >= 0.5, "the replace should have been blocked and retried"
    assert len(env.lines()) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="an open reader blocks os.replace only on Windows")
def test_a1_14_reader_holds_for_good_gives_exit_3_and_leaves_part_intact(env, monkeypatch):
    env.add(1)
    part = env.parts()[0]
    snap = part.read_bytes()
    monkeypatch.setattr(store, "REPLACE_TRIES", 4)
    monkeypatch.setattr(store, "REPLACE_STEP_S", 0.05)
    f = open(part, "rb")
    try:
        d = env.clip_files(2)
        r = env.run(*env.add_args(d))
    finally:
        f.close()
    assert r.code == 3, r
    assert part.read_bytes() == snap


# ---------------------------------------------------------------- A1.15

@pytest.mark.parametrize("point", ["after_object", "before_replace", "after_replace"])
def test_a1_15_crash_leaves_old_or_new_catalog_and_verify_ok(env, point):
    env.add(1)
    part = env.parts()[0]
    old = part.read_bytes()
    d = env.clip_files(2)
    r = env.sub(*env.add_args(d), env={"MOTION_ARCHIVE_TEST_CRASH_AT": point})
    assert r.code == 137, r
    now = part.read_bytes()
    assert now == old or (now.startswith(old) and now[len(old):].count(b"\n") == 1)
    if point == "after_replace":
        assert now != old
    else:
        assert now == old
    code, doc = verify_doc(env)
    assert code == 0, doc
    warn = [g["id"] for g in doc["gates"] if g["status"] == "WARN"]
    assert warn in ([], ["AR09"])
    if point == "after_object":
        assert gate(doc, "AR09")["status"] == "WARN"
    # the next writer cleans leftover *.partial files and carries on
    assert env.add(3).code == 0
    assert not list((env.base / "archive").rglob("*.partial"))


# ---------------------------------------------------------------- A1.16

def _git(cwd, *args):
    e = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@users.noreply.github.com",
             GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@users.noreply.github.com")
    # the merge test is about the catalog, not about LFS transport: store objects as plain blobs
    return subprocess.run(["git", "-C", str(cwd), "-c", "filter.lfs.clean=cat", "-c", "filter.lfs.smudge=cat",
                           "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false", *args],
                          capture_output=True, text=True, env=e)


def test_a1_16_two_clones_union_merge(tmp_path):
    a = make_env(tmp_path, name="clone_a")
    assert _git(a.base, "init", "-q", "-b", "main").returncode == 0
    _git(a.base, "config", "core.autocrlf", "false")
    a.add(0)
    assert _git(a.base, "add", "-A").returncode == 0
    assert _git(a.base, "commit", "-q", "-m", "base").returncode == 0
    clone = tmp_path / "clone_b"
    assert subprocess.run(["git", "-c", "filter.lfs.smudge=cat", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false", "clone", "-q", str(a.base), str(clone)], capture_output=True).returncode == 0
    _git(clone, "config", "core.autocrlf", "false")
    b = conftest.Env(clone)
    shared = [a.clip_files(1000 + k, tag=f"s{k}") for k in range(5)]
    for k in range(30):
        assert a.add(100 + k).code == 0
    for d in shared:
        assert a.run(*a.add_args(d)).code == 0
    for k in range(30):
        assert b.add(200 + k).code == 0
    for d in shared:
        assert b.run(*b.add_args(d)).code == 0
    for repo in (a.base, b.base):
        assert _git(repo, "add", "-A").returncode == 0
        assert _git(repo, "commit", "-q", "-m", "work").returncode == 0
    assert _git(a.base, "pull", "-q", "--no-rebase", str(clone), "main").returncode == 0, "merge conflicted"
    assert "<<<<<<<" not in "".join(p.read_text() for p in a.parts())
    assert len(entry_ids(a)) == 1 + 30 + 30 + 5 == 66          # the base entry + 30 + 30 + 5 shared
    code, doc = verify_doc(a)
    assert code == 0 and gate(doc, "AR01")["status"] == "PASS" and gate(doc, "AR02")["status"] == "PASS"


# ---------------------------------------------------------------- A1.17

def test_a1_17_lock_held_by_another_process_gives_75(env):
    env.add(1)
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys,time;sys.path[:0]=sys.argv[2:4];from motion_archive.lock import WriterLock;"
         "l=WriterLock(sys.argv[1]);l.acquire();print('held',flush=True);time.sleep(30)",
         str(env.base / "archive" / ".lock"), str(HERE.parent / "src"), str(HERE.parents[2] / "python" / "src")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        d = env.clip_files(2)
        t0 = time.monotonic()
        r = env.run(*env.add_args(d, "--lock-wait", "2"))
        dt = time.monotonic() - t0
        assert r.code == 75, r
        assert 2.0 <= dt <= 4.0, dt
        assert len(env.lines()) == 1
    finally:
        holder.kill()
        holder.wait()


# ---------------------------------------------------------------- thread-bound writer lock

def test_writer_lock_is_thread_bound_other_thread_refused_without_lock(env):
    arc = open_archive(env)
    arc2 = open_archive(env)
    doc_a = arc.store.put(b'{"plan":"a"}\n', "json")
    b_started = threading.Event()
    b_done = threading.Event()
    attempts = 20
    errors: list[str] = []
    unexpected: list[BaseException] = []
    n_b = 0

    def writer_b():
        nonlocal n_b
        b_started.set()
        try:
            for k in range(attempts):
                try:
                    arc2.append("plan", {"doc": "sha256:" + "b" * 64, "totals": {"k": k}})
                    n_b += 1
                except ArchiveError as exc:
                    errors.append(str(exc))
        except BaseException as exc:
            unexpected.append(exc)
        finally:
            b_done.set()

    with arc.lock():
        t = threading.Thread(target=writer_b)
        t.start()
        assert b_started.wait(timeout=10.0)
        for i in range(60):
            arc.append("plan", {"doc": doc_a, "totals": {"k": i}})
        assert b_done.wait(timeout=10.0)
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert not unexpected, unexpected
    assert n_b == 0
    assert len(errors) == attempts
    assert all("lock is not held" in msg for msg in errors), errors
    assert len(env.lines()) == 60
    assert verify_doc(env)[0] == 0


def test_writer_lock_blocks_second_thread_until_first_releases(env):
    arc = open_archive(env)
    arc2 = open_archive(env)
    doc_a = arc.store.put(b'{"plan":"a"}\n', "json")
    doc_b = arc.store.put(b'{"plan":"b"}\n', "json")
    b_ready = threading.Event()
    b_acquired_at: list[float] = []
    b_errors: list[BaseException] = []

    def writer_b():
        b_ready.set()
        try:
            with arc2.lock(wait_s=10.0):
                b_acquired_at.append(time.monotonic())
                for k in range(20):
                    arc2.append("plan", {"doc": doc_b, "totals": {"k": k}})
        except BaseException as exc:
            b_errors.append(exc)

    with arc.lock(wait_s=10.0):
        t = threading.Thread(target=writer_b)
        t.start()
        assert b_ready.wait(timeout=10.0)
        for i in range(20):
            arc.append("plan", {"doc": doc_a, "totals": {"k": i}})
        time.sleep(0.25)
        a_before_release = time.monotonic()

    t.join(timeout=15.0)
    assert not t.is_alive()
    assert not b_errors, b_errors
    assert len(b_acquired_at) == 1
    assert b_acquired_at[0] >= a_before_release
    assert len(env.lines()) == 40
    assert verify_doc(env)[0] == 0
