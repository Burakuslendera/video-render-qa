"""A0: the inherited GPU lock needs an ancestor, and blender-run honours it like gpu-run does.

Real processes: a holder takes the lock and hands the nonce to its child; a sibling with the same environment
is not a descendant and has to wait. Unreadable ancestry never counts as inherited (fail closed).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time

import psutil
import pytest

from render_qa import gpu_lock as gl
from test_blender_run import fake  # noqa: F401  (fixture: a fake Blender executable)

PY = sys.executable
SRC = os.environ["PYTHONPATH"].split(os.pathsep)[0]
NONCE = "0123456789ab"

# the process under test: blender-run --gpu-lock with a fake Blender; prints the exit code and the seconds
BLENDER_RUN = textwrap.dedent('''
    import sys, time
    sys.path.insert(0, {src!r})
    from render_qa import blender_run
    t0 = time.monotonic()
    import os
    rc = blender_run.main(["--blender", os.environ["A0_FAKE"], "--gpu-lock", "--wait", "0.2", "--max-wait", {max_wait!r},
                           "--quiet", "-o", os.environ["A0_OUT"], "--", "-P", "a.py"])
    print(rc, round(time.monotonic() - t0, 2))
''')

HOLDER = textwrap.dedent('''
    import os, pathlib, subprocess, sys, time
    sys.path.insert(0, {src!r})
    from render_qa import gpu_lock as gl
    up, stop, child_out, child_code = sys.argv[1:5]
    with gl.gpu_lock("holder [{nonce}]", wait_s=0.05):
        env = dict(os.environ, STUDIO_GPU_LOCK_HELD=os.path.abspath(str(gl.gpu_lock_dir())) + "|{nonce}")
        r = subprocess.run([sys.executable, "-c", pathlib.Path(child_code).read_text()], env=env,
                           capture_output=True, text=True)
        pathlib.Path(child_out).write_text(r.stdout.strip() + "|" + r.stderr.strip()[-300:])
        pathlib.Path(up).write_text("up")
        while os.path.exists(stop):
            time.sleep(0.05)
''')


def _wait_for(pred, what, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _child_code(tmp_path, fake, max_wait):
    """Source of the process under test. Paths travel in the environment: the Windows command line is ANSI, and
    a profile path with a dotless i would be mangled there."""
    f = tmp_path / "child_code.py"
    f.write_text(BLENDER_RUN.format(src=SRC, max_wait=str(max_wait)), encoding="utf-8")
    return f


@pytest.fixture
def holder(tmp_path, fake, monkeypatch):
    """A holder that took the lock and ran blender-run (max wait 25 s) as its child; yields (child output, fake)."""
    monkeypatch.setenv("A0_FAKE", str(fake))
    monkeypatch.setenv("A0_OUT", str(tmp_path / "child.json"))
    up, stop, child_out = tmp_path / "up", tmp_path / "stop", tmp_path / "child_out"
    stop.write_text("x")
    script = tmp_path / "holder.py"
    script.write_text(HOLDER.format(src=SRC, nonce=NONCE), encoding="utf-8")
    p = subprocess.Popen([PY, str(script), str(up), str(stop), str(child_out), str(_child_code(tmp_path, fake, 25))],
                         stderr=subprocess.PIPE, text=True)
    try:
        _wait_for(lambda: up.exists(), "the holder to take the lock")
        yield child_out.read_text(), fake
    finally:
        stop.unlink(missing_ok=True)
        p.communicate(timeout=60)


def _sibling(tmp_path, fake, nonce, max_wait):
    """A process with the holder's environment that is NOT below the holder (the test process started it)."""
    env = dict(os.environ, STUDIO_GPU_LOCK_HELD=f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{nonce}")
    code = _child_code(tmp_path, fake, max_wait).read_text()
    t0 = time.monotonic()
    r = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    return r, time.monotonic() - t0


# ------------------------------------------------------------------ A0.1 child under the holder

def test_blender_run_below_the_holder_runs_without_waiting(holder):
    out, fake_ = holder
    res = out.split("|", 1)[0].split()
    assert res and res[0] == "0" and float(res[1]) < 2.0, out         # exit 0, waited < 2 s
    assert len(fake_.calls()) == 1                                    # the fake Blender really ran once


# ------------------------------------------------------------------ A0.2 sibling with the same environment waits

def test_sibling_with_the_same_environment_waits_and_exits_75(holder, tmp_path):
    _out, fake_ = holder
    owner = json.loads((gl.gpu_lock_dir() / "owner.json").read_text(encoding="utf-8"))
    assert f"[{NONCE}]" in owner["owner"]
    before = len(fake_.calls())
    r, dt = _sibling(tmp_path, fake_, NONCE, max_wait=3)
    assert r.stdout.split()[0] == "75", r.stdout + r.stderr
    assert 3.0 <= dt < 30 and len(fake_.calls()) == before             # it waited the full --max-wait, Blender not started


# ------------------------------------------------------------------ A0.3 wrong / copied nonce

def test_wrong_nonce_waits_and_exits_75(holder, tmp_path):
    _out, fake_ = holder
    r, _dt = _sibling(tmp_path, fake_, "ffffffffffff", max_wait=2)
    assert r.stdout.split()[0] == "75", r.stdout + r.stderr


def test_nonce_copied_from_owner_json_is_rejected(holder, tmp_path):
    _out, fake_ = holder
    owner = json.loads((gl.gpu_lock_dir() / "owner.json").read_text(encoding="utf-8"))
    copied = owner["owner"].rsplit("[", 1)[1].rstrip("]")              # what any local process can read
    r, _dt = _sibling(tmp_path, fake_, copied, max_wait=2)
    assert r.stdout.split()[0] == "75", r.stdout + r.stderr


# ------------------------------------------------------------------ A0.5 the switch

def test_require_ancestor_false_is_the_old_behaviour(monkeypatch):
    with gl.gpu_lock(f"me [{NONCE}]", wait_s=0.05):
        monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")
        assert gl.held_by_ancestor() is False                           # the holder is not its own ancestor
        assert gl.held_by_ancestor(require_ancestor=True) is False
        assert gl.held_by_ancestor(require_ancestor=False) is True      # path + nonce + liveness only
        monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(gl.gpu_lock_dir()))}|zzzzzzzzzzzz")
        assert gl.held_by_ancestor(require_ancestor=False) is False     # the nonce is still checked


# ------------------------------------------------------------------ fail closed: unmeasurable is never "inherited"

def _owner_record(rec_extra, owner_text=f"parent [{NONCE}]"):
    parent = psutil.Process().parent()
    rec = {"token": "t", "owner": owner_text, "pid": parent.pid, "create_time": parent.create_time(),
           "name": parent.name(), **rec_extra}
    d = gl.gpu_lock_dir()
    d.mkdir(parents=True)
    (d / "owner.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


@pytest.fixture
def parent_holds(monkeypatch):
    _owner_record({})
    monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")


def test_positive_control_a_real_parent_holder_is_inherited(parent_holds):
    assert gl.held_by_ancestor() is True


def test_missing_create_time_is_not_an_ancestor(monkeypatch):
    rec = _owner_record({})
    rec.pop("create_time")
    (gl.gpu_lock_dir() / "owner.json").write_text(json.dumps(rec), encoding="utf-8")
    monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")
    assert gl.held_by_ancestor() is False


def test_reused_pid_with_another_start_time_is_not_an_ancestor(monkeypatch):
    _owner_record({"create_time": psutil.Process().parent().create_time() + 1000})
    monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")
    assert gl.held_by_ancestor() is False


def test_unreadable_parent_chain_is_not_inherited(parent_holds, monkeypatch):
    def boom(self):
        raise psutil.AccessDenied(self.pid)
    monkeypatch.setattr(psutil.Process, "parents", boom)
    assert gl.held_by_ancestor() is False


def test_unreadable_ancestor_start_time_is_not_inherited(parent_holds, monkeypatch):
    # psutil's own parents() reads start times too, so hand over an ancestor whose start time cannot be read
    class Hidden:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            raise psutil.AccessDenied(self.pid)
    parent_pid = psutil.Process().parent().pid
    monkeypatch.setattr(psutil.Process, "parents", lambda self: [Hidden(parent_pid)])
    assert gl.held_by_ancestor() is False


def test_vanished_ancestor_is_not_inherited(parent_holds, monkeypatch):
    def gone(self):
        raise psutil.NoSuchProcess(self.pid)
    monkeypatch.setattr(psutil.Process, "parents", gone)
    assert gl.held_by_ancestor() is False
