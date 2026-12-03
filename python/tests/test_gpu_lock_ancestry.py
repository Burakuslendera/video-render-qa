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
                           capture_output=True, text=True, timeout=90)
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
        try:
            p.communicate(timeout=60)
        except subprocess.TimeoutExpired:       # a hung child must not leave an orphan that holds a lock
            p.kill()
            p.communicate(timeout=30)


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
    # it waited the full --max-wait (3 s); measured about 4.7 s with interpreter start. 12 s leaves room for a loaded
    # machine and still fails if the wait were not bounded by --max-wait
    assert 3.0 <= dt < 12 and len(fake_.calls()) == before             # Blender not started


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


# ====================================================================================================
# Fail-closed paths, the lock surviving the inherited child, and the engine half of "inherited => lock=None"
# ====================================================================================================

CHILD = textwrap.dedent('''
    import sys, time, os
    sys.path.insert(0, {src!r})
    from render_qa import blender_run
    mode = os.environ.get("A0_MODE", "")
    if mode == "crash":
        def boom(*a, **k):
            raise RuntimeError("child crashed inside the lock block")
        blender_run.run_blender = boom
    extra = {extra!r}
    t0 = time.monotonic()
    rc = blender_run.main(["--blender", os.environ["A0_FAKE"], "--gpu-lock", "--wait", "0.2", "--max-wait", {max_wait!r},
                           "--quiet", "-o", os.environ["A0_OUT"], "--", "-P", "a.py", *extra])
    print(rc, round(time.monotonic() - t0, 2))
''')


MIDDLE = textwrap.dedent('''
    import subprocess, sys, pathlib
    r = subprocess.run([sys.executable, "-c", pathlib.Path(sys.argv[1]).read_text()], capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr[-400:])
''')


AUDIT_HOLDER = textwrap.dedent('''
    import json, os, pathlib, subprocess, sys, time
    sys.path.insert(0, {src!r})
    import psutil
    from render_qa import gpu_lock as gl
    res_path, child_code, mode = sys.argv[1:4]
    with gl.gpu_lock("holder [{nonce}]", wait_s=0.05) as lk:
        env = dict(os.environ, STUDIO_GPU_LOCK_HELD=os.path.abspath(str(gl.gpu_lock_dir())) + "|{nonce}", A0_MODE=mode)
        before = (pathlib.Path(lk.path) / "owner.json").read_bytes()
        argv = [sys.executable, "-c", pathlib.Path(child_code).read_text()]
        if mode == "middle":
            argv = [sys.executable, os.environ["A0_MIDDLE"], child_code]
        p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if mode == "kill":
            pf = pathlib.Path(os.environ["FAKE_PIDFILE"])
            end = time.time() + 60
            while not pf.exists() and time.time() < end:
                time.sleep(0.05)
            psutil.Process(p.pid).kill()           # hard kill of blender-run (TerminateProcess on Windows)
        out, err = p.communicate(timeout=120)
        after = (pathlib.Path(lk.path) / "owner.json").read_bytes()
        own = json.loads(after)
        res = dict(rc=p.returncode, out=out.strip(), err=err.strip()[-400:], same_bytes=before == after,
                   token_ok=own.get("token") == lk.token, lock_exists=pathlib.Path(lk.path).exists(),
                   tree=own.get("tree"))
    res["released_by_holder"] = not pathlib.Path(lk.path).exists()
    pathlib.Path(res_path).write_text(json.dumps(res))
''')


def _run_holder(tmp_path, fake_, mode, extra=(), max_wait=25, monkeypatch=None):
    monkeypatch.setenv("A0_FAKE", str(fake_))
    monkeypatch.setenv("A0_OUT", str(tmp_path / "child.json"))
    monkeypatch.setenv("FAKE_PIDFILE", str(tmp_path / "fake.pid"))
    (tmp_path / "middle.py").write_text(MIDDLE, encoding="utf-8")
    monkeypatch.setenv("A0_MIDDLE", str(tmp_path / "middle.py"))
    code = tmp_path / "child.py"
    code.write_text(CHILD.format(src=SRC, extra=list(extra), max_wait=str(max_wait)), encoding="utf-8")
    h = tmp_path / "holder.py"
    h.write_text(AUDIT_HOLDER.format(src=SRC, nonce=NONCE), encoding="utf-8")
    res = tmp_path / "res.json"
    r = subprocess.run([PY, str(h), str(res), str(code), mode], capture_output=True, text=True, timeout=180)
    assert res.exists(), r.stderr[-2000:]
    return json.loads(res.read_text())


def _parent_lock_intact(res):
    assert res["same_bytes"] and res["token_ok"] and res["lock_exists"] and not res["tree"], res
    assert res["released_by_holder"], res


def test_inherited_child_crashes_parent_lock_intact(tmp_path, fake, monkeypatch):
    res = _run_holder(tmp_path, fake, "crash", monkeypatch=monkeypatch)
    assert res["rc"] != 0 and "RuntimeError" in res["err"], res
    _parent_lock_intact(res)


def test_inherited_child_hard_killed_parent_lock_intact(tmp_path, fake, monkeypatch):
    res = _run_holder(tmp_path, fake, "kill", extra=["--hang-pid"], monkeypatch=monkeypatch)
    assert res["rc"] != 0, res
    _parent_lock_intact(res)


HOLD_ONLY = textwrap.dedent('''
    import os, pathlib, sys, time
    sys.path.insert(0, {src!r})
    from render_qa import gpu_lock as gl
    up, stop = sys.argv[1:3]
    with gl.gpu_lock("holder [{nonce}]", wait_s=0.05):
        pathlib.Path(up).write_text("up")
        while os.path.exists(stop):
            time.sleep(0.05)
''')


def test_grandchild_of_a_sibling_with_copied_env_waits(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("A0_FAKE", str(fake))
    monkeypatch.setenv("A0_OUT", str(tmp_path / "child.json"))
    up, stop = tmp_path / "up", tmp_path / "stop"
    stop.write_text("x")
    h = tmp_path / "hold.py"
    h.write_text(HOLD_ONLY.format(src=SRC, nonce=NONCE), encoding="utf-8")
    p = subprocess.Popen([PY, str(h), str(up), str(stop)])
    try:
        end = time.time() + 60
        while not up.exists() and time.time() < end:
            time.sleep(0.05)
        (tmp_path / "middle.py").write_text(MIDDLE, encoding="utf-8")
        code = tmp_path / "child.py"
        code.write_text(CHILD.format(src=SRC, extra=[], max_wait="3"), encoding="utf-8")
        env = dict(os.environ, STUDIO_GPU_LOCK_HELD=f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")
        t0 = time.monotonic()
        r = subprocess.run([PY, str(tmp_path / "middle.py"), str(code)], env=env, capture_output=True, text=True,
                           timeout=120)
        dt = time.monotonic() - t0
        assert r.stdout.split()[0] == "75", r.stdout + r.stderr
        assert dt >= 3.0 and fake.calls() == []
    finally:
        stop.unlink(missing_ok=True)
        p.wait(timeout=60)


def _write_owner(rec_or_text):
    d = gl.gpu_lock_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = d / "owner.json"
    f.write_text(rec_or_text if isinstance(rec_or_text, str) else json.dumps(rec_or_text), encoding="utf-8")


def _parent_rec(**kw):
    par = psutil.Process().parent()
    rec = {"token": "t", "owner": f"parent [{NONCE}]", "pid": par.pid, "create_time": par.create_time(),
           "name": par.name()}
    rec.update(kw)
    return rec


def _env(monkeypatch, nonce=NONCE, d=None):
    monkeypatch.setenv(gl.HELD_ENV, f"{os.path.abspath(str(d or gl.gpu_lock_dir()))}|{nonce}")


@pytest.mark.parametrize("text", [
    '{"token": "t", "owner": "parent [0123456789ab]", "pid": ',          # truncated JSON with the nonce
    '["parent [0123456789ab]"]',                                          # valid JSON, not an object
    'parent [0123456789ab]',                                              # plain text with the nonce
])
def test_corrupt_owner_file_with_nonce_is_not_inherited(monkeypatch, text):
    _write_owner(text)
    _env(monkeypatch)
    assert gl.held_by_ancestor() is False


def test_owner_file_unreadable_is_not_inherited(monkeypatch):
    _write_owner(_parent_rec())
    _env(monkeypatch)
    real = type(gl.gpu_lock_dir() / "owner.json").read_text

    def deny(self, *a, **k):
        if self.name == "owner.json":
            raise PermissionError("locked by a scanner")
        return real(self, *a, **k)
    monkeypatch.setattr(type(gl.gpu_lock_dir() / "owner.json"), "read_text", deny)
    assert gl.held_by_ancestor() is False


def test_wrong_nonce_under_a_real_ancestor_is_not_inherited(monkeypatch):
    _write_owner(_parent_rec())
    _env(monkeypatch, nonce="ffffffffffff")
    assert gl.held_by_ancestor() is False


def test_env_naming_another_lock_dir_is_not_inherited(monkeypatch, tmp_path):
    _write_owner(_parent_rec())
    _env(monkeypatch, d=tmp_path / "other.lock")
    assert gl.held_by_ancestor() is False


def test_zombie_owner_is_not_inherited(monkeypatch):
    _write_owner(_parent_rec())
    _env(monkeypatch)
    monkeypatch.setattr(psutil.Process, "status", lambda self: psutil.STATUS_ZOMBIE)
    assert gl.held_by_ancestor() is False


GPURUN = textwrap.dedent('''
    import sys, pathlib
    sys.path.insert(0, {src!r})
    from render_qa import gpu_run
    sys.exit(gpu_run.main(["--wait", "0.1", "--max-wait", "20", "--", sys.executable, "-c",
                           pathlib.Path(sys.argv[1]).read_text()]))
''')


def test_blender_below_gpu_run_shows_up_in_the_ancestor_tree(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("A0_FAKE", str(fake))
    monkeypatch.setenv("A0_OUT", str(tmp_path / "child.json"))
    pidfile = tmp_path / "fake.pid"
    monkeypatch.setenv("FAKE_PIDFILE", str(pidfile))
    code = tmp_path / "child.py"
    code.write_text(CHILD.format(src=SRC, extra=["--hang-pid"], max_wait="5"), encoding="utf-8")
    g = tmp_path / "gpurun.py"
    g.write_text(GPURUN.format(src=SRC), encoding="utf-8")
    p = subprocess.Popen([PY, str(g), str(code)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        end = time.time() + 60
        while not pidfile.exists() and time.time() < end:
            time.sleep(0.05)
        fpid = int(pidfile.read_text())
        seen = False
        end = time.time() + 10
        while time.time() < end and not seen:
            own = json.loads((gl.gpu_lock_dir() / "owner.json").read_text(encoding="utf-8"))
            seen = any(r.get("pid") == fpid for r in own.get("tree") or [])
            time.sleep(0.1)
        psutil.Process(fpid).kill()
        out, err = p.communicate(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    assert seen, err
    assert "held by a parent process" in err, err
    assert not gl.gpu_lock_dir().exists(), err          # gpu-run released its own lock afterwards


def test_inherited_lock_never_calls_set_tree(monkeypatch, fake, tmp_path, capsys):
    from render_qa import blender_run
    calls = []
    monkeypatch.setattr(gl.GpuLock, "set_tree", lambda self, recs: calls.append(len(recs)) or True)
    _write_owner(_parent_rec())
    _env(monkeypatch)
    rc = blender_run.main(["--blender", str(fake), "--gpu-lock", "--wait", "0.1", "--max-wait", "2", "--quiet",
                           "-o", str(tmp_path / "o.json"), "--", "-P", "a.py", "--sleep"])
    assert rc == 0 and len(fake.calls()) == 1
    assert "held by a parent" in capsys.readouterr().err
    assert calls == []                                   # A0.7: set_tree is never called under an inherited lock


def test_without_gpu_lock_flag_the_inherited_env_is_ignored(monkeypatch, fake, tmp_path, capsys):
    from render_qa import blender_run
    _write_owner(_parent_rec())
    _env(monkeypatch)
    rc = blender_run.main(["--blender", str(fake), "--quiet", "-o", str(tmp_path / "o.json"), "--", "-P", "a.py"])
    assert rc == 0 and len(fake.calls()) == 1
    assert "held by a parent" not in capsys.readouterr().err


# ------------------------------------------------------------------ gpu-run has the same ancestry check

def test_gpu_run_sibling_with_a_copied_held_variable_waits_and_exits_75(holder, tmp_path):
    """Audit mutant A8: gpu-run must not trust a bare STUDIO_GPU_LOCK_HELD copied into a non-descendant."""
    marker = tmp_path / "ran.txt"
    env = dict(os.environ, PYTHONUTF8="1",
               STUDIO_GPU_LOCK_HELD=f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{NONCE}")
    t0 = time.monotonic()
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--wait", "0.2", "--max-wait", "2", "--", PY, "-c",
                        f"open({str(marker)!r}, 'w').write('x')"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert r.returncode == 75, r.stdout + r.stderr
    assert not marker.exists() and "held by a parent process" not in r.stderr
    assert time.monotonic() - t0 >= 2.0


# ------------------------------------------------------------------ B1 / #66: malformed records fail closed WITHOUT raising

@pytest.mark.parametrize("extra", [
    {"pid": -5},                       # psutil.Process(-5) raises ValueError
    {"pid": 0},
    {"create_time": "x"},              # float("x") raises ValueError in the liveness check
    {"create_time": [1]},
    {"pid": True},                     # a bool is not a pid
], ids=lambda e: ",".join(f"{k}={v!r}" for k, v in e.items()))
def test_malformed_owner_record_is_not_inherited(monkeypatch, extra):
    _write_owner(_parent_rec(**extra))
    _env(monkeypatch)
    assert gl.held_by_ancestor() is False                                 # no exception, caller waits normally


def test_malformed_tree_entry_does_not_raise(monkeypatch):
    _write_owner(_parent_rec(tree=[{"pid": -1, "create_time": "x"}, "junk", {"pid": "a"}]))
    _env(monkeypatch)
    assert gl.held_by_ancestor() is True                                  # the valid owner still counts
    assert gl.alive_holders({"pid": 1, "tree": [{"pid": -1}, {"pid": 5, "create_time": "x"}]}) is not None


def test_parents_raises_unexpected_oserror(parent_holds, monkeypatch):
    def boom(self):
        raise OSError("handle table unreadable")
    monkeypatch.setattr(psutil.Process, "parents", boom)
    assert gl.held_by_ancestor() is False


def test_ancestor_create_time_oserror_is_not_inherited(parent_holds, monkeypatch):
    class Odd:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            raise OSError("handle gone")
    parent_pid = psutil.Process().parent().pid
    monkeypatch.setattr(psutil.Process, "parents", lambda self: [Odd(parent_pid)])
    assert gl.held_by_ancestor() is False


def test_record_alive_rejects_non_positive_and_bool_pids_without_asking_the_os(monkeypatch):
    asked = []
    real = psutil.Process

    def spy(pid=None):
        asked.append(pid)
        return real(pid)
    monkeypatch.setattr(psutil, "Process", spy)
    for bad in (0, -5, True, False, "x", None, 1e400):
        assert gl._record_alive({"pid": bad}) is False
    assert asked == []                                   # none of them reached psutil


# ------------------------------------------------------------------ B1 round 1: liveness is dead / alive / unknown

def _live_owner(**extra):
    """owner.json of a really running process (this one), as a holder would have written it."""
    rec = {"token": "live-token", "owner": "live holder", **gl.process_record(), "tree": [], **extra}
    _write_owner(rec)
    return rec


def _inject(monkeypatch, where):
    me = os.getpid()
    real_proc = psutil.Process
    if where == "ctor":
        def ctor(pid=None):
            if pid == me:
                raise OSError("injected: process handle")
            return real_proc(pid)
        monkeypatch.setattr(psutil, "Process", ctor)
    elif where == "create_time":
        monkeypatch.setattr(real_proc, "create_time", lambda self: (_ for _ in ()).throw(OSError("injected")))
    elif where == "status":
        monkeypatch.setattr(real_proc, "status", lambda self: (_ for _ in ()).throw(OSError("injected")))
    elif where == "name":
        def denied(self):
            raise psutil.AccessDenied(self.pid)
        monkeypatch.setattr(real_proc, "create_time", denied)
        monkeypatch.setattr(real_proc, "name", lambda self: (_ for _ in ()).throw(OSError("injected")))
    elif where == "value":
        def bad(pid=None):
            if pid == me:
                raise ValueError("injected")
            return real_proc(pid)
        monkeypatch.setattr(psutil, "Process", bad)


@pytest.mark.parametrize("where", ["ctor", "create_time", "status", "name", "value"])
def test_psutil_oserror_on_a_live_owner_never_makes_the_lock_breakable(monkeypatch, where):
    _live_owner()
    _inject(monkeypatch, where)
    stale, why = gl.lock_is_stale()
    assert stale is False and why.startswith("held"), (stale, why)
    with pytest.raises(SystemExit):                              # a second job waits, then gives up: no overlap
        with gl.gpu_lock("second", wait_s=0.05, max_s=0.5):
            pytest.fail("the live holder's lock must not be broken")
    assert json.loads((gl.gpu_lock_dir() / "owner.json").read_text(encoding="utf-8"))["token"] == "live-token"


def test_unknown_liveness_is_not_ownership(parent_holds, monkeypatch):
    assert gl.held_by_ancestor() is True                          # positive control
    monkeypatch.setattr(psutil.Process, "status", lambda self: (_ for _ in ()).throw(OSError("injected")))
    assert gl._record_state(_parent_rec()) == gl.UNKNOWN
    assert gl.held_by_ancestor() is False                         # unknown is held for the breaker, not ours


@pytest.mark.parametrize("ct", ["x", [1], float("nan"), None, {}])
def test_live_pid_with_an_unreadable_start_time_stays_held_for_the_breaker(ct):
    _live_owner(create_time=ct)
    stale, why = gl.lock_is_stale()
    assert stale is False and why.startswith("held"), (stale, why)


def test_dead_states_are_still_dead():
    assert gl._record_state({"pid": -5}) == gl.DEAD
    assert gl._record_state("junk") == gl.DEAD
    me = {"pid": os.getpid(), "create_time": 1.0}                 # numeric and different: the pid was reused
    assert gl._record_state(me) == gl.DEAD
    assert gl._record_state(gl.process_record()) == gl.ALIVE


@pytest.mark.parametrize("tree", [5, True, 1.5, "abc", {"pid": 1}, [5, None, "x"]])
def test_malformed_tree_never_raises(monkeypatch, tree):
    _write_owner(_parent_rec(tree=tree))
    _env(monkeypatch)
    assert isinstance(gl.held_by_ancestor(), bool)                # the owner record itself is fine
    assert isinstance(gl.lock_is_stale()[0], bool)
    assert isinstance(gl.alive_holders(_parent_rec(tree=tree)), list)


@pytest.mark.parametrize("where", ["ctor", "create_time", "status", "name", "value"])
def test_record_state_is_unknown_when_the_os_cannot_be_asked(monkeypatch, where):
    rec = _live_owner()
    _inject(monkeypatch, where)
    assert gl._record_state(rec) == gl.UNKNOWN
