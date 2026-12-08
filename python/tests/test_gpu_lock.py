"""GPU lock: ownership tokens, atomic stale-lock breaking, races between waiting agents, process-tree records."""
import json
import os
import subprocess
import sys
import threading
import time

import psutil
import pytest

from render_qa import gpu_lock as gl


def _dead_record() -> dict:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait(20)
    # create_time 1.0 never matches a live process, even if the pid was reused meanwhile
    return {"pid": p.pid, "create_time": 1.0, "name": "python.exe"}


def _write_stale_lock(lock, token="old-token"):
    lock.mkdir(parents=True)
    (lock / gl.OWNER_FILE).write_text(json.dumps({"token": token, "owner": "killed agent", **_dead_record(),
                                                  "tree": []}), encoding="utf-8")


def _token(lock):
    return json.loads((lock / gl.OWNER_FILE).read_text(encoding="utf-8"))["token"]


def test_stale_break_fails_when_the_lock_changed_in_between():
    """Two waiters both saw the same stale lock; only the first may break it. The second must not delete
    the fresh lock the first one created meanwhile (old code: check-then-rmtree, it did)."""
    lock = gl.gpu_lock_dir()
    _write_stale_lock(lock)
    seen_a = gl.read_lock_owner(lock)
    seen_b = gl.read_lock_owner(lock)
    assert gl.lock_is_stale(lock)[0]
    assert gl.break_stale_lock(lock, seen_a["token"])  # waiter A breaks it
    os.mkdir(lock)  # and takes the lock
    gl._write_owner(lock, {"token": "token-a", "owner": "A", **gl.process_record(), "tree": []})
    assert not gl.break_stale_lock(lock, seen_b["token"])  # waiter B acts on what it saw: refused
    assert _token(lock) == "token-a"


def test_break_refuses_a_live_lock_even_with_the_right_token():
    lock = gl.gpu_lock_dir()
    with gl.gpu_lock("holder") as h:
        assert not gl.break_stale_lock(lock, h.token)
        assert lock.is_dir()


def test_release_never_deletes_someone_elses_lock():
    lock = gl.gpu_lock_dir()
    with gl.gpu_lock("first") as h:
        # the lock was taken over meanwhile (e.g. wrongly reclaimed): another token is in the owner file
        gl._write_owner(lock, dict(h.record, token="someone-else"))
        assert not gl.release_gpu_lock(lock, h.token)
    assert lock.is_dir() and _token(lock) == "someone-else"
    assert gl.release_gpu_lock(lock, "someone-else") and not lock.exists()


def test_threads_starting_from_a_stale_lock_never_overlap():
    lock = gl.gpu_lock_dir()
    _write_stale_lock(lock)
    inside, max_inside, done = [0], [0], []
    guard = threading.Lock()

    def agent(name):
        with gl.gpu_lock(name, wait_s=0.01, max_s=30):
            with guard:
                inside[0] += 1
                max_inside[0] = max(max_inside[0], inside[0])
            time.sleep(0.05)
            with guard:
                inside[0] -= 1
        done.append(name)

    threads = [threading.Thread(target=agent, args=(f"agent{i}",)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(done) == 6 and max_inside[0] == 1
    assert not lock.exists()


AGENT = r"""
import json, sys, time
from render_qa.gpu_lock import gpu_lock
with gpu_lock(sys.argv[1], wait_s=0.02, max_s=60):
    t0 = time.time()
    time.sleep(0.4)
    t1 = time.time()
print(json.dumps([t0, t1]))
"""


def test_two_waiting_agent_processes_take_a_stale_lock_one_after_the_other():
    lock = gl.gpu_lock_dir()
    _write_stale_lock(lock)
    env = dict(os.environ, RENDER_QA_GPU_LOCK=str(lock))
    procs = [subprocess.Popen([sys.executable, "-c", AGENT, f"agent{i}"], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for i in range(2)]
    spans = []
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        spans.append(json.loads(out.strip().splitlines()[-1]))
    (a0, a1), (b0, b1) = sorted(spans)
    assert a1 <= b0, f"critical sections overlap: {spans}"
    assert not lock.exists()


def test_recorded_tree_keeps_the_lock_held_after_the_holder_died():
    lock = gl.gpu_lock_dir()
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        rec = gl.process_record(worker.pid)
        lock.mkdir(parents=True)
        (lock / gl.OWNER_FILE).write_text(json.dumps({"token": "t", **_dead_record(), "tree": [rec]}),
                                          encoding="utf-8")
        stale, why = gl.lock_is_stale(lock)
        assert not stale and f"pid {worker.pid}" in why
    finally:
        worker.kill()
        worker.wait(20)
    assert gl.lock_is_stale(lock)[0]


def test_unreadable_owner_file_is_never_stale():
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / gl.OWNER_FILE).write_text("{not json", encoding="utf-8")
    old = time.time() - gl.STALE_NO_OWNER_S - 100
    os.utime(lock, (old, old))
    assert gl.read_lock_owner(lock) is gl.UNREADABLE
    stale, why = gl.lock_is_stale(lock)
    assert not stale and "unreadable" in why
    with pytest.raises(SystemExit):
        with gl.gpu_lock("waiter", wait_s=0.05, max_s=0.2):
            pass
    assert lock.is_dir()


def test_lock_without_owner_file_becomes_stale():
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    assert gl.lock_is_stale(lock)[0] is False
    old = time.time() - gl.STALE_NO_OWNER_S - 5
    os.utime(lock, (old, old))
    assert gl.lock_is_stale(lock)[0] is True


def test_reused_pid_is_not_a_live_holder():
    me = gl.process_record()
    assert gl._record_alive(me)
    assert not gl._record_alive(dict(me, create_time=me["create_time"] - 1000))


def test_access_denied_falls_back_to_the_process_name(monkeypatch):
    class Hidden:
        def __init__(self, pid):
            self.pid = pid

        def create_time(self):
            raise psutil.AccessDenied(self.pid)

        def name(self):
            return "service.exe"

        def status(self):
            return psutil.STATUS_RUNNING

    monkeypatch.setattr(psutil, "Process", Hidden)
    assert not gl._record_alive({"pid": 4, "create_time": 1.0, "name": "python.exe"})  # pid reused
    assert gl._record_alive({"pid": 4, "create_time": 1.0, "name": "Service.exe"})


MUTEX_HOLDER = r"""
import sys, time
from pathlib import Path
from render_qa.gpu_lock import _mutex
with _mutex(Path(sys.argv[1])):
    print("held", flush=True)
    time.sleep(60)
"""


def test_mutex_of_a_killed_process_is_free_at_once():
    """The mutex is an OS file lock: a process killed inside the critical section cannot leave it behind."""
    lock = gl.gpu_lock_dir()
    p = subprocess.Popen([sys.executable, "-c", MUTEX_HOLDER, str(lock)], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(TimeoutError):
            with gl._mutex(lock, timeout_s=0.2):
                pass
        for q in psutil.Process(p.pid).children(recursive=True) + [psutil.Process(p.pid)]:
            q.kill()  # hard kill (on Windows also the interpreter behind a venv launcher)
        p.wait(20)
    finally:
        if p.poll() is None:
            p.kill()
    t0 = time.monotonic()
    with gl._mutex(lock, timeout_s=5):      # a mutex that stayed held would raise TimeoutError after 5 s
        pass
    assert time.monotonic() - t0 < 4.5      # loose on purpose: a loaded machine once took more than 2 s


def test_mutex_excludes_threads_of_the_same_process():
    lock = gl.gpu_lock_dir()
    order = []

    def other():
        with gl._mutex(lock, timeout_s=10):
            order.append("other")

    with gl._mutex(lock):
        t = threading.Thread(target=other)
        t.start()
        time.sleep(0.2)
        order.append("first")
    t.join(10)
    assert order == ["first", "other"]


def test_a_lock_freed_during_the_wait_is_retried_at_once(monkeypatch):
    real_mkdir = os.mkdir
    calls = []

    def mkdir_once_busy(path, *a, **k):
        if str(path) == str(gl.gpu_lock_dir()) and not calls:
            calls.append(1)
            raise FileExistsError(path)  # looked busy, but is already gone when we read it
        return real_mkdir(path, *a, **k)

    monkeypatch.setattr(gl.os, "mkdir", mkdir_once_busy)
    t0 = time.time()
    with gl.gpu_lock("waiter", wait_s=30, max_s=60):
        pass
    assert calls and time.time() - t0 < 5


def test_lock_directory_is_removed_when_writing_the_owner_fails(monkeypatch):
    def broken_write(lock, record):
        raise OSError("disk full")

    monkeypatch.setattr(gl, "_write_owner", broken_write)
    with pytest.raises(OSError):
        with gl.gpu_lock("unlucky"):
            pass
    assert not gl.gpu_lock_dir().exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job object")
def test_failed_resume_leaves_no_suspended_child(monkeypatch):
    from render_qa import winjob
    made = []

    class RecordingPopen(subprocess.Popen):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    def failing_resume(handle):
        raise OSError(1, "resume failed")

    monkeypatch.setattr(winjob.subprocess, "Popen", RecordingPopen)
    monkeypatch.setattr(winjob, "_resume", failing_resume)
    with pytest.raises(OSError):
        winjob.popen_in_job([sys.executable, "-c", "import time; time.sleep(60)"])
    assert made and made[0].poll() is not None


def test_transient_stat_error_does_not_spin_and_respects_max_s(monkeypatch):
    """lock_is_stale reports "free" when lock.stat() fails transiently; the wait loop must sleep and give up
    after max_s instead of spinning forever."""
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)  # exists, no owner file: read_lock_owner() -> {}
    monkeypatch.setattr(gl, "lock_is_stale", lambda _l=None: (False, "free"))
    calls = {"n": 0}
    real_sleep = time.sleep

    def counting_sleep(s):
        calls["n"] += 1
        real_sleep(s)

    monkeypatch.setattr(gl.time, "sleep", counting_sleep)
    t0 = time.time()
    with pytest.raises(SystemExit):
        with gl.gpu_lock("waiter", wait_s=0.01, max_s=0.3):
            pass
    assert 0.25 < time.time() - t0 < 5
    assert 1 <= calls["n"] < 200  # slept, did not busy-loop


def test_ownerless_cleanup_never_removes_a_directory_we_did_not_create(monkeypatch):
    """We create the directory, fail to write owner.json, and meanwhile another process replaces the
    directory with its own (still ownerless) one. The cleanup must leave that one alone."""
    lock = gl.gpu_lock_dir()

    def boom(_lock, _record):
        shutil_rmtree(lock)
        time.sleep(0.05)  # a real replacement comes later; Linux timestamps tick at about 4 ms
        os.mkdir(lock)  # someone else's fresh directory (a freed inode number is often reused: same st_ino)
        raise OSError("owner write failed")

    import shutil as _sh
    shutil_rmtree = _sh.rmtree
    monkeypatch.setattr(gl, "_write_owner", boom)
    with pytest.raises(OSError):
        with gl.gpu_lock("us"):
            pass
    assert lock.is_dir()  # not deleted


def test_ownerless_cleanup_removes_our_own_directory(monkeypatch):
    lock = gl.gpu_lock_dir()

    def boom(_lock, _record):
        raise OSError("owner write failed")

    monkeypatch.setattr(gl, "_write_owner", boom)
    with pytest.raises(OSError):
        with gl.gpu_lock("us"):
            pass
    assert not lock.exists()


# --- sahip.txt: locks written by other tools (render script, Blender runner, manual mkdir) -------------------

def test_lock_with_only_sahip_is_never_broken_even_after_an_hour():
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / gl.HOLDER_NOTE_FILE).write_text("render.mjs pid 1234\n", encoding="utf-8")
    old = time.time() - 3600
    os.utime(lock, (old, old))
    os.utime(lock / gl.HOLDER_NOTE_FILE, (old, old))
    stale, why = gl.lock_is_stale(lock)
    assert not stale and gl.HOLDER_NOTE_FILE in why
    with pytest.raises(SystemExit):
        with gl.gpu_lock("waiter", wait_s=0.05, max_s=0.3):
            pass
    assert (lock / gl.HOLDER_NOTE_FILE).read_text(encoding="utf-8") == "render.mjs pid 1234\n"
    assert not gl.break_stale_lock(lock, None)
    assert lock.is_dir()


def test_release_does_not_remove_a_foreign_sahip_only_lock():
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / gl.HOLDER_NOTE_FILE).write_text("manual\n", encoding="utf-8")
    assert not gl.release_gpu_lock(lock, "some-token")
    assert lock.is_dir()


def test_empty_lock_directory_still_becomes_stale_but_sahip_directory_does_not():
    empty = gl.gpu_lock_dir()
    empty.mkdir(parents=True)
    held = empty.with_name("held.lock")
    held.mkdir()
    (held / gl.HOLDER_NOTE_FILE).write_text("x\n", encoding="utf-8")
    old = time.time() - gl.STALE_NO_OWNER_S - 5
    os.utime(empty, (old, old))
    os.utime(held, (old, old))
    assert gl.lock_is_stale(empty)[0] is True
    assert gl.lock_is_stale(held)[0] is False


def test_gpu_lock_writes_both_owner_json_and_sahip_txt():
    lock = gl.gpu_lock_dir()
    with gl.gpu_lock("unit-test") as h:
        assert (lock / gl.OWNER_FILE).is_file()
        sahip = (lock / gl.HOLDER_NOTE_FILE).read_text(encoding="utf-8")
        assert "owner: unit-test" in sahip and f"pid: {os.getpid()}" in sahip and h.token in sahip
        assert json.loads((lock / gl.OWNER_FILE).read_text(encoding="utf-8"))["token"] == h.token
    assert not lock.exists()


def test_env_var_selects_the_lock_directory(tmp_path, monkeypatch):
    target = tmp_path / "elsewhere" / "gpu"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(target))
    assert gl.gpu_lock_dir() == target
    with gl.gpu_lock("env"):
        assert (target / gl.HOLDER_NOTE_FILE).is_file()
    assert not target.exists()


def _fail_holder_note(lock, record):
    raise OSError("injected: sahip write")


def _fail_owner(lock, record):
    raise OSError("injected: owner write")


@pytest.mark.parametrize("run", range(10))
def test_directory_is_removed_after_an_injected_failure_10_of_10(run, monkeypatch):
    """Fault injection at every stage a failure can happen: the lock directory must be gone each time."""
    lock = gl.gpu_lock_dir()
    stage = run % 5
    if stage == 0:
        monkeypatch.setattr(gl, "_write_holder_note", _fail_holder_note)
    elif stage == 1:
        monkeypatch.setattr(gl, "_write_owner", _fail_owner)
    exc = {0: OSError, 1: OSError, 2: RuntimeError, 3: KeyboardInterrupt, 4: SystemExit}[stage]
    with pytest.raises(exc):
        with gl.gpu_lock("faulty"):
            if stage >= 2:
                raise exc("injected: body")
    assert not lock.exists()


def test_waiter_behind_a_holder_note_lock_polls_at_the_normal_interval(capsys, monkeypatch):
    """Regression: a foreign sahip.txt-only lock is never broken, so the waiter must not poll at 0.2 s
    nor print a log line every second."""
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / gl.HOLDER_NOTE_FILE).write_text("render.mjs pid 1234\n", encoding="utf-8")
    calls = []
    real = gl.lock_is_stale
    monkeypatch.setattr(gl, "lock_is_stale", lambda l=None: (calls.append(1), real(l))[1])
    with pytest.raises(SystemExit) as e:
        with gl.gpu_lock("waiter", wait_s=1.0, max_s=3.5):
            pass
    err = capsys.readouterr().err
    assert len(calls) <= 6, len(calls)  # 0.2 s polling would give ~18
    assert err.count("[lock] busy") == 1
    assert "remove the directory by hand" in str(e.value)
    assert lock.is_dir()


def test_owner_is_written_before_the_holder_note(monkeypatch):
    order = []
    real_owner, real_note = gl._write_owner, gl._write_holder_note
    monkeypatch.setattr(gl, "_write_owner", lambda l, r: (order.append("owner"), real_owner(l, r))[1])
    monkeypatch.setattr(gl, "_write_holder_note", lambda l, r: (order.append("note"), real_note(l, r))[1])
    with gl.gpu_lock("order"):
        pass
    assert order == ["owner", "note"]


def test_creator_stalled_past_the_stale_limit_does_not_clobber_the_new_owner(monkeypatch, capsys):
    """A creates the directory, stalls; B breaks the empty directory and takes the lock. A must notice
    (directory identity) and neither write into nor later delete B's lock."""
    lock = gl.gpu_lock_dir()
    real_pr = gl.process_record
    state = {"done": False}

    def stalled_process_record(pid=None):
        if not state["done"]:
            state["done"] = True
            old = time.time() - gl.STALE_NO_OWNER_S - 60
            os.utime(lock, (old, old))  # the 60 s stall
            assert gl.break_stale_lock(lock, None)  # B reclaims the empty directory ...
            os.mkdir(lock)  # ... and takes the lock
            gl._write_owner(lock, {"token": "token-b", "owner": "B", **real_pr(), "tree": []})
        return real_pr(pid)

    monkeypatch.setattr(gl, "process_record", stalled_process_record)
    with pytest.raises(SystemExit):  # A starts over and, B being alive, gives up
        with gl.gpu_lock("A", wait_s=0.05, max_s=0.5):
            pytest.fail("A must not own the lock")
    assert lock.is_dir() and _token(lock) == "token-b"
    assert not (lock / gl.HOLDER_NOTE_FILE).exists()
    assert "replaced" in capsys.readouterr().err


# --- B1 / #22: identity without created_id, wait bounded by max_s, remaining fault-injection stages ---------

def test_transient_identity_failure_after_mkdir_still_acquires(monkeypatch):
    """The first _dir_identity call fails (a scanner holds the folder); the quick retry reads it: normal lock."""
    real = gl._dir_identity
    calls = {"n": 0}

    def flaky(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected: stat failed")
        return real(path)

    monkeypatch.setattr(gl, "_dir_identity", flaky)
    with gl.gpu_lock("flaky", wait_s=0.05, max_s=5) as held:
        assert held is not None and (gl.gpu_lock_dir() / gl.OWNER_FILE).is_file()
    assert not gl.gpu_lock_dir().exists()


def test_unknown_identity_never_writes_into_a_foreign_holder_note_lock(monkeypatch):
    """_dir_identity never works after mkdir, and a foreign writer replaces our fresh directory with its own
    holder-note-only lock while we stall. We must not write owner.json into it (nor delete it later)."""
    lock = gl.gpu_lock_dir()
    real_pr = gl.process_record
    state = {"done": False}

    def failing(_path):
        raise OSError("injected: identity unreadable")

    def stalled_process_record(pid=None):
        if not state["done"]:
            state["done"] = True
            import shutil
            shutil.rmtree(lock)
            os.mkdir(lock)
            (lock / gl.HOLDER_NOTE_FILE).write_text("render.mjs pid 1234\n", encoding="utf-8")
        return real_pr(pid)

    monkeypatch.setattr(gl, "_dir_identity", failing)
    monkeypatch.setattr(gl, "process_record", stalled_process_record)
    monkeypatch.setattr(gl, "_created_identity", lambda _l: None)   # also with the quick retries exhausted
    with pytest.raises(SystemExit):
        with gl.gpu_lock("us", wait_s=0.05, max_s=0.6):
            pytest.fail("must not take a lock whose directory identity is unknown")
    assert lock.is_dir()
    assert not (lock / gl.OWNER_FILE).exists()
    assert (lock / gl.HOLDER_NOTE_FILE).read_text(encoding="utf-8").startswith("render.mjs")


def test_holder_note_in_our_fresh_directory_is_never_overwritten(monkeypatch):
    """Identity is known and equal, but a foreign note appeared in the directory: it is not ours to write."""
    lock = gl.gpu_lock_dir()
    real_pr = gl.process_record
    state = {"done": False}

    def noting_process_record(pid=None):
        if not state["done"]:
            state["done"] = True
            (lock / gl.HOLDER_NOTE_FILE).write_text("render.mjs pid 1234\n", encoding="utf-8")
        return real_pr(pid)

    monkeypatch.setattr(gl, "process_record", noting_process_record)
    with pytest.raises(SystemExit):
        with gl.gpu_lock("us", wait_s=0.05, max_s=0.6):
            pytest.fail("a foreign holder note means the lock is not ours")
    assert not (lock / gl.OWNER_FILE).exists()
    assert (lock / gl.HOLDER_NOTE_FILE).read_text(encoding="utf-8").startswith("render.mjs")


def test_wait_is_bounded_by_max_s_even_with_a_long_wait_interval():
    """A live holder, wait_s=30 and max_s=2: the sleep is cut to the remaining time, so the wait ends at about
    max_s, not after 30 s."""
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / gl.OWNER_FILE).write_text(json.dumps({"token": "live", "owner": "me", **gl.process_record(), "tree": []}),
                                      encoding="utf-8")
    t0 = time.monotonic()
    with pytest.raises(SystemExit):
        with gl.gpu_lock("waiter", wait_s=30, max_s=2):
            pass
    dt = time.monotonic() - t0
    assert 1.9 <= dt < 8, dt


def test_process_record_raising_leaves_no_directory(monkeypatch):
    def boom(pid=None):
        raise OSError("injected: process record")

    monkeypatch.setattr(gl, "process_record", boom)
    with pytest.raises(OSError):
        with gl.gpu_lock("faulty"):
            pass
    assert not gl.gpu_lock_dir().exists()


def test_mutex_timeout_while_writing_the_owner_leaves_no_directory(monkeypatch):
    real = gl._mutex
    calls = {"n": 0}

    @gl.contextmanager
    def timing_out(lock, timeout_s=10.0):
        calls["n"] += 1
        if calls["n"] == 1:                 # the owner write; the release afterwards uses the real mutex
            raise TimeoutError("injected: mutex busy")
        with real(lock, timeout_s):
            yield

    monkeypatch.setattr(gl, "_mutex", timing_out)
    with pytest.raises(TimeoutError):
        with gl.gpu_lock("faulty"):
            pass
    assert not gl.gpu_lock_dir().exists()


KILLED_BETWEEN = """
import os, sys
from render_qa import gpu_lock as gl
def die(lock, record):
    os._exit(7)                               # uncatchable: no finally, no release
gl._write_holder_note = die
with gl.gpu_lock("killed", wait_s=0.05, max_s=5):
    pass
"""


def test_kill_between_owner_json_and_holder_note_is_reclaimed_by_the_next_acquisition():
    lock = gl.gpu_lock_dir()
    r = subprocess.run([sys.executable, "-c", KILLED_BETWEEN], capture_output=True, text=True, timeout=60)
    assert r.returncode == 7, r.stderr
    assert (lock / gl.OWNER_FILE).is_file() and not (lock / gl.HOLDER_NOTE_FILE).exists()
    with gl.gpu_lock("next", wait_s=0.05, max_s=10) as held:                 # the dead holder's lock is breakable
        assert held is not None
    assert not lock.exists()


def test_unknown_identity_never_takes_an_empty_directory(monkeypatch):
    """Identity unreadable even after the quick retries: nothing proves the empty directory is ours (someone may
    have replaced it while we stalled), so no owner is written and the run gives up at max_s."""
    monkeypatch.setattr(gl, "_created_identity", lambda _l: None)
    with pytest.raises(SystemExit):
        with gl.gpu_lock("us", wait_s=0.05, max_s=0.6):
            pytest.fail("a lock whose directory identity is unknown must not be taken")
    assert not (gl.gpu_lock_dir() / gl.OWNER_FILE).exists()


def test_a_foreign_owner_file_in_our_fresh_directory_is_never_overwritten(monkeypatch):
    """Same directory identity, but someone wrote an owner.json into it while we stalled: not ours to write."""
    lock = gl.gpu_lock_dir()
    real_pr = gl.process_record
    state = {"done": False}

    def foreign_owner_process_record(pid=None):
        if not state["done"]:
            state["done"] = True
            (lock / gl.OWNER_FILE).write_text(json.dumps({"token": "foreign", "owner": "other", **real_pr(), "tree": []}),
                                              encoding="utf-8")
        return real_pr(pid)

    monkeypatch.setattr(gl, "process_record", foreign_owner_process_record)
    with pytest.raises(SystemExit):
        with gl.gpu_lock("us", wait_s=0.05, max_s=0.6):
            pytest.fail("a foreign owner file means the lock is not ours")
    assert _token(lock) == "foreign"


def test_unreadable_identity_says_so_instead_of_claiming_a_replacement(monkeypatch, capsys):
    monkeypatch.setattr(gl, "_created_identity", lambda _l: None)
    with pytest.raises(SystemExit):
        with gl.gpu_lock("us", wait_s=0.05, max_s=0.4):
            pass
    err = capsys.readouterr().err
    assert "could not read the identity" in err and "replaced" not in err
