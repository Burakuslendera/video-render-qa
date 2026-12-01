"""blender-run: fixed flags, version record, timeout, exit codes, executable lookup.

Most tests use a fake Blender (a tiny wrapper around this Python); the last group runs a real Blender and is
skipped when none is found (set RENDER_QA_BLENDER).
"""
import json
import os
import pathlib
import shutil
import stat
import sys
import textwrap
import time

import pytest

from render_qa import blender_run as br
from render_qa import gpu_lock as gl
from render_qa.blender_run import (FIXED_FLAGS, BlenderNotFound, build_command, main, resolve_blender,
                                   run_blender)

FAKE = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    if a == ["--version"]:
        print("Blender 9.9.9\\n\\tbuild date: x\\n\\tbuild hash: y")
        sys.exit(0)
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(a) + "\\n")
    if "--hang" in a:
        time.sleep(120)
    if "--sleep" in a:
        time.sleep(1.5)
    if "--hang-pid" in a:
        with open(os.environ["FAKE_PIDFILE"], "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        time.sleep(120)
    if "--spawn-orphan" in a:
        import subprocess
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)"])
        time.sleep(120)
    if "--fail" in a:
        print("Traceback: boom", file=sys.stderr)
        sys.exit(1)
    print("fake ok")
''')


class Fake(str):
    """Path (as str) of the fake executable; also lists the calls it received."""
    log = None

    @property
    def name(self):
        return pathlib.Path(self).name

    def calls(self):
        return [json.loads(x) for x in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Path of a fake Blender executable; every call (except --version) is appended to FAKE_LOG."""
    script = tmp_path / "fake_blender.py"
    script.write_text(FAKE, encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    for v in (br.ENV_VAR, br.LEGACY_ENV_VAR):
        monkeypatch.delenv(v, raising=False)
    if sys.platform == "win32":
        exe = tmp_path / "fakeblender.cmd"
        # %~dp0 keeps the script path out of the .cmd text (cmd reads that text in the ANSI code page)
        exe.write_text(f'@"{sys.executable}" "%~dp0{script.name}" %*\r\n', encoding="ascii")
    else:
        exe = tmp_path / "fakeblender"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    f = Fake(exe)
    f.log = log
    return f


def test_build_command_puts_fixed_flags_first_and_caller_args_last():
    cmd = build_command("blender", ["-P", "s.py", "--", "x"], blend="a.blend")
    assert cmd == ["blender", "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "a.blend",
                   "-P", "s.py", "--", "x"]
    for f in ("-b", "--factory-startup", "--python-exit-code"):
        assert f in cmd


def test_flags_present_on_every_call_and_version_recorded(fake, tmp_path):
    r1 = run_blender(["-P", "a.py"], blender=fake)
    r2 = run_blender(["--python-expr", "pass"], blend="x.blend", blender=fake)
    calls = fake.calls()
    assert len(calls) == 2
    for c in calls:
        assert c[:5] == FIXED_FLAGS
    assert r1.blender["version"] == "9.9.9" and r2.blender["version"] == "9.9.9"
    assert r1.exit_code == 0 and "fake ok" in r1.stdout


def test_failing_script_exits_nonzero_and_json_has_version(fake, tmp_path):
    out = tmp_path / "run.json"
    rc = main(["--blender", str(fake), "-o", str(out), "--quiet", "--", "--fail"])
    assert rc == 1
    env = json.loads(out.read_text(encoding="utf-8"))
    assert env["tool"] == "blender-run" and env["result"] == "FAIL"
    d = env["data"]
    assert d["blender"]["version"] == "9.9.9" and d["returncode"] == 1 and d["flags"] == FIXED_FLAGS
    assert "boom" in d["stderr_tail"]


def test_success_exit_zero(fake, tmp_path):
    out = tmp_path / "run.json"
    assert main(["--blender", str(fake), "-o", str(out), "--quiet", "--", "-P", "ok.py"]) == 0
    env = json.loads(out.read_text(encoding="utf-8"))
    assert env["result"] == "PASS" and env["data"]["exit_code"] == 0


def test_timeout_exits_4_and_kills_the_process_tree(fake, tmp_path):
    out = tmp_path / "run.json"
    t0 = time.monotonic()
    rc = main(["--blender", str(fake), "--timeout", "2", "-o", str(out), "--quiet", "--", "--hang"])
    assert rc == 4
    assert time.monotonic() - t0 < 30            # the child sleeps 120 s: it was killed, not awaited
    env = json.loads(out.read_text(encoding="utf-8"))
    assert env["data"]["timed_out"] is True and env["data"]["exit_code"] == 4 and env["result"] == "FAIL"


def test_timeout_zero_means_no_timeout(fake):
    assert run_blender(["-P", "a.py"], blender=fake, timeout=0).exit_code == 0


def test_blender_not_found(monkeypatch, tmp_path, capsys):
    for v in (br.ENV_VAR, br.LEGACY_ENV_VAR):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_blender() is None
    with pytest.raises(BlenderNotFound):
        run_blender([])
    assert main(["--", "-P", "x.py"]) == 3
    assert "not found" in capsys.readouterr().err


def test_missing_explicit_path_is_an_error_not_a_fallback(fake, monkeypatch, tmp_path):
    monkeypatch.setenv(br.ENV_VAR, str(fake))
    with pytest.raises(BlenderNotFound):
        resolve_blender(tmp_path / "typo")


def test_lookup_order(fake, monkeypatch, tmp_path):
    other = tmp_path / "other.exe"
    other.write_text("", encoding="utf-8")
    monkeypatch.setenv(br.LEGACY_ENV_VAR, str(other))
    assert resolve_blender() == str(other)
    monkeypatch.setenv(br.ENV_VAR, str(fake))
    assert resolve_blender() == str(fake)
    assert resolve_blender(other) == str(other)       # explicit beats the environment


def test_config_file_exe(fake, monkeypatch, tmp_path):
    (tmp_path / "render-qa.toml").write_text(f'[blender]\nexe = "{fake.name}"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    from render_qa import config
    config.load_file.cache_clear()
    assert resolve_blender() == str(fake)


def test_usage_error_on_negative_timeout(capsys):
    assert main(["--timeout", "-1", "--"]) == 2


def test_gpu_lock_is_held_while_blender_runs(fake, tmp_path, monkeypatch):
    seen = {}
    real = br.run_blender

    def spy(*a, **k):
        seen["held"] = gl.gpu_lock_dir().exists()
        return real(*a, **k)

    monkeypatch.setattr(br, "run_blender", spy)
    assert main(["--blender", str(fake), "--gpu-lock", "--quiet", "-o", str(tmp_path / "o.json"), "--", "-P", "a"]) == 0
    assert seen["held"] is True
    assert not gl.gpu_lock_dir().exists()             # released afterwards
    seen.clear()
    assert main(["--blender", str(fake), "--quiet", "-o", str(tmp_path / "o.json"), "--", "-P", "a"]) == 0
    assert seen["held"] is True                        # the lock is on by default: no flag needed
    seen.clear()
    assert main(["--blender", str(fake), "--quiet", "--no-gpu-lock", "-o", str(tmp_path / "o.json"), "--", "-P", "a"]) == 0
    assert seen["held"] is False                       # only the explicit opt-out runs unlocked


# ---------------------------------------------------------------- the lock is on by default (one folder per machine)

def _lock_envelope(fake, tmp_path, capsys, *extra):
    out = tmp_path / "lock.json"
    capsys.readouterr()
    rc = main(["--blender", str(fake), "--quiet", "-o", str(out), *extra, "--", "-P", "a"])
    return rc, capsys.readouterr().err, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_default_lock_folder_and_source_are_recorded(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    from render_qa import lock_path
    rc, err, env_ = _lock_envelope(fake, tmp_path, capsys)
    assert rc == 0, err
    d = env_["data"]
    assert d["gpu_lock"] is True and d["gpu_lock_source"] == "default" and d["gpu_lock_path"] == str(lock_path.default_lock_path())
    assert d["gpu_lock_inherited"] is False


def test_no_gpu_lock_is_an_explicit_warned_opt_out(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    from render_qa import lock_path
    rc, err, env_ = _lock_envelope(fake, tmp_path, capsys, "--no-gpu-lock")
    assert rc == 0 and env_["data"]["gpu_lock"] is False and env_["data"]["gpu_lock_path"] is None
    assert "WITHOUT the GPU lock" in err and not lock_path.default_lock_path().exists()


def test_broken_machine_config_stops_before_blender_starts(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    from render_qa import lock_path
    f = lock_path.machine_config_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{bad", encoding="utf-8")
    rc, err, env_ = _lock_envelope(fake, tmp_path, capsys)
    assert rc == 3 and env_["result"] == "FAIL" and "valid JSON" in env_["summary"]
    assert fake.calls() == []                              # Blender was never started


def test_a_lock_split_stops_before_blender_starts(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    with gl.gpu_lock("holder", wait_s=0.05, lock=tmp_path / "team", source="env"):
        rc, err, env_ = _lock_envelope(fake, tmp_path, capsys)
    assert rc == 76 and "lock split" in env_["summary"] and fake.calls() == []


# ---------------------------------------------------------------- exit codes, envelopes, process tree

def test_config_error_is_usage_not_lock_timeout(fake, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RENDER_QA_CONFIG", str(tmp_path / "nope.toml"))
    for extra in ([], ["--gpu-lock"]):
        assert main(["--blender", str(fake), "--quiet", *extra, "--", "-P", "a"]) == 2
    assert "configuration error" in capsys.readouterr().err


def test_75_only_when_the_lock_is_not_acquired(fake, tmp_path, monkeypatch):
    lock = gl.gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / "sahip.txt").write_text("someone else", encoding="utf-8")      # a held lock that is never broken
    out = tmp_path / "o.json"
    rc = main(["--blender", str(fake), "--gpu-lock", "--wait", "0.1", "--max-wait", "0.5", "--quiet",
               "-o", str(out), "--", "-P", "a"])
    assert rc == 75
    assert json.loads(out.read_text(encoding="utf-8"))["data"]["exit_code"] == 75
    assert fake.calls() == []


def test_envelope_written_for_not_found_and_bad_path(monkeypatch, tmp_path):
    for v in (br.ENV_VAR, br.LEGACY_ENV_VAR):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    out = tmp_path / "nf.json"
    assert main(["-o", str(out), "--", "-P", "x.py"]) == 3
    env = json.loads(out.read_text(encoding="utf-8"))
    assert env["result"] == "FAIL" and env["data"]["exit_code"] == 3
    out2 = tmp_path / "bad.json"
    assert main(["--blender", str(tmp_path / "typo"), "-o", str(out2), "--", "-P", "x.py"]) == 3
    assert json.loads(out2.read_text(encoding="utf-8"))["data"]["exit_code"] == 3


def test_empty_invocation_is_a_usage_error(fake, capsys):
    assert main(["--blender", str(fake), "--"]) == 2
    assert main(["--blender", str(fake)]) == 2
    assert fake.calls() == []
    assert main(["--blender", str(fake), "--quiet", "--blend", "x.blend"]) in (0, 1)   # a .blend alone is something to run


def test_lock_records_the_blender_process_tree(fake, tmp_path):
    """While Blender runs under --gpu-lock the owner file lists its live processes."""
    seen = {}
    real = br.tree_records

    def spy(root):
        recs = real(root)
        if recs:
            seen["tree"] = recs
            seen["owner"] = gl.read_lock_owner(gl.gpu_lock_dir())
        return recs

    br.tree_records = spy
    try:
        assert main(["--blender", str(fake), "--gpu-lock", "--quiet", "-o", str(tmp_path / "o.json"),
                     "--", "--sleep"]) == 0
    finally:
        br.tree_records = real
    assert seen["tree"]


def test_hung_run_after_timeout_returns_even_if_a_grandchild_holds_the_pipe(fake, tmp_path):
    t0 = time.monotonic()
    r = run_blender(["--spawn-orphan"], blender=fake, timeout=2, kill_wait_s=5)
    assert r.timed_out and r.exit_code == 4
    assert time.monotonic() - t0 < 40


def _alive(pid):
    import psutil
    try:
        return psutil.Process(pid).is_running() and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("gpu_lock", [False, True])
def test_killing_blender_run_kills_blender(fake, tmp_path, monkeypatch, gpu_lock):
    """A hard kill of blender-run (TerminateProcess / SIGKILL) must not leave Blender running, and with the
    GPU lock the lock must not look reclaimable while Blender still ran. Windows: kill-on-close job; Linux:
    own session plus parent-death signal."""
    import subprocess
    import psutil
    pidfile = tmp_path / "blender.pid"
    monkeypatch.setenv("FAKE_PIDFILE", str(pidfile))
    cmd = [sys.executable, "-m", "render_qa.blender_run", "--blender", str(fake), "--quiet", "-o", str(tmp_path / "o.json")]
    if gpu_lock:
        cmd.append("--gpu-lock")
    p = subprocess.Popen(cmd + ["--", "--hang-pid"])
    try:
        t0 = time.monotonic()
        while not pidfile.exists() and time.monotonic() - t0 < 30:
            time.sleep(0.2)
        assert pidfile.exists(), "fake Blender did not start"
        pid = int(pidfile.read_text(encoding="utf-8"))
        assert _alive(pid)
        if gpu_lock:
            time.sleep(1.0)                                      # let the tree be recorded
            stale, why = gl.lock_is_stale(gl.gpu_lock_dir())
            assert not stale, why
            assert gl.read_lock_owner(gl.gpu_lock_dir()).get("tree")
        psutil.Process(p.pid).kill()                              # hard kill: no handlers run
        p.wait(10)
        t0 = time.monotonic()
        while _alive(pid) and time.monotonic() - t0 < 15:
            time.sleep(0.2)
        assert not _alive(pid), "Blender was orphaned"
    finally:
        if p.poll() is None:
            p.kill()


# ---------------------------------------------------------------- real Blender (optional)

def _configured():
    """A Blender is wanted when an environment variable names one (even a wrong one: that must fail the
    tests, not skip them) or `blender` is on PATH."""
    return bool(os.environ.get(br.ENV_VAR) or os.environ.get(br.LEGACY_ENV_VAR) or shutil.which("blender"))


needs_blender = pytest.mark.skipif(not _configured(), reason="Blender not found (set RENDER_QA_BLENDER)")


@pytest.fixture
def real_blender():
    return resolve_blender()          # raises BlenderNotFound when the configured path is wrong: the test fails


@needs_blender
def test_real_blender_raising_script_exits_nonzero(tmp_path, real_blender):
    s = tmp_path / "boom.py"
    s.write_text("raise RuntimeError('deliberate failure')\n", encoding="utf-8")
    out = tmp_path / "run.json"
    rc = main(["--timeout", "120", "-o", str(out), "--quiet", "--", "-P", str(s)])
    assert rc == 1
    d = json.loads(out.read_text(encoding="utf-8"))["data"]
    assert d["returncode"] != 0 and d["blender"]["version"]
    assert "deliberate failure" in d["stdout_tail"] + d["stderr_tail"]


@needs_blender
def test_real_blender_ok_script_and_flags(tmp_path, real_blender):
    s = tmp_path / "ok.py"
    s.write_text("import bpy\nprint('FS', bpy.app.factory_startup, bpy.app.background)\n", encoding="utf-8")
    r = run_blender(["-P", str(s)], timeout=120)
    assert r.exit_code == 0 and r.blender["version"]
    assert "FS True True" in r.stdout
    assert r.cmd[1:6] == FIXED_FLAGS


@needs_blender
def test_real_blender_hang_times_out_with_exit_4(tmp_path, real_blender):
    s = tmp_path / "hang.py"
    s.write_text("import time\ntime.sleep(300)\n", encoding="utf-8")
    t0 = time.monotonic()
    rc = main(["--timeout", "5", "-o", str(tmp_path / "o.json"), "--quiet", "--", "-P", str(s)])
    assert rc == 4 and time.monotonic() - t0 < 60
