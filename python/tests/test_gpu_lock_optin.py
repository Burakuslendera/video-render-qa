"""The GPU lock is OPT-IN: no setting means every job runs unlocked (no wait, no failure, no error warning).

Covers: what counts as "set" (env var, config key, tool flag; blank is not set; there is no per-user default),
the unlocked default path of every tool, the opt-in path still locking, E21 (a lock folder that cannot be created
is exit 3, never a hang and never an unlocked run), and that the unlocked path keeps what the lock wrapper surfaced
(exit codes, 127, tracked process tree).
"""
import json
import os
import subprocess
import sys

import pytest

from render_qa import config
from render_qa import gpu_lock as gl
from render_qa import gpu_run, machine
from render_qa.config import LockSetupError

PY = sys.executable
ENVS = ("RENDER_QA_GPU_LOCK", gl.HELD_ENV)


@pytest.fixture
def unlocked(tmp_path, monkeypatch):
    """No lock setting anywhere, and the per-user state dir redirected so an old-style default folder would show up."""
    for v in ENVS:
        monkeypatch.delenv(v, raising=False)
    state = tmp_path / "userstate"
    monkeypatch.setenv("LOCALAPPDATA", str(state))
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    config.load_file.cache_clear()
    return state


def _child_env():
    return dict(os.environ, PYTHONUTF8="1")


def _run(args, **kw):
    return subprocess.run([PY, "-m", "render_qa.gpu_run", *args], capture_output=True, encoding="utf-8",
                          errors="replace", env=_child_env(), timeout=120, **kw)


PROBE = ("import json, os, sys\n"
         "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps({'lock': os.environ.get('RENDER_QA_GPU_LOCK'),"
         " 'held': os.environ.get('STUDIO_GPU_LOCK_HELD')}))\n")


def _probe(tmp_path, name="seen.json"):
    script = tmp_path / "probe.py"
    script.write_text(PROBE, encoding="utf-8")
    out = tmp_path / name
    return [PY, str(script), str(out)], out


# ---------------------------------------------------------------- what counts as "set"

def test_nothing_set_means_no_lock_folder(unlocked):
    assert config.gpu_lock_setting() is None and gl.gpu_lock_dir() is None
    assert gl.read_lock_owner() is None and gl.lock_is_stale() == (False, "free")
    assert gl.held_by_ancestor() is False


@pytest.mark.parametrize("blank", ["", " ", "   \t"])
def test_blank_env_is_not_set(unlocked, monkeypatch, blank):
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", blank)
    assert gl.gpu_lock_dir() is None


def test_env_var_is_the_opt_in_and_relative_is_against_the_cwd(unlocked, monkeypatch, tmp_path):
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "abs.lock"))
    assert gl.gpu_lock_dir() == tmp_path / "abs.lock"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", "  rel.lock  ")
    assert gl.gpu_lock_dir() == tmp_path / "rel.lock"      # cwd is tmp_path (conftest); the value is trimmed


def test_config_key_is_the_opt_in_relative_to_the_file_and_env_wins(unlocked, monkeypatch, tmp_path):
    (tmp_path / "render-qa.toml").write_text('[paths]\ngpu_lock = "locks/gpu"\n', encoding="utf-8")
    config.load_file.cache_clear()
    assert gl.gpu_lock_dir() == tmp_path / "locks" / "gpu"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "env.lock"))
    assert gl.gpu_lock_dir() == tmp_path / "env.lock"


def test_blank_or_false_config_key_is_not_set_and_a_wrong_type_is_an_error(unlocked, tmp_path):
    for text in ('gpu_lock = ""', 'gpu_lock = "  "', 'gpu_lock = false'):
        (tmp_path / "render-qa.toml").write_text(f"[paths]\n{text}\n", encoding="utf-8")
        config.load_file.cache_clear()
        assert gl.gpu_lock_dir() is None, text
    (tmp_path / "render-qa.toml").write_text("[paths]\ngpu_lock = 5\n", encoding="utf-8")
    config.load_file.cache_clear()
    with pytest.raises(LockSetupError):            # never silently "no lock" when the user tried to set one
        gl.gpu_lock_dir()


def test_there_is_no_per_user_default_folder(unlocked, tmp_path):
    with gl.gpu_lock("x") as lock:
        assert lock is None
    assert not unlocked.exists()                   # nothing was created under the per-user state dir
    assert not any(tmp_path.glob("**/gpu.lock"))


# ---------------------------------------------------------------- unlocked default path

def test_gpu_lock_without_a_setting_yields_none_at_once(unlocked, tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    import time
    t0 = time.monotonic()
    with gl.gpu_lock("a", wait_s=30, max_s=1) as a, gl.gpu_lock("b", wait_s=30, max_s=1) as b:   # two jobs at the same time
        assert a is None and b is None
    assert time.monotonic() - t0 < 1.0              # nothing waited
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_required_lock_without_a_setting_is_an_error_not_an_unlocked_run(unlocked):
    with pytest.raises(LockSetupError) as e:
        with gl.gpu_lock("x", required=True):
            raise AssertionError("ran without the lock that was asked for")
    assert e.value.code == 3 and "RENDER_QA_GPU_LOCK" in e.value.message
    with gl.gpu_lock("x", required=True, enabled=False) as lock:       # --no-lock style: switched off on purpose
        assert lock is None


def test_gpu_run_without_a_setting_runs_unlocked_and_says_so_calmly(unlocked, tmp_path):
    cmd, out = _probe(tmp_path)
    r = _run(["--", *cmd])
    assert r.returncode == 0, r.stderr
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen == {"lock": None, "held": None}                         # no lock, nothing handed down
    assert "running unlocked" in r.stderr and "no lock was used" in r.stderr
    low = r.stderr.lower()
    assert "error" not in low and "warning" not in low and "[lock]" not in low
    assert not unlocked.exists()


# each child announces itself and then waits for the other one: only two runs that are alive at the same time can both
# finish. A lock (or any serialisation) would let the first wait for a partner that can never start. No time bound on
# the machine speed is involved; the 60 s limit only ends a hang.
HANDSHAKE = """
import os, sys, time
me, other = sys.argv[1], sys.argv[2]
open(me, 'w').write('up')
end = time.time() + 60
while not os.path.exists(other):
    if time.time() > end:
        sys.exit(9)
    time.sleep(0.02)
"""


def test_two_unlocked_gpu_runs_overlap_without_waiting(unlocked, tmp_path):
    fa, fb = str(tmp_path / "a.up"), str(tmp_path / "b.up")
    a = subprocess.Popen([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", HANDSHAKE, fa, fb], env=_child_env(),
                         stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    b = subprocess.Popen([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", HANDSHAKE, fb, fa], env=_child_env(),
                         stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    ea, eb = a.communicate(timeout=120)[1], b.communicate(timeout=120)[1]
    assert a.returncode == 0 and b.returncode == 0, (ea, eb)     # both were alive together
    assert "[lock] busy" not in ea + eb


def test_unlocked_gpu_run_still_surfaces_exit_codes(unlocked, tmp_path):
    cmd, out = _probe(tmp_path)
    fail = [PY, "-c", "import sys; sys.exit(7)"]
    assert _run(["--", *fail, "--next--", *cmd]).returncode == 7
    assert out.exists()                                                  # later commands still run by default
    out.unlink()
    assert _run(["--stop-on-error", "--", *fail, "--next--", *cmd]).returncode == 7
    assert not out.exists()
    missing = _run(["--", str(tmp_path / "no-such-program.exe")])
    assert missing.returncode == 127 and "could not start" in missing.stderr


def test_unlocked_gpu_run_still_runs_each_command_as_a_tracked_tree(unlocked, monkeypatch):
    calls = []
    real = gpu_run.run_tracked

    def spy(cmd, **kw):
        calls.append(kw)
        return real(cmd, **kw)

    monkeypatch.setattr(gpu_run, "run_tracked", spy)
    assert gpu_run.main(["--", PY, "-c", "pass"]) == 0
    assert len(calls) == 1 and calls[0]["lock"] is None and calls[0]["use_job"] is True   # job tracking kept, no lock record
    assert gpu_run.main(["--no-job", "--", PY, "-c", "pass"]) == 0 and calls[-1]["use_job"] is False


# ---------------------------------------------------------------- opt-in path still locks

def _holder_probe(tmp_path):
    script = tmp_path / "held.py"
    script.write_text(
        "import json, os, sys\n"
        "lock = os.environ['RENDER_QA_GPU_LOCK']\n"
        "o = json.load(open(os.path.join(lock, 'owner.json'), encoding='utf-8'))\n"
        "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps({'lock': lock, 'owner': o['owner'],"
        " 'held': os.environ.get('STUDIO_GPU_LOCK_HELD')}))\n", encoding="utf-8")
    out = tmp_path / "held.json"
    return [PY, str(script), str(out)], out


def test_env_var_opt_in_locks_and_releases(unlocked, monkeypatch, tmp_path):
    lock = tmp_path / "optin" / "gpu"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(lock))
    cmd, out = _holder_probe(tmp_path)
    r = _run(["--owner", "job", "--", *cmd])
    assert r.returncode == 0, r.stderr
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["owner"].startswith("job [") and seen["lock"] == str(lock)
    assert "lock acquired" in r.stderr and "lock released" in r.stderr
    assert not lock.exists()


def test_config_key_opt_in_locks(unlocked, tmp_path):
    (tmp_path / "render-qa.toml").write_text('[paths]\ngpu_lock = "cfg.lock"\n', encoding="utf-8")
    cmd, out = _holder_probe(tmp_path)
    r = _run(["--", *cmd])
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["lock"] == str(tmp_path / "cfg.lock")


def test_flag_opt_in_locks_without_any_env_and_hands_the_folder_down(unlocked, tmp_path):
    lock = tmp_path / "flag.lock"
    cmd, out = _holder_probe(tmp_path)
    r = _run(["--lock", str(lock), "--", *cmd])
    assert r.returncode == 0, r.stderr
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["lock"] == str(lock) and seen["held"].startswith(str(lock))   # nested tools use this very folder
    assert not lock.exists()


def test_flag_wins_over_env(unlocked, monkeypatch, tmp_path):
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "env.lock"))
    cmd, out = _holder_probe(tmp_path)
    assert _run(["--lock", str(tmp_path / "flag.lock"), "--", *cmd]).returncode == 0
    assert json.loads(out.read_text(encoding="utf-8"))["lock"] == str(tmp_path / "flag.lock")


def test_nested_gpu_run_under_a_flag_lock_does_not_wait_for_its_parent(unlocked, tmp_path):
    lock = tmp_path / "nest.lock"
    cmd, out = _probe(tmp_path)
    # the inner gpu-run has no setting of its own: it learns the folder from the one its parent exported
    r = _run(["--lock", str(lock), "--", PY, "-m", "render_qa.gpu_run", "--", *cmd])
    assert r.returncode == 0, r.stderr
    assert "held by a parent process" in r.stderr and "[lock] busy" not in r.stderr
    assert out.exists()


def test_a_busy_opt_in_lock_still_waits_and_times_out_with_75(unlocked, tmp_path):
    lock = tmp_path / "busy.lock"
    with gl.gpu_lock("someone else", lock=lock):
        r = _run(["--lock", str(lock), "--wait", "0.05", "--max-wait", "0.3", "--", PY, "-c", "pass"])
    assert r.returncode == 75


# ---------------------------------------------------------------- E21: the folder cannot be created

def _guarded(body, tmp_path, timeout=60):
    """Run `body` (python source that asserts) in a child with a short timeout: a regression that removes a guard of
    gpu_lock() would otherwise spin or hang the whole suite for 15 minutes instead of failing fast."""
    script = tmp_path / "guarded.py"
    header = ("import os, sys, time" + chr(10) + "from pathlib import Path" + chr(10) +
              "from render_qa import gpu_lock as gl" + chr(10) + "from render_qa.config import LockSetupError" + chr(10))
    script.write_text(header + body, encoding="utf-8")
    try:
        r = subprocess.run([PY, str(script)], capture_output=True, encoding="utf-8", errors="replace",
                           env=_child_env(), timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the lock code did not stop within {timeout} s (a guard against spinning or hanging is gone)")
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("exc", ["OSError(28, 'No space left on device')", "PermissionError(13, 'Access is denied')"],
                         ids=["other-oserror", "permission-denied-after-retries"])
def test_mkdir_of_the_lock_failing_is_exit_3_not_an_unlocked_run(unlocked, tmp_path, exc):
    _guarded(f"""
target = Path({str(tmp_path / "lk")!r})
real = os.mkdir
def failing(path, *a, **k):
    if os.fspath(path) == str(target):
        raise {exc}
    return real(path, *a, **k)
gl.os.mkdir = failing
gl.time.sleep = lambda s: None
try:
    with gl.gpu_lock("tester", wait_s=0.05, max_s=5, lock=target):
        raise AssertionError("ran without a lock")
except LockSetupError as e:
    assert e.code == 3 and "cannot create the GPU lock" in e.message, e.message
else:
    raise AssertionError("no LockSetupError")
""", tmp_path)


def test_a_lock_that_mkdir_reports_but_that_does_not_exist_is_stopped_not_spun_on(unlocked, tmp_path):
    _guarded(f"""
def ghost(path, *a, **k):
    raise FileExistsError(17, "exists", str(path))
gl.os.mkdir = ghost
gl.time.sleep = lambda s: None
try:
    with gl.gpu_lock("tester", wait_s=0.05, max_s=3600, lock=Path({str(tmp_path / "ghost")!r})):
        raise AssertionError("ran without a lock")
except LockSetupError as e:
    assert "cannot be seen" in e.message, e.message
else:
    raise AssertionError("no LockSetupError")
""", tmp_path, timeout=30)


def test_a_lock_folder_that_is_not_there_after_mkdir_is_not_held(unlocked, tmp_path):
    _guarded(f"""
gl.os.mkdir = lambda path, *a, **k: None          # claims success, creates nothing
try:
    with gl.gpu_lock("tester", wait_s=0.05, max_s=5, lock=Path({str(tmp_path / "phantom")!r})):
        raise AssertionError("ran without a lock")
except LockSetupError as e:
    assert "does not exist after it was created" in e.message, e.message
else:
    raise AssertionError("no LockSetupError")
""", tmp_path)


def test_a_file_at_the_lock_path_is_exit_3_quickly_not_a_6_hour_wait(unlocked, tmp_path):
    blocker = tmp_path / "gpu.lock"
    blocker.write_text("x", encoding="utf-8")
    ran = tmp_path / "ran.txt"
    r = _run(["--lock", str(blocker), "--max-wait", "21600", "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"])
    assert r.returncode == 3 and not ran.exists() and "is a file" in r.stderr


def test_gpu_run_exit_3_and_nothing_runs_when_the_folder_cannot_be_created(unlocked, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x", encoding="utf-8")
    ran = tmp_path / "ran.txt"
    r = _run(["--lock", str(blocker / "sub" / "gpu"), "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"])
    assert r.returncode == 3 and not ran.exists() and "cannot create the GPU lock folder" in r.stderr


def test_bad_config_key_type_is_exit_3_in_gpu_run(unlocked, tmp_path):
    (tmp_path / "render-qa.toml").write_text("[paths]\ngpu_lock = 5\n", encoding="utf-8")
    r = _run(["--", PY, "-c", "pass"])
    assert r.returncode == 3 and "must be a path string" in r.stderr


# ---------------------------------------------------------------- the other tools

BLENDER_FAKE = ("import sys\n"
                "if sys.argv[1:] == ['--version']:\n    print('Blender 9.9.9')\n    sys.exit(0)\n"
                "print('fake ok')\n")


@pytest.fixture
def fake_blender(tmp_path):
    script = tmp_path / "fb.py"
    script.write_text(BLENDER_FAKE, encoding="utf-8")
    if sys.platform == "win32":
        exe = tmp_path / "fb.cmd"
        exe.write_text(f'@"{sys.executable}" "%~dp0fb.py" %*\r\n', encoding="ascii")
    else:
        exe = tmp_path / "fb"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
    return str(exe)


def test_blender_run_without_the_flag_runs_unlocked_and_records_it(unlocked, fake_blender, tmp_path):
    from render_qa import blender_run
    out = tmp_path / "o.json"
    assert blender_run.main(["--blender", fake_blender, "--quiet", "-o", str(out), "--", "-P", "a"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))["data"]
    assert d["gpu_lock"] is False and d["gpu_lock_mode"] == "off"
    assert not unlocked.exists()


def test_blender_run_with_the_flag_but_no_folder_is_exit_3_and_blender_does_not_run(unlocked, fake_blender, tmp_path):
    from render_qa import blender_run
    out = tmp_path / "o.json"
    assert blender_run.main(["--blender", fake_blender, "--gpu-lock", "--quiet", "-o", str(out), "--", "-P", "a"]) == 3
    z = json.loads(out.read_text(encoding="utf-8"))
    assert z["result"] == "FAIL" and "no lock folder is set" in z["summary"]      # a FAIL envelope, never a pass


def test_blender_run_with_the_flag_and_an_uncreatable_folder_is_exit_3(unlocked, fake_blender, tmp_path, monkeypatch):
    from render_qa import blender_run
    blocker = tmp_path / "f"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(blocker / "sub" / "gpu"))
    assert blender_run.main(["--blender", fake_blender, "--gpu-lock", "--quiet", "--", "-P", "a"]) == 3


def test_blender_run_with_the_flag_and_a_folder_records_the_lock(unlocked, fake_blender, tmp_path, monkeypatch):
    from render_qa import blender_run
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "bl.lock"))
    out = tmp_path / "o.json"
    assert blender_run.main(["--blender", fake_blender, "--gpu-lock", "--quiet", "-o", str(out), "--", "-P", "a"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))["data"]
    assert d["gpu_lock"] is True and d["gpu_lock_mode"] == "held"
    assert not (tmp_path / "bl.lock").exists()


def test_resource_sampler_flag_without_a_folder_is_exit_3_and_measures_nothing(unlocked, tmp_path, capsys):
    from render_qa import resource_sampler
    out = tmp_path / "m"
    rc = resource_sampler.main(["-d", str(out), "--gpu-lock", "--no-gpu", "--no-machine", "--", PY, "-c", "pass"])
    assert rc == 3 and not (out / "measurement.json").exists()
    assert "no lock folder is set" in capsys.readouterr().err


def test_resource_sampler_without_the_flag_measures_unlocked(unlocked, tmp_path):
    from render_qa import resource_sampler
    out = tmp_path / "m"
    child = [PY, "-c", "import time; print('Rendered 1/1'); time.sleep(0.3)"]
    resource_sampler.main(["-d", str(out), "--interval", "0.1", "--no-gpu", "--no-machine", "--allow-busy", "--", *child])
    assert (out / "measurement.json").exists() and not unlocked.exists()


def _seek_runner(seen):
    from PIL import Image
    from conftest import scene
    import re

    def run(cmd, cwd, log, lock=None):
        seen.append(lock)
        from pathlib import Path
        if cmd[2] == "render":
            out = Path(cmd[4])
            out.mkdir(parents=True, exist_ok=True)
            last = int(re.search(r"--frames=0-(\d+)", " ".join(cmd)).group(1))
            for i in range(last + 1):
                Image.fromarray(scene(seed=i)).save(out / f"element-{i}.png")
        else:
            n = int(re.search(r"--frame=(\d+)", " ".join(cmd)).group(1))
            Image.fromarray(scene(seed=n)).save(cmd[4])
        return 0, 0.01
    return run


def test_seek_parity_default_unlocked_and_opt_in_locked(unlocked, tmp_path, monkeypatch):
    from render_qa import seek_parity
    monkeypatch.setattr(seek_parity, "npx_path", lambda: "npx")
    seen = []
    out = tmp_path / "o.json"
    assert seek_parity.main(["-c", "C", "--frames", "1", "--allow-unverified-gl", "--no-machine", "-o", str(out)], runner=_seek_runner(seen)) == 0
    assert seen and all(s is None for s in seen)
    assert json.loads(out.read_text(encoding="utf-8"))["data"]["gpu_lock_mode"] == "off"
    seen.clear()
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "sp.lock"))
    assert seek_parity.main(["-c", "C", "--frames", "1", "--allow-unverified-gl", "--no-machine", "-o", str(out)], runner=_seek_runner(seen)) == 0
    assert seen and all(s is not None for s in seen)
    assert json.loads(out.read_text(encoding="utf-8"))["data"]["gpu_lock_mode"] == "held"
    seen.clear()
    assert seek_parity.main(["-c", "C", "--frames", "1", "--allow-unverified-gl", "--no-machine", "--no-lock", "-o", str(out)],
                            runner=_seek_runner(seen)) == 0
    assert seen and all(s is None for s in seen)       # --no-lock wins over a set folder


def test_seek_parity_with_an_uncreatable_folder_is_exit_3_and_renders_nothing(unlocked, tmp_path, monkeypatch):
    from render_qa import seek_parity
    monkeypatch.setattr(seek_parity, "npx_path", lambda: "npx")
    blocker = tmp_path / "f"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(blocker / "sub" / "gpu"))
    seen = []
    out = tmp_path / "o.json"
    assert seek_parity.main(["-c", "C", "--frames", "1", "--allow-unverified-gl", "--no-machine", "-o", str(out)], runner=_seek_runner(seen)) == 3
    assert not seen and not out.exists()


def test_seek_parity_under_a_parent_that_holds_the_lock_does_not_wait_for_it(unlocked, tmp_path, monkeypatch):
    from render_qa import seek_parity
    monkeypatch.setattr(seek_parity, "npx_path", lambda: "npx")
    monkeypatch.setattr(seek_parity, "held_by_ancestor", lambda *a, **k: True)
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "held.lock"))
    seen = []
    out = tmp_path / "o.json"
    assert seek_parity.main(["-c", "C", "--frames", "1", "--allow-unverified-gl", "--no-machine", "-o", str(out)], runner=_seek_runner(seen)) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["data"]["gpu_lock_mode"] == "inherited"
    assert not (tmp_path / "held.lock").exists()


def test_machine_record_names_no_lock_folder_by_default(unlocked, monkeypatch, tmp_path, fake_process_table):
    m = machine.machine_state(0.1)
    assert m["gpu_lock_folder"] is None and m["gpu_lock"] is None
    assert not any("GPU lock" in b for b in m["blockers"])
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(tmp_path / "m.lock"))
    assert machine.machine_state(0.1)["gpu_lock_folder"] == "m.lock"      # the folder name only, never its location


# ---------------------------------------------------------------- pipeline-run

def _gpu_proj(tmp_path):
    from pipeline_helpers import Proj
    proj = Proj(tmp_path)
    proj.write(proj.chain(2, stage_extra={1: 'lock = "gpu"'}))
    return proj


def test_pipeline_gpu_stage_without_a_setting_runs_unlocked_and_passes(unlocked, tmp_path, capsys):
    proj = _gpu_proj(tmp_path)
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"} and proj.runs("s1") == 1
    assert "not opted in" in out + err                             # the table says the stage ran unlocked
    assert "[lock]" not in err
    assert not any(tmp_path.glob("**/gpu.lock"))
    # the output-path locks of pipeline-run are not the GPU lock: they live in the per-user state dir
    assert (unlocked / "render-qa" / "pipeline-locks").is_dir() or (unlocked / "pipeline-locks").is_dir()


def test_pipeline_gpu_stage_with_a_failing_command_is_still_fail_when_unlocked(unlocked, tmp_path, capsys):
    from pipeline_helpers import Proj
    proj = Proj(tmp_path)
    proj.write(proj.chain(2, stage_extra={1: 'lock = "gpu"'}, fail_at=1))
    assert proj.run(capsys)[0] == 1
    assert proj.statuses()["s1"] == "FAIL" and proj.statuses()["s2"] == "BLOCKED"


def test_pipeline_gpu_stage_with_the_flag_locks_and_hands_the_folder_down(unlocked, tmp_path, capsys):
    proj = _gpu_proj(tmp_path)
    lock = tmp_path / "pl.lock"
    code, out, err = proj.run(capsys, "--gpu-lock", str(lock))
    assert code == 0, out + err
    assert "not opted in" not in out + err
    assert not lock.exists()                                          # released afterwards


def test_pipeline_gpu_stage_with_an_uncreatable_lock_folder_is_notm_and_never_run(unlocked, tmp_path, capsys):
    proj = _gpu_proj(tmp_path)
    blocker = tmp_path / "f"
    blocker.write_text("x", encoding="utf-8")
    code, out, err = proj.run(capsys, "--gpu-lock", str(blocker / "sub" / "gpu"))
    assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
    assert "GPU lock could not be set up" in out and proj.runs("s1") == 0 and "Traceback" not in err


def test_output_locks_do_not_depend_on_the_gpu_lock_setting(unlocked, tmp_path, monkeypatch, capsys):
    """M1: one run with RENDER_QA_GPU_LOCK and one without must still exclude each other on the same outputs."""
    from pipeline_helpers import Proj, start
    from test_pipeline_audit import wait_for
    proj = Proj(tmp_path)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"}, hold=True,
                                                       extra="timeout_s = 90"))
    proj.hold.write_text("x")
    team = tmp_path / "team" / "gpu.lock"
    p = start(proj, "--work", str(proj.side / "w1"), env={"RENDER_QA_GPU_LOCK": str(team)})
    try:
        wait_for(lambda: proj.runs("s1") == 1, "the first run to start its stage")
        code, out, err = proj.run(capsys, "--work", str(proj.side / "w2"))        # no GPU lock setting at all
        assert code == 3 and "another pipeline-run" in err
        assert proj.runs("s1") == 1
    finally:
        proj.hold.unlink(missing_ok=True)
        p.communicate(timeout=60)
    assert p.returncode == 0
    # both runs used the one per-user folder; nothing was created next to the GPU lock folder
    assert (unlocked / "render-qa" / "pipeline-locks").is_dir() or (unlocked / "pipeline-locks").is_dir()
    assert not (tmp_path / "team" / "pipeline-locks").exists()


def test_pipeline_without_a_gpu_stage_ignores_an_uncreatable_gpu_lock_folder(unlocked, tmp_path, monkeypatch, capsys):
    """M1: the output locks never touch the GPU lock folder, so a broken one cannot fail a run with no GPU stage."""
    from pipeline_helpers import Proj
    blocker = tmp_path / "f"
    blocker.write_text("x", encoding="utf-8")
    proj = Proj(tmp_path)
    proj.write(proj.chain(2))
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(blocker / "sub" / "gpu.lock"))
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert "WinError" not in err and "Traceback" not in err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"}


# ---------------------------------------------------------------- a leaked STUDIO_GPU_LOCK_HELD is not a setting

def test_a_leaked_held_variable_without_a_setting_does_not_opt_in(unlocked, tmp_path, monkeypatch, fake_process_table):
    """Audit mutant A4: HELD only says "a parent holds this folder"; with no folder set nothing is locked and the
    named folder is never created."""
    ghost = tmp_path / "leaked" / "gpu.lock"
    monkeypatch.setenv(gl.HELD_ENV, f"{ghost}|0123456789ab")
    assert config.gpu_lock_setting() is None and gl.gpu_lock_dir() is None
    assert gl.held_by_ancestor() is False
    cmd, out = _probe(tmp_path)
    r = _run(["--", *cmd])
    assert r.returncode == 0, r.stderr
    assert "no GPU lock is set" in r.stderr and not ghost.parent.exists()
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["lock"] is None                      # the child was not told about any lock folder
    # and the machine record does not name it either
    assert machine.machine_state(0.1)["gpu_lock_folder"] is None


@pytest.mark.parametrize("blank", ["", "  "])
def test_gpu_run_blank_lock_flag_is_a_usage_error_not_a_silent_unlocked_run(unlocked, tmp_path, blank):
    ran = tmp_path / "ran.txt"
    r = _run(["--lock", blank, "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"])
    assert r.returncode == 2 and not ran.exists() and "--lock needs a folder" in r.stderr


def test_pipeline_run_blank_gpu_lock_flag_is_a_usage_error(unlocked, tmp_path, capsys):
    proj = _gpu_proj(tmp_path)
    code, out, err = proj.run(capsys, "--gpu-lock", "  ")
    assert code == 2 and "--gpu-lock needs a folder" in err and proj.runs("s1") == 0


def test_machine_idle_with_a_malformed_lock_setting_is_exit_3_not_a_traceback(unlocked, tmp_path, capsys,
                                                                              fake_process_table):
    (tmp_path / "render-qa.toml").write_text("[paths]\ngpu_lock = 5\n", encoding="utf-8")
    config.load_file.cache_clear()
    rc = machine.main(["--interval", "0.1"])
    err = capsys.readouterr().err
    assert rc == 3, err
    assert "must be a path string" in err and "Traceback" not in err


def test_machine_record_survives_a_malformed_lock_setting(unlocked, tmp_path, fake_process_table):
    (tmp_path / "render-qa.toml").write_text("[paths]\ngpu_lock = 5\n", encoding="utf-8")
    config.load_file.cache_clear()
    m = machine.machine_state(0.1)
    assert "must be a path string" in m["gpu_lock_config_error"] and m["gpu_lock_folder"] is None
