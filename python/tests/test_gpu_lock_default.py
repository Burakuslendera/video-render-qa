"""The GPU lock is on by default and one machine means one folder: default folder, recorded source, split detection,
loud failures. CPU only: the lock is a folder, no GPU is touched."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from render_qa import gpu_lock as gl
from render_qa import lock_path
from render_qa.lock_path import LockSetupError

PY = sys.executable


def clean_env(tmp_path, **extra) -> dict:
    """Environment of a child process that configured nothing (the conftest's per-test user folders are kept)."""
    env = dict(os.environ)
    env.pop("RENDER_QA_GPU_LOCK", None)
    env.pop("STUDIO_GPU_LOCK_HELD", None)
    env["PYTHONUTF8"] = "1"          # stderr in UTF-8, so the user-profile path can be compared as text
    env.update(extra)
    return env


def default_lock() -> Path:
    return lock_path.default_lock_path()


def write_machine_config(folder: Path):
    f = lock_path.machine_config_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"gpu_lock": str(folder)}), encoding="utf-8")


# ---------------------------------------------------------------- nothing configured: the default folder is locked

def test_nothing_set_locks_the_default_folder(monkeypatch, capsys):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    with gl.gpu_lock("tester", wait_s=0.05) as lk:
        assert lk.path == default_lock() and lk.source == "default"
        assert default_lock().is_dir()
        owner = gl.read_lock_owner(default_lock())
        assert owner["lock_path"] == str(default_lock()) and owner["lock_source"] == "default"
    assert not default_lock().exists()
    assert "(source: default)" in capsys.readouterr().err


def test_second_holder_of_the_default_folder_waits(monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    with gl.gpu_lock("first", wait_s=0.05):
        with pytest.raises(SystemExit) as e:
            with gl.gpu_lock("second", wait_s=0.05, max_s=0.3):
                pass
        assert isinstance(e.value.code, str) and "not acquired" in e.value.code      # the timeout (75), not a setup error


@pytest.mark.parametrize("how", ["env", "machine-config", "arg"])
def test_owner_record_names_the_source(how, tmp_path, monkeypatch):
    target = tmp_path / "chosen" / "gpu"
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    kw = {}
    if how == "env":
        monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(target))
    elif how == "machine-config":
        write_machine_config(target)
    else:
        kw["lock"] = target
    with gl.gpu_lock("tester", wait_s=0.05, **kw) as lk:
        assert lk.source == how and lk.path == target
        rec = gl.read_lock_owner(target)
        assert rec["lock_source"] == how and rec["lock_path"] == str(target)


def test_machine_config_is_used_when_env_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    write_machine_config(tmp_path / "machine" / "gpu")
    with gl.gpu_lock("tester", wait_s=0.05) as lk:
        assert lk.path == tmp_path / "machine" / "gpu"
    assert not default_lock().exists()


def test_env_beats_machine_config(tmp_path, monkeypatch):
    write_machine_config(tmp_path / "machine" / "gpu")
    with gl.gpu_lock("tester", wait_s=0.05) as lk:      # conftest sets RENDER_QA_GPU_LOCK
        assert lk.source == "env" and lk.path == Path(os.environ["RENDER_QA_GPU_LOCK"])
    assert not (tmp_path / "machine").exists()


# ---------------------------------------------------------------- unmeasurable never passes

def test_unresolvable_machine_config_stops_instead_of_using_another_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    f = lock_path.machine_config_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{broken", encoding="utf-8")
    ran = tmp_path / "ran.txt"
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"],
                       capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 3 and "valid JSON" in r.stderr
    assert not ran.exists()                              # the command never ran unlocked
    assert not default_lock().exists()


def test_lock_folder_that_cannot_be_created_fails_loudly(tmp_path, monkeypatch):
    blocker = tmp_path / "a-file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(blocker / "sub" / "gpu"))
    with pytest.raises(LockSetupError) as e:
        with gl.gpu_lock("tester", wait_s=0.05, max_s=5):
            raise AssertionError("ran without a lock")
    assert e.value.code == 3 and "cannot create" in e.value.message


@pytest.mark.parametrize("exc", [OSError(28, "No space left on device"), PermissionError(13, "Access is denied")],
                         ids=["other-oserror", "permission-denied-after-retries"])
def test_mkdir_of_the_lock_folder_failing_is_exit_3_not_an_unlocked_run(tmp_path, monkeypatch, exc):
    """The parent exists and the lock folder itself cannot be made (disk full, ACL): never run unlocked, never loop."""
    target = tmp_path / "lk"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(target))
    real = os.mkdir

    def failing(path, *a, **k):
        if os.fspath(path) == str(target):
            raise exc
        return real(path, *a, **k)

    monkeypatch.setattr(gl.os, "mkdir", failing)
    with pytest.raises(LockSetupError) as e:
        with gl.gpu_lock("tester", wait_s=0.05, max_s=5):
            raise AssertionError("ran without a lock")
    assert e.value.code == 3 and "cannot create the GPU lock" in e.value.message


def test_gpu_run_exit_3_and_nothing_runs_when_the_folder_cannot_be_created(tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x", encoding="utf-8")
    ran = tmp_path / "ran.txt"
    env = clean_env(tmp_path, RENDER_QA_GPU_LOCK=str(blocker / "sub" / "gpu"))
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"],
                       capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    assert r.returncode == 3 and not ran.exists()


# ---------------------------------------------------------------- gpu-run

NL = chr(10)


def test_nested_gpu_run_on_the_same_explicit_folder_does_not_wait_for_its_parent(tmp_path):
    """The held-by-parent check must compare against the folder this process resolved (here: --lock), not the default."""
    target = tmp_path / "t" / "gpu"
    inner_code = NL.join([
        "import os, subprocess, sys",
        "env = dict(os.environ); env.pop('RENDER_QA_GPU_LOCK', None)",
        f"r = subprocess.run([sys.executable, '-m', 'render_qa.gpu_run', '--lock', {str(target)!r}, '--', sys.executable, '-c', 'pass'],",
        "                   env=env, capture_output=True, encoding='utf-8', errors='replace', timeout=60)",
        "sys.stderr.write(r.stderr); sys.exit(r.returncode)"])
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--lock", str(target), "--", PY, "-c", inner_code],
                       capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=90)
    assert r.returncode == 0, r.stderr
    assert "held by a parent process" in r.stderr, r.stderr


def test_gpu_run_with_nothing_set_locks_the_default_folder(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent(f"""
        import json, os
        d = {str(default_lock())!r}
        print(json.dumps(json.load(open(os.path.join(d, 'owner.json'), encoding='utf-8'))))
        """), encoding="utf-8")
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--", PY, str(probe)], capture_output=True, encoding="utf-8", errors="replace",
                       env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 0, r.stderr
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["lock_source"] == "default" and rec["lock_path"] == str(default_lock())
    assert "(source: default)" in r.stderr
    assert not default_lock().exists()


def test_gpu_run_lock_option_sets_the_arg_source(tmp_path):
    target = tmp_path / "optlock"
    probe = tmp_path / "probe.py"
    probe.write_text(f"import json,os;print(json.load(open(os.path.join({str(target)!r},'owner.json')))['lock_source'])",
                     encoding="utf-8")
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--lock", str(target), "--", PY, str(probe)],
                       capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "arg", r.stderr


def test_gpu_run_refuses_a_caller_that_resolved_another_folder(tmp_path):
    """Two implementations (studio Node, engine Python) that disagree must not both run."""
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--lock", str(tmp_path / "other"), "--lock-source", "default",
                        "--", PY, "-c", "print(1)"], capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 3 and "refusing to run" in r.stderr and r.stdout.strip() == ""


def test_gpu_run_accepts_a_caller_that_resolved_the_same_folder(tmp_path):
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--lock", str(default_lock()), "--lock-source", "default",
                        "--", PY, "-c", "print('ran')"], capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ran", r.stderr


# ---------------------------------------------------------------- split detection

def test_default_process_stops_when_a_lock_is_held_under_the_env_folder(tmp_path, monkeypatch):
    """The hard case: one process locks via RENDER_QA_GPU_LOCK, another starts with nothing set (-> default)."""
    envlock = tmp_path / "team" / "gpu"
    ran = tmp_path / "ran.txt"
    with gl.gpu_lock("holder", wait_s=0.05, lock=envlock, source="env"):
        r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", f"open({str(ran)!r}, 'w').write('x')"],
                           capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
        assert r.returncode == 76, r.stderr
        assert "lock split" in r.stderr
        assert str(envlock) in r.stderr, r.stderr
        assert "RENDER_QA_GPU_LOCK" in r.stderr
        assert not ran.exists()
        assert not default_lock().exists()                  # it did not take the default folder either
    # after the holder is gone the default process runs normally
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--", PY, "-c", "print('ok')"],
                       capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok"


def test_machine_config_process_also_stops_on_a_split(tmp_path, monkeypatch):
    other = tmp_path / "somewhere" / "gpu"
    write_machine_config(tmp_path / "cfg" / "gpu")
    with gl.gpu_lock("holder", wait_s=0.05, lock=other, source="env"):
        monkeypatch.delenv("RENDER_QA_GPU_LOCK")
        with pytest.raises(LockSetupError) as e:
            with gl.gpu_lock("late", wait_s=0.05):
                raise AssertionError("ran during a split")
    assert e.value.code == lock_path.RC_LOCK_SPLIT and str(other) in e.value.message


def test_explicit_folder_only_warns_about_a_split(tmp_path, capsys):
    """Tests and one-off runs choose their own folder on purpose: a warning, not a stop."""
    with gl.gpu_lock("holder", wait_s=0.05, lock=tmp_path / "one", source="env"):
        with gl.gpu_lock("second", wait_s=0.05, lock=tmp_path / "two", source="env"):
            pass
    assert "lock split" in capsys.readouterr().err


def test_same_folder_is_not_a_split(tmp_path, capsys):
    with gl.gpu_lock("holder", wait_s=0.05, lock=tmp_path / "one", source="env"):
        with pytest.raises(SystemExit) as e:
            with gl.gpu_lock("second", wait_s=0.05, max_s=0.2, lock=tmp_path / "one", source="env"):
                pass
        assert isinstance(e.value.code, str)             # plain waiting / timeout
    assert "lock split" not in capsys.readouterr().err


def test_dead_holders_leave_no_false_split(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    reg = gl.registry_dir()
    reg.mkdir(parents=True)
    (reg / "dead.json").write_text(json.dumps({"lock_path": str(tmp_path / "gone"), "pid": 2 ** 22 - 5,
                                               "create_time": 1.0, "owner": "x"}), encoding="utf-8")
    with gl.gpu_lock("tester", wait_s=0.05) as lk:       # no LockSetupError
        assert lk.source == "default"
    assert not (reg / "dead.json").exists()             # and the stale record is cleaned up


def test_registry_record_exists_while_held_and_is_removed_after(tmp_path):
    with gl.gpu_lock("holder", wait_s=0.05, lock=tmp_path / "one", source="env") as lk:
        files = list(gl.registry_dir().glob("*.json"))
        assert [f.stem for f in files] == [lk.token]
        rec = json.loads(files[0].read_text(encoding="utf-8"))
        assert rec["lock_path"] == str(tmp_path / "one") and rec["lock_source"] == "env" and rec["pid"] == os.getpid()
    assert list(gl.registry_dir().glob("*.json")) == []


def test_machine_idle_reports_the_path_source_and_a_split(tmp_path, monkeypatch):
    from render_qa import machine
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    d = machine.machine_state(0.1)
    assert d["gpu_lock_source"] == "default" and d["gpu_lock_path"] == str(default_lock())
    with gl.gpu_lock("holder", wait_s=0.05, lock=tmp_path / "team", source="env"):
        d = machine.machine_state(0.1)
        assert any("GPU lock split" in b for b in d["blockers"])
    write_machine_config(tmp_path / "x")
    f = lock_path.machine_config_path()
    f.write_text("{bad", encoding="utf-8")
    d = machine.machine_state(0.1)
    assert d["gpu_lock_path"] is None and any("cannot be resolved" in b for b in d["blockers"])


def test_a_live_ancestor_on_another_folder_is_a_split(tmp_path, monkeypatch):
    """HELD names a lock held by a live ancestor, but this process resolved another folder: stop."""
    held = tmp_path / "parent" / "gpu"
    with gl.gpu_lock("parent [abc]", wait_s=0.05, lock=held, source="env"):
        monkeypatch.setenv("STUDIO_GPU_LOCK_HELD", f"{held}|abc")
        monkeypatch.setattr(gl, "held_by_ancestor", lambda lock=None, **k: True)     # this test process is the "ancestor"
        with pytest.raises(LockSetupError) as e:
            with gl.gpu_lock("child", wait_s=0.05, lock=tmp_path / "other", source="env"):
                raise AssertionError("ran under another folder than its parent's")
    assert e.value.code == lock_path.RC_LOCK_SPLIT


def test_a_stale_held_variable_is_not_a_split(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_GPU_LOCK_HELD", f"{tmp_path / 'nowhere'}|abc")
    with gl.gpu_lock("tester", wait_s=0.05):
        pass


# ---------------------------------------------------------------- the other tools (blender-run: tests/test_blender_run.py)

def test_sampler_locks_by_default_and_opt_out_is_loud(tmp_path):
    def run(out, *extra):
        r = subprocess.run([PY, "-m", "render_qa.resource_sampler", "--no-machine", "--no-gpu", "--output-dir", str(out),
                            *extra, "--", PY, "-c", "print(1)"], capture_output=True, encoding="utf-8", errors="replace", env=clean_env(tmp_path),
                           timeout=180)
        return r, json.loads((out / "measurement.json").read_text(encoding="utf-8"))["data"]    # rc is 1: no frames in the output
    r, d = run(tmp_path / "o1")
    assert "(source: default)" in r.stderr
    assert d["gpu_lock"] == {"path": str(default_lock()), "source": "default", "inherited": False}
    r, d = run(tmp_path / "o2", "--no-gpu-lock")
    assert "WITHOUT the GPU lock" in r.stderr and "(source:" not in r.stderr and d["gpu_lock"] is None


def test_sampler_under_a_parent_that_holds_the_lock_does_not_wait_for_it(tmp_path):
    """With the lock on by default the sampler must honour a parent (gpu-run, pipeline-run) that already holds it."""
    target = tmp_path / "parent" / "gpu"
    out = tmp_path / "out"
    inner = [PY, "-m", "render_qa.resource_sampler", "--no-machine", "--no-gpu", "--output-dir", str(out), "--",
             PY, "-c", "print(1)"]
    r = subprocess.run([PY, "-m", "render_qa.gpu_run", "--lock", str(target), "--", *inner], capture_output=True,
                       encoding="utf-8", errors="replace", env=clean_env(tmp_path), timeout=90)
    data = json.loads((out / "measurement.json").read_text(encoding="utf-8"))["data"]
    assert data["gpu_lock"]["inherited"] is True and data["gpu_lock"]["path"] == str(target), r.stderr
    assert not target.exists()
