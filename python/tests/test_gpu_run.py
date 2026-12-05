"""gpu-run: commands run under the GPU lock, exit codes, release."""
import json
import os
import sys
import time

import pytest

from render_qa import gpu_lock as gl
from render_qa.gpu_run import main, split_commands

PY = sys.executable


PROBE = r"""import json, os, sys
lock = os.environ["RENDER_QA_GPU_LOCK"]
with open(os.path.join(lock, "owner.json"), encoding="utf-8") as f:
    o = json.load(f)
with open(sys.argv[1], "a", encoding="utf-8") as f:
    f.write(json.dumps({"owner": o["owner"], "tree": len(o["tree"])}) + "\n")
"""


def probe(out):
    """A child that records whether the lock is held (and by whom) while it runs."""
    script = out.parent / "probe.py"
    script.write_text(PROBE, encoding="utf-8")
    return [PY, str(script), str(out)]


def test_runs_all_commands_under_the_lock(tmp_path):
    out = tmp_path / "seen.jsonl"
    rc = main(["--owner", "test job", "--", *probe(out), "--next--", *probe(out)])
    assert rc == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 2 and all(r["owner"].startswith("test job [") for r in rows)  # the nonce of the nesting contract is appended
    assert not gl.gpu_lock_dir().exists()


def test_exit_code_and_stop_on_error(tmp_path):
    out = tmp_path / "seen.jsonl"
    fail = [PY, "-c", "import sys; sys.exit(3)"]
    assert main(["--", *fail, "--next--", *probe(out)]) == 3
    assert out.exists()                       # later commands still run by default
    out.unlink()
    assert main(["--stop-on-error", "--", *fail, "--next--", *probe(out)]) == 3
    assert not out.exists()
    assert not gl.gpu_lock_dir().exists()


def test_missing_command(tmp_path):
    out = tmp_path / "seen.jsonl"
    missing = [str(tmp_path / "no-such-program.exe")]
    assert main(["--", *missing, "--next--", *probe(out)]) == 127
    assert out.exists()
    out.unlink()
    assert main(["--stop-on-error", "--", *missing, "--next--", *probe(out)]) == 127
    assert not out.exists()
    assert not gl.gpu_lock_dir().exists()


def test_stderr_is_not_merged_into_stdout(tmp_path, capfd):
    code = "import sys; print('to-out'); print('to-err', file=sys.stderr)"
    assert main(["--", PY, "-c", code]) == 0
    cap = capfd.readouterr()
    assert "to-out" in cap.out and "to-err" not in cap.out
    assert "to-err" in cap.err


def test_lock_timeout(tmp_path):
    lock = gl.gpu_lock_dir()
    with gl.gpu_lock("someone else", lock=lock):
        assert main(["--wait", "0.05", "--max-wait", "0.2", "--", PY, "-c", "pass"]) == 75
    assert not lock.exists()


def test_usage_and_help(capsys):
    assert main(["--owner", "x"]) == 2
    assert main(["--", "a", "--next--"]) == 2
    assert main(["--bogus", "--", PY, "-c", "pass"]) == 2
    assert main(["--help"]) == 0
    assert "--stop-on-error" in capsys.readouterr().out
    with pytest.raises(ValueError):
        split_commands(["a", "--next--"])
    assert split_commands(["a", "b", "--next--", "c"]) == [["a", "b"], ["c"]]


# --- job marker (RENDER_QA_JOB) and the end of a detached grandchild ---------------------------------------

JOB_ENV = "RENDER_QA_JOB"

MARK_PROBE = r"""import os, sys
with open(sys.argv[1], "a", encoding="utf-8") as f:
    f.write(os.environ.get("RENDER_QA_JOB", "<unset>") + "\n")
"""


def mark_probe(tmp_path, out):
    script = tmp_path / "mark_probe.py"
    script.write_text(MARK_PROBE, encoding="utf-8")
    return [PY, str(script), str(out)]


def test_job_marker_is_set_per_run_and_restored(tmp_path, monkeypatch):
    monkeypatch.delenv(JOB_ENV, raising=False)
    out = tmp_path / "marks.txt"
    assert main(["--", *mark_probe(tmp_path, out)]) == 0                 # no lock set: the marker is still there
    assert main(["--", *mark_probe(tmp_path, out), "--next--", *mark_probe(tmp_path, out)]) == 0
    a, b, c = out.read_text().split()
    assert len(a) == 12 and int(a, 16) >= 0
    assert b == c and a != b                                             # one id per gpu-run, new for each run
    assert JOB_ENV not in os.environ                       # nothing leaks into the caller


def test_job_marker_given_from_outside_is_replaced_then_restored(tmp_path, monkeypatch):
    monkeypatch.setenv(JOB_ENV, "by-hand")
    out = tmp_path / "marks.txt"
    assert main(["--", *mark_probe(tmp_path, out)]) == 0
    assert out.read_text().strip() != "by-hand"
    assert os.environ[JOB_ENV] == "by-hand"


GRANDCHILD = r"""import os, sys, time
open(sys.argv[1], "w", encoding="utf-8").write(os.environ.get("RENDER_QA_JOB", "<unset>"))
time.sleep(120)
"""

SPAWNER = r"""import os, subprocess, sys, time
grand_py, mark_file, pid_file = sys.argv[1:4]
flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP   # leaves the console and the group
g = subprocess.Popen([sys.executable, grand_py, mark_file], creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import psutil
open(pid_file, "w", encoding="utf-8").write(f"{g.pid} {psutil.Process(g.pid).create_time()!r}")   # identity, not only the pid
for _ in range(100):                      # leave only when the grandchild has really started
    if os.path.exists(mark_file) and os.path.getsize(mark_file) > 0:
        break
    time.sleep(0.1)
"""


def _alive(ident):
    """True only while the process with this pid AND this creation time runs: a reused pid is another process."""
    import psutil
    pid, created = ident
    try:
        return psutil.Process(pid).create_time() == created
    except psutil.Error:
        return False


def _kill(ident):
    """End the process only when it is still the one we started (never an unrelated process with a reused pid)."""
    import psutil
    if _alive(ident):
        try:
            psutil.Process(ident[0]).kill()
        except psutil.Error:
            pass


WIN_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="the kill-on-close job object exists only on Windows; "
                              "elsewhere gpu-run ends only the descendants still linked to the command")


def _run_spawner(tmp_path, extra):
    (tmp_path / "grand.py").write_text(GRANDCHILD, encoding="utf-8")
    (tmp_path / "spawner.py").write_text(SPAWNER, encoding="utf-8")
    mark_file, pid_file = tmp_path / "grand_mark.txt", tmp_path / "grand.pid"
    rc = main([*extra, "--", PY, str(tmp_path / "spawner.py"), str(tmp_path / "grand.py"), str(mark_file),
               str(pid_file)])
    pid, created = pid_file.read_text().split()
    return rc, (int(pid), float(created)), mark_file.read_text()


def _gone(ident, wait_s=5.0):
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if not _alive(ident):
            return True
        time.sleep(0.1)
    return not _alive(ident)


@WIN_ONLY
def test_detached_grandchild_is_gone_after_gpu_run_exits_and_saw_the_marker(tmp_path, monkeypatch):
    monkeypatch.delenv(JOB_ENV, raising=False)
    rc, ident, seen = _run_spawner(tmp_path, [])
    try:
        assert rc == 0
        assert seen not in ("", "<unset>")                  # the detached grandchild inherited the marker
        assert _gone(ident), "the detached grandchild outlived gpu-run"
    finally:
        _kill(ident)                                         # never leave it behind; never touch another process


@WIN_ONLY
def test_negative_control_without_the_job_a_detached_orphan_survives(tmp_path, monkeypatch):
    """Shows the test above can fail: with --no-job nothing links the orphaned grandchild to the command."""
    monkeypatch.delenv(JOB_ENV, raising=False)
    rc, ident, seen = _run_spawner(tmp_path, ["--no-job"])
    try:
        assert rc == 0 and seen not in ("", "<unset>")      # the marker is set with or without the job
        assert _alive(ident), "expected the orphan to survive without the job"
    finally:
        _kill(ident)
