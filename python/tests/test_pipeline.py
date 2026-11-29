"""pipeline-run: cache, --resume, FAIL propagation, GPU lock, result table (dummy stages only, no real GPU)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import pytest

from pipeline_helpers import PY, Proj
from render_qa import gates
from render_qa import gpu_lock as gl


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


# ---------------------------------------------------------------- 1. cache

def test_second_run_is_all_cache_and_runs_nothing(proj, capsys):
    proj.write(proj.chain(3))
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS", "s3": "PASS"}
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]
    first = proj.out("s3.txt").read_text()
    assert first == "alpha[s1][s2][s3]"
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "CACHE", "s2": "CACHE", "s3": "CACHE"}
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]      # nothing ran again
    assert proj.out("s3.txt").read_text() == first
    assert proj.table()["label"] == "final"


def test_changed_input_reruns_the_stage_and_everything_after_it(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    (proj.root / "data" / "a.txt").write_text("beta", encoding="utf-8")
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS", "s3": "PASS"}
    assert proj.out("s3.txt").read_text() == "beta[s1][s2][s3]"
    assert proj.table()["label"] == "preliminary"          # data/a.txt is modified and not committed


def test_edited_output_on_disk_is_not_trusted(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    proj.out("s2.txt").write_text("tampered", encoding="utf-8")
    assert proj.run(capsys)[0] == 0
    st = proj.statuses()
    # s2 is rebuilt from its cached input; it produces the same bytes as before, so s3's input is unchanged
    # and s3 is still a cache hit (the key is made of content hashes, not of "something upstream ran")
    assert st == {"s1": "CACHE", "s2": "PASS", "s3": "CACHE"}
    assert proj.out("s2.txt").read_text() == "alpha[s1][s2]"


def test_missing_output_file_reruns_the_stage(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    proj.out("s1.txt").unlink()
    assert proj.run(capsys)[0] == 0
    assert proj.statuses()["s1"] == "PASS" and proj.runs("s1") == 2


def test_no_cache_runs_everything(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys, "--no-cache")[0] == 0
    assert [proj.runs(s) for s in ("s1", "s2")] == [2, 2]


def test_second_run_is_much_faster_than_the_first(proj, capsys):
    proj.write(proj.chain(3))
    t0 = time.monotonic()
    assert proj.run(capsys)[0] == 0
    first = time.monotonic() - t0
    t0 = time.monotonic()
    assert proj.run(capsys)[0] == 0
    second = time.monotonic() - t0
    assert second < first        # a weak bound on purpose; the measured ratio is reported in the PR


# ---------------------------------------------------------------- 2. resume

def _start(proj, *args):
    return subprocess.Popen([sys.executable, "-m", "render_qa.pipeline", str(proj.manifest_path), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


def _wait_for(pred, what, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_killed_run_resumes_with_only_the_remaining_stages(proj, capsys):
    proj.write(proj.chain(3, hold_at=2))
    proj.hold.write_text("x")
    p = _start(proj)
    try:
        _wait_for(lambda: proj.runs("s2") == 1, "stage s2 to start")
        assert proj.runs("s1") == 1
        p.kill()
        p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    proj.hold.unlink()
    state = json.loads((proj.root / ".pipeline" / "state.json").read_text())
    assert state["stages"]["s1"]["status"] == "PASS" and state["stages"]["s2"]["status"] == "RUNNING"
    assert not proj.out("s2.txt").exists() and not proj.out("s3.txt").exists()
    code, out, err = proj.run(capsys, "--resume")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "CACHE", "s2": "PASS", "s3": "PASS"}
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 2, 1]       # s1 not repeated, s2 once more, s3 once
    assert proj.out("s3.txt").read_text() == "alpha[s1][s2][s3]"


def test_resume_trusts_recorded_results_but_a_plain_run_rechecks_the_key(proj, capsys):
    proj.write(proj.chain(3, pipeline_extra='env_allow = ["VARIANT"]'))
    assert proj.run(capsys)[0] == 0
    import os
    os.environ["VARIANT"] = "v2"
    try:
        code, out, err = proj.run(capsys, "--resume")
        assert code == 0, out + err
        assert proj.statuses() == {"s1": "CACHE", "s2": "CACHE", "s3": "CACHE"}   # resumed, key not recomputed
        assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]
        code, out, err = proj.run(capsys)                                          # plain run notices the variable
        assert code == 0, out + err
        assert proj.statuses() == {"s1": "PASS", "s2": "PASS", "s3": "PASS"}
    finally:
        del os.environ["VARIANT"]


def test_resume_does_not_trust_a_changed_input(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    (proj.root / "data" / "a.txt").write_text("gamma", encoding="utf-8")
    assert proj.run(capsys, "--resume")[0] == 0
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS", "s3": "PASS"}
    assert proj.out("s3.txt").read_text() == "gamma[s1][s2][s3]"


def test_resume_without_any_state_starts_at_the_first_stage(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys, "--resume")[0] == 0
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"}


def test_from_and_only(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    code, out, err = proj.run(capsys, "--from", "s2")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "SKIP", "s2": "CACHE", "s3": "CACHE"}
    assert proj.table()["label"] == "partial"
    code, out, err = proj.run(capsys, "--only", "s3")
    assert code == 0 and proj.statuses() == {"s1": "SKIP", "s2": "SKIP", "s3": "CACHE"}
    # a stage whose upstream has no good result is refused, not run on stale files
    state = proj.root / ".pipeline" / "state.json"
    d = json.loads(state.read_text())
    d["stages"]["s2"]["status"] = "RUNNING"
    state.write_text(json.dumps(d))
    code, out, err = proj.run(capsys, "--only", "s3")
    assert code == 2 and "no good result" in err and "Traceback" not in err


def test_flags_that_cannot_be_combined_are_a_usage_error(proj, capsys):
    proj.write(proj.chain(2))
    for flags in (["--resume", "--no-cache"], ["--resume", "--only", "s1"], ["--only", "s1", "--from", "s2"],
                  ["--only", "nope"], ["--from", "nope"], ["--lock-wait", "-1"]):
        code, out, err = proj.run(capsys, *flags)
        assert code == 2 and "Traceback" not in err, flags


def test_dry_run_changes_nothing(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    state_before = (proj.root / ".pipeline" / "state.json").read_text()
    code, out, err = proj.run(capsys, "--dry-run")
    assert code == 0 and out.count("WOULD-CACHE") == 3
    (proj.root / "data" / "a.txt").write_text("delta", encoding="utf-8")
    code, out, err = proj.run(capsys, "--dry-run")
    assert code == 0 and out.count("WOULD-RUN") == 3                  # the first stage changed, so every later one
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]
    assert (proj.root / ".pipeline" / "state.json").read_text() == state_before


# ---------------------------------------------------------------- 3. FAIL propagation

def test_fail_stops_every_later_stage_and_the_exit_code_is_1(proj, capsys):
    proj.write(proj.chain(3, fail_at=2))
    code, out, err = proj.run(capsys)
    assert code == 1
    assert proj.statuses() == {"s1": "PASS", "s2": "FAIL", "s3": "BLOCKED"}
    assert proj.runs("s3") == 0
    assert not proj.out("s2.txt").exists() and not proj.out("s3.txt").exists()
    t = proj.table()
    assert t["overall"] == "FAIL" and t["label"] == "failed" and t["exit_code"] == 1
    assert "FAIL" in out and "BLOCKED" in out
    doc = gates.read(proj.root / ".pipeline" / "gate-result.json")
    assert gates.overall(doc) == "FAIL"
    # fixing the stage runs it again; the stage before it stays cached
    proj.write(proj.chain(3))
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "CACHE", "s2": "PASS", "s3": "PASS"}


def test_a_failed_stage_removes_the_outputs_of_its_older_good_run(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    assert proj.out("s2.txt").exists()
    (proj.root / "data" / "a.txt").write_text("changed", encoding="utf-8")
    proj.write(proj.chain(2, fail_at=2))
    assert proj.run(capsys)[0] == 1
    assert not proj.out("s2.txt").exists()                # an old output must not look like a current one


def test_gate_fail_with_exit_code_0_is_fail_and_gate_notm_is_not_a_pass(proj, capsys):
    text = proj.chain(2, gate_at=1)
    proj.write(text.replace('"--gate-status", "PASS"', '"--gate-status", "FAIL"'))
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "FAIL", "s2": "BLOCKED"}
    row = proj.table()["stages"][0]
    assert row["gates"]["worst"][0].startswith("X01 FAIL")
    assert (proj.root / ".pipeline" / "stages" / "s1" / "gate.json").exists()    # kept for the reader
    proj.write(text.replace('"--gate-status", "PASS"', '"--gate-status", "NOTM"'))
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
    proj.write(text.replace('"--gate-status", "PASS"', '"--gate-status", "WARN"'))
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.statuses() == {"s1": "WARN", "s2": "PASS"}     # WARN keeps going
    assert proj.table()["stages"][0]["gates"]["overall"] == "WARN"
    assert proj.table()["label"] == "preliminary"                              # a warning is not final


def test_declared_gate_file_that_is_not_written_is_notm(proj, capsys):
    text = proj.chain(2, gate_at=1, stage_extra={1: "atomic = false"}).replace('"--gate", "{out:g}", ', "")
    proj.write(text)
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}


def test_tool_error_exit_codes_and_missing_program_are_notm_never_pass(proj, capsys):
    text = proj.chain(2).replace('"--text", "[s1]"', '"--text", "[s1]", "--exit", "3"')
    proj.write(text)
    assert proj.run(capsys)[0] == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
    proj.write("[pipeline]\nrepo = \".\"\n" + proj.stage("only", count=False, prog=["no-such-program-xyz"]))
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"only": "NOTM"} and "Traceback" not in err


def test_output_not_written_is_notm(proj, capsys):
    text = proj.chain(2).replace('"--text", "[s1]"', '"--text", "[s1]", "--no-output"')
    proj.write(text)
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
    assert "declared output not written" in out


def test_stage_timeout_ends_the_process_tree(proj, capsys):
    proj.hold.write_text("x")
    text = proj.chain(2, hold_at=1, stage_extra={1: "timeout_s = 1.0"})
    proj.write(text)
    t0 = time.monotonic()
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
    assert "timed out" in out and time.monotonic() - t0 < 30
    assert not proj.out("s1.txt").exists()


# ---------------------------------------------------------------- 4. GPU lock

def _gpu_chain(proj, **kw):
    return proj.chain(2, stage_extra={1: 'lock = "gpu"'}, **kw)


def test_gpu_stage_runs_under_the_engine_lock_and_releases_it(proj, capsys):
    proj.write(_gpu_chain(proj))
    lock = gl.gpu_lock_dir()
    assert proj.run(capsys)[0] == 0
    assert not lock.exists()
    # a cache hit does not take the lock at all
    holder_started = threading.Event()
    release = threading.Event()

    def hold():
        with gl.gpu_lock("someone else", wait_s=0.05):
            holder_started.set()
            release.wait(30)
    t = threading.Thread(target=hold)
    t.start()
    try:
        assert holder_started.wait(30)
        t0 = time.monotonic()
        code, out, err = proj.run(capsys, "--lock-wait", "0.1", "--lock-max-wait", "20")
        assert code == 0 and proj.statuses()["s1"] == "CACHE"
        assert time.monotonic() - t0 < 15
    finally:
        release.set()
        t.join(30)


def test_second_run_waits_while_the_lock_is_held_then_runs(proj, capsys):
    proj.write(_gpu_chain(proj))
    holder_started, released_at = threading.Event(), []

    def hold():
        with gl.gpu_lock("someone else", wait_s=0.05):
            holder_started.set()
            time.sleep(2.0)
            released_at.append(time.time())
    t = threading.Thread(target=hold)
    t.start()
    assert holder_started.wait(30)
    try:
        code, out, err = proj.run(capsys, "--lock-wait", "0.1", "--lock-max-wait", "60")
    finally:
        t.join(30)
    assert code == 0, out + err
    assert "[lock] busy" in err
    started = float((proj.side / "s1.count").read_text().split()[0])
    assert started >= released_at[0] - 0.05                  # the stage began only after the holder let go
    assert not gl.gpu_lock_dir().exists()


def test_lock_wait_timeout_is_a_clean_notm_and_leaves_the_holders_lock_alone(proj, capsys):
    proj.write(_gpu_chain(proj))
    holder_started, release = threading.Event(), threading.Event()

    def hold():
        with gl.gpu_lock("someone else", wait_s=0.05):
            holder_started.set()
            release.wait(30)
    t = threading.Thread(target=hold)
    t.start()
    assert holder_started.wait(30)
    try:
        t0 = time.monotonic()
        code, out, err = proj.run(capsys, "--lock-wait", "0.1", "--lock-max-wait", "0.8")
        elapsed = time.monotonic() - t0
        assert code == 1 and proj.statuses() == {"s1": "NOTM", "s2": "BLOCKED"}
        assert "GPU lock not acquired" in out and "Traceback" not in err
        assert elapsed < 20 and proj.runs("s1") == 0
        assert gl.gpu_lock_dir().is_dir()                    # still the holder's
    finally:
        release.set()
        t.join(30)
    assert not gl.gpu_lock_dir().exists()


def test_lock_is_released_after_a_failing_gpu_stage(proj, capsys):
    proj.write(_gpu_chain(proj, fail_at=1))
    assert proj.run(capsys)[0] == 1
    assert not gl.gpu_lock_dir().exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_releases_the_lock_and_ends_the_stage(proj):
    proj.write(_gpu_chain(proj, hold_at=1))
    proj.hold.write_text("x")
    p = _start(proj)
    _wait_for(lambda: proj.runs("s1") == 1 and gl.gpu_lock_dir().exists(), "the stage to start under the lock")
    p.terminate()
    p.communicate(timeout=30)
    assert not gl.gpu_lock_dir().exists()
    assert not list(proj.out("").glob("*.partial*"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Ctrl+Break")
def test_ctrl_break_releases_the_lock_and_removes_partial_outputs(proj):
    import os
    import signal
    proj.write(_gpu_chain(proj, hold_at=1))
    proj.hold.write_text("x")
    p = _start(proj)
    _wait_for(lambda: proj.runs("s1") == 1 and gl.gpu_lock_dir().exists(), "the stage to start under the lock")
    try:
        os.kill(p.pid, signal.CTRL_BREAK_EVENT)
    except OSError as e:
        p.kill()
        pytest.skip(f"Ctrl+Break cannot be delivered here: {e}")
    try:
        p.communicate(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode not in (0, None)
    assert not gl.gpu_lock_dir().exists()
    assert not list(proj.out("").glob("*.partial*"))
    assert not proj.out("s1.txt").exists()
    t = proj.table()
    assert t["interrupted"] is True and t["overall"] != "PASS"


def _start(proj, *args):
    return subprocess.Popen([PY, "-m", "render_qa.pipeline", str(proj.manifest_path), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


def _wait_for(pred, what, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


# ---------------------------------------------------------------- 5. result table and label

def test_table_files_json_and_exit_code(proj, capsys):
    proj.write(proj.chain(2, gate_at=2))
    code, out, err = proj.run(capsys)
    assert code == 0
    assert out.startswith("# pipeline-run: dummy") and "| s1 | PASS |" in out.replace("  ", " ")
    root = proj.root / ".pipeline"
    t = json.loads((root / "table.json").read_text())
    assert t["schema"] == "pipeline-table/1" and t["label"] == "final" and t["exit_code"] == 0
    assert t["stages"][1]["gates"]["lessons"] == "R1"
    assert (root / "table.md").read_text() == out
    assert gates.exit_code(gates.read(root / "gate-result.json")) == 0
    code, jout, err = proj.run(capsys, "--format", "json")
    assert json.loads(jout)["stages"][0]["status"] == "CACHE"


def test_dirty_tree_is_preliminary_clean_tree_is_final(proj, capsys):
    proj.write(proj.chain(2))
    (proj.root / "note.txt").write_text("edited, not committed", encoding="utf-8")
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.table()["label"] == "preliminary"
    assert "[preliminary]" in out and "uncommitted" in proj.table()["label_reasons"][0]
    from pipeline_helpers import git
    git(proj.root, "commit", "-q", "-am", "note")
    code, out, err = proj.run(capsys)
    assert code == 0 and proj.statuses() == {"s1": "PASS", "s2": "PASS"}      # the commit changed the key
    assert proj.table()["label"] == "final"


def test_a_second_pipeline_run_in_the_same_work_directory_is_refused(proj, capsys):
    proj.write(proj.chain(2, hold_at=1))
    proj.hold.write_text("x")
    p = _start(proj)
    try:
        _wait_for(lambda: proj.runs("s1") == 1, "the first run to start")
        code, out, err = proj.run(capsys)
        assert code == 3 and "another pipeline-run is active" in err
    finally:
        p.kill()
        p.communicate(timeout=30)
