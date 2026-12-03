"""resource-sampler with harmless child processes (python one-liners); no render, no GPU sampling."""
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from conftest import read_envelope
from render_qa import common, gpu_lock, resource_sampler

BLENDER_4 = "Saved: '/tmp/frames/0001.png'"
BLENDER_53 = "00:19.7 render | Saved: '/tmp/frames/0001.png'"


def test_blender_profile_matches_old_and_53_log_lines():
    rx = re.compile(resource_sampler.PROFILES["blender"]["frame_regex"])
    assert rx.search(BLENDER_4)
    assert rx.search("  Saved: 'x.png'")
    assert rx.search(BLENDER_53)
    assert rx.search("01:02.3 render | Saved: \"x.png\"")
    assert not rx.search("00:19.7 render | Saving: 'x.png'")
    assert not rx.search("Fra:1 Mem:12M | Rendering 1 / 64 samples")
    assert not rx.search("note: file not Saved: elsewhere")  # mid-line text is not a frame event


def test_output_reader_counts_53_lines_with_carriage_returns(tmp_path):
    lines = [b"Blender 5.3\n", b"00:01.0 render | Fra:1 Rendering\r", (BLENDER_53 + "\n").encode(),
             b"00:02.0 render | Fra:2\r", b"00:03.1 render | Saved: '/tmp/frames/0002.png'\n"]
    r = resource_sampler.OutputReader(io.BytesIO(b"".join(lines)), tmp_path / "log.txt", time.perf_counter(),
                                      resource_sampler.PROFILES["blender"]["frame_regex"], None, False)
    r.run()
    assert r.matches == 2 and r.first is not None and r.last >= r.first
    assert "Saved:" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def _child(code: str) -> list[str]:
    return [sys.executable, "-c", code]


BLENDER_CHILD = ("import time\n"
                 "print('Blender 5.3', flush=True)\n"
                 "time.sleep(0.4)\n"
                 "for i in range(1, 6):\n"
                 "    print(f'00:{i:02d}.0 render | Fra:{i} Rendering', flush=True)\n"
                 "    time.sleep(0.1)\n"
                 "    print(f\"00:{i:02d}.5 render | Saved: '/tmp/frames/{i:04d}.png'\", flush=True)\n"
                 "time.sleep(0.3)\n")


def test_sampler_phases_with_blender_53_output(tmp_path, quiet_machine):
    out = tmp_path / "m"
    rc = resource_sampler.main(["-d", str(out), "--profile", "blender", "--interval", "0.1", "--no-gpu",
                                "--chart", "--", *_child(BLENDER_CHILD)])
    z = read_envelope(out / "measurement.json")
    d = z["data"]
    assert rc == 0 and z["result"] == "PASS", z["summary"]
    assert d["frame_count"] == 5
    assert d["phase_source"].startswith("log regex (5 matches)")
    assert d["startup_s"] >= 0.3 and d["render_s"] > 0.3 and d["shutdown_s"] >= 0.2
    assert d["sample_count"] >= 5 and d["peak_ws_mb"] > 0
    assert (out / "samples.csv").read_text(encoding="utf-8").startswith("t_s,ws_mb,private_mb,processes")
    assert (out / "memory.png").is_file()


def test_frame_regex_workaround_still_works(tmp_path):
    out = tmp_path / "m"
    resource_sampler.main(["-d", str(out), "--frame-regex", "Saved: ", "--interval", "0.1", "--no-gpu",
                           "--no-machine", "--allow-busy", "--", *_child(BLENDER_CHILD)])
    assert read_envelope(out / "measurement.json")["data"]["frame_count"] == 5


def test_lock_released_when_measured_process_is_killed(tmp_path):
    lock = common.gpu_lock_dir()
    out = tmp_path / "m"
    held = []

    def killer():
        deadline = time.time() + 20
        while time.time() < deadline:
            for p in psutil.process_iter(["pid", "cmdline"]):
                try:
                    if "sampler-victim-marker" in " ".join(p.info["cmdline"] or []):
                        held.append(lock.is_dir())
                        p.kill()
                        return
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            time.sleep(0.1)

    th = threading.Thread(target=killer)
    th.start()
    rc = resource_sampler.main(["-d", str(out), "--gpu-lock", "--interval", "0.1", "--no-gpu", "--no-machine", "--allow-busy",
                                "--leftover-wait", "1", "--",
                                *_child("import time  # sampler-victim-marker\ntime.sleep(60)")])
    th.join()
    assert held == [True]  # the lock was held while the child ran
    assert rc == 1 and read_envelope(out / "measurement.json")["data"]["exit_code"] != 0
    assert not lock.exists()


def _start_sampler(tmp_path, lock, child_code, extra=(), **popen):
    env = dict(os.environ, RENDER_QA_GPU_LOCK=str(lock), PYTHONUTF8="1")
    p = subprocess.Popen([sys.executable, "-m", "render_qa.resource_sampler", "-d", str(tmp_path / "m"),
                          "--gpu-lock", "--no-gpu", "--no-machine", "--allow-busy", *extra, "--", sys.executable, "-c", child_code],
                         env=env, cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **popen)
    deadline = time.time() + 30
    while time.time() < deadline:
        owner = common.read_lock_owner(lock)
        if isinstance(owner, dict) and owner.get("tree"):
            return p, owner
        if p.poll() is not None:
            break
        time.sleep(0.05)
    p.kill()
    raise AssertionError("sampler did not take the lock and record its process tree")


def test_hard_killed_sampler_lock_is_reclaimed_only_after_its_tree_is_gone(tmp_path):
    """The sampler is killed hard (TerminateProcess / SIGKILL: no finally runs). The lock must not be handed
    out while the render it started still runs. On Windows the kill-on-close job ends that render with the
    sampler; on POSIX the render keeps the lock held until it exits."""
    lock = common.gpu_lock_dir()
    sampler, owner = _start_sampler(tmp_path, lock, "import time; time.sleep(60)")
    try:
        holder = psutil.Process(owner["pid"])  # on Windows a venv python.exe is a launcher; this is the real one
        tree_pids = [r["pid"] for r in owner["tree"]]
        orphans = [psutil.Process(q) for q in tree_pids if psutil.pid_exists(q)]
        assert orphans
        holder.kill()
        holder.wait(10)
        sampler.wait(10)
    finally:
        if sampler.poll() is None:
            sampler.kill()
    assert lock.is_dir()  # nothing released it
    try:
        if sys.platform == "win32":
            gone, alive = psutil.wait_procs(orphans, timeout=10)
            assert not alive, f"render left running after the sampler was killed: {alive}"
        else:
            stale, why = common.lock_is_stale(lock)
            assert not stale and "pid" in why  # the orphaned render still holds the lock
            for q in orphans:
                q.kill()
            psutil.wait_procs(orphans, timeout=10)
    finally:
        for q in orphans:
            try:
                q.kill()
            except psutil.NoSuchProcess:
                pass
    stale, why = common.lock_is_stale(lock)
    assert stale, why
    t0 = time.time()
    with common.gpu_lock("next job", wait_s=30, max_s=5) as handle:
        assert lock.is_dir() and handle.waited_s < 5
    assert time.time() - t0 < 5  # reclaimed at once, not after waiting
    assert not lock.exists()


def test_sampler_never_releases_a_lock_that_was_taken_over(tmp_path):
    """If the lock changes hands during a measurement, the sampler must leave it alone at the end
    (the old release deleted the lock directory unconditionally)."""
    lock = common.gpu_lock_dir()
    out = tmp_path / "m"
    swapped = []

    def take_over():
        deadline = time.time() + 20
        while time.time() < deadline:
            owner = common.read_lock_owner(lock)
            if isinstance(owner, dict) and owner.get("token"):
                with gpu_lock._mutex(lock):  # every writer of the owner file holds the mutex
                    gpu_lock._write_owner(lock, dict(owner, token="other-agent", owner="other agent"))
                swapped.append(owner["token"])
                return
            time.sleep(0.02)

    th = threading.Thread(target=take_over)
    th.start()
    resource_sampler.main(["-d", str(out), "--gpu-lock", "--interval", "0.1", "--no-gpu", "--no-machine", "--allow-busy",
                           "--", *_child("import time; time.sleep(1.5)")])
    th.join()
    assert swapped and read_envelope(out / "measurement.json")["data"]["exit_code"] == 0
    assert lock.is_dir(), "the sampler deleted a lock it no longer owned"
    assert common.read_lock_owner(lock)["token"] == "other-agent"


def test_live_lock_is_not_stolen(tmp_path):
    lock = common.gpu_lock_dir()
    with common.gpu_lock("holder"):
        stale, why = common.lock_is_stale(lock)
        assert not stale and str(os.getpid()) in why
        with pytest.raises(SystemExit):
            with common.gpu_lock("second", wait_s=0.05, max_s=0.2):
                pass
    assert not lock.exists()


def test_custom_frame_regex_total_group():
    generic = resource_sampler.PROFILES["generic"]
    assert resource_sampler._frame_total_group(r"Rendered (\d+)/(\d+)", generic, True) == 2
    assert resource_sampler._frame_total_group(r"Saved: ", generic, True) is None
    assert resource_sampler._frame_total_group(r"frame (\d+)", generic, True) is None
    remotion = resource_sampler.PROFILES["remotion"]
    assert resource_sampler._frame_total_group(remotion["frame_regex"], remotion, False) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_releases_lock(tmp_path):
    lock = common.gpu_lock_dir()
    p, _ = _start_sampler(tmp_path, lock, "import time; time.sleep(30)")
    p.terminate()
    p.wait(20)
    assert not lock.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Ctrl+Break")
def test_ctrl_break_releases_lock_and_ends_the_render(tmp_path):
    lock = common.gpu_lock_dir()
    p, owner = _start_sampler(tmp_path, lock, "import time; time.sleep(30)",
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    tree = [psutil.Process(r["pid"]) for r in owner["tree"] if psutil.pid_exists(r["pid"])]
    try:
        os.kill(p.pid, signal.CTRL_BREAK_EVENT)
    except OSError as e:
        p.kill()
        pytest.skip(f"Ctrl+Break cannot be delivered here: {e}")
    try:
        p.wait(30)
    finally:
        if p.poll() is None:
            p.kill()
    _, alive = psutil.wait_procs(tree, timeout=10)
    assert not alive
    assert not lock.exists()
