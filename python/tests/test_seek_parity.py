"""seek-parity without Remotion: the render runner is replaced by a fake that writes synthetic PNGs."""
import json
import os
import re
import shutil
import subprocess
import sys
import time

import psutil
import pytest
from PIL import Image

from conftest import read_envelope, scene
from render_qa import common, proctree, seek_parity

DEFAULT_FLAGS = '{"force_high_performance_gpu":true}'
RTX = "ANGLE (NVIDIA, NVIDIA GeForce RTX 4060 Laptop GPU (0x000028A0) Direct3D11 vs_5_0 ps_5_0, D3D11)"
SWIFT = "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)"
INTEL = "ANGLE (Intel, Intel(R) UHD Graphics (0x0000468B) Direct3D11 vs_5_0 ps_5_0, D3D11)"


def _fake_runner(calls, corrupt_frame=None, adapter=RTX, still_adapter=None, silent_stills=False):
    """adapter: what the scene prints per call (None: no GL_ADAPTER line at all); still_adapter overrides it for stills."""
    def run(cmd, cwd, log, lock=None):
        calls.append(cmd)
        name = adapter if (cmd[2] == "render" or still_adapter is None) else still_adapter
        if cmd[2] != "render" and silent_stills:
            name = None
        if name is not None:
            with open(log, "ab") as f:
                f.write(f"\n[browser] GL_ADAPTER {name}\n".encode("utf-8"))
        if cmd[2] == "render":
            out = cmd[4]
            last = int(re.search(r"--frames=0-(\d+)", " ".join(cmd)).group(1))
            from pathlib import Path
            Path(out).mkdir(parents=True, exist_ok=True)
            for i in range(last + 1):
                Image.fromarray(scene(seed=i)).save(Path(out) / f"element-{i}.png")
        else:
            n = int(re.search(r"--frame=(\d+)", " ".join(cmd)).group(1))
            img = scene(seed=n)
            if n == corrupt_frame:
                img[5, 5] = (0, 255, 0)
            Image.fromarray(img).save(cmd[4])
        return 0, 0.01
    return run


@pytest.fixture
def fake_npx(monkeypatch):
    monkeypatch.setattr(seek_parity, "npx_path", lambda: "npx")


def test_gpu_flags_are_forwarded_to_every_render(tmp_path, fake_npx):
    calls = []
    out = tmp_path / "o.json"
    rc = seek_parity.main(["-c", "Comp", "--frames", "3,0,5", "--no-machine", "-o", str(out)],
                          runner=_fake_runner(calls))
    assert rc == 0
    assert [c[2] for c in calls] == ["render", "still", "still", "still"]
    for c in calls:
        assert "--gl=angle" in c
        assert f"--chromium-flags={DEFAULT_FLAGS}" in c
    z = read_envelope(out)
    assert z["result"] == "PASS" and z["data"]["gpu_args"] == ["--gl=angle", f"--chromium-flags={DEFAULT_FLAGS}"]
    # default work dir is relative to the current directory, not a fixed machine path
    assert (tmp_path / "out" / "render-qa" / "seek-parity" / "Comp" / "still_00005.png").is_file()


def test_custom_flags_and_pass_through(tmp_path, fake_npx):
    calls = []
    seek_parity.main(["-c", "Comp", "--frames", "1", "--gl", "vulkan", "--chromium-flags", '{"use-angle":"d3d11"}',
                      "--remotion-arg=--browser-executable=chrome-test", "--props", "{}", "--no-machine",
                      "-o", str(tmp_path / "o.json")], runner=_fake_runner(calls))
    for c in calls:
        assert "--gl=vulkan" in c and '--chromium-flags={"use-angle":"d3d11"}' in c
        assert "--browser-executable=chrome-test" in c and "--props={}" in c


def test_flags_can_be_disabled_and_configured(tmp_path, fake_npx, monkeypatch):
    calls = []
    seek_parity.main(["-c", "Comp", "--frames", "1", "--gl", "", "--chromium-flags", "{}", "--no-machine",
                      "-o", str(tmp_path / "o.json")], runner=_fake_runner(calls))
    assert not any(a.startswith(("--gl", "--chromium-flags")) for c in calls for a in c)
    (tmp_path / "render-qa.toml").write_text('[seek_parity]\ngl = "swangle"\n'
                                             'chromium_flags = { "disable-gpu" = true }\n', encoding="utf-8")
    from render_qa import config
    config.load_file.cache_clear()
    calls.clear()
    seek_parity.main(["-c", "Comp", "--frames", "1", "--no-machine", "-o", str(tmp_path / "o.json")],
                     runner=_fake_runner(calls))
    assert all("--gl=swangle" in c and '--chromium-flags={"disable-gpu":true}' in c for c in calls)


def test_existing_sequence_and_mismatch(tmp_path, fake_npx):
    seq = tmp_path / "seq"
    seq.mkdir()
    for i in range(4):
        Image.fromarray(scene(seed=i)).save(seq / f"element-{i}.png")
    calls = []
    out = tmp_path / "o.json"
    rc = seek_parity.main(["-c", "Comp", "--frames", "2,3", "--sequence-dir", str(seq), "--no-machine",
                           "-o", str(out)], runner=_fake_runner(calls, corrupt_frame=3))
    z = read_envelope(out)
    assert rc == 1 and [c[2] for c in calls] == ["still", "still"]
    by = {f["frame"]: f for f in z["data"]["frames"]}
    assert by[2]["identical"] and not by[3]["identical"]
    assert by[3]["diff"]["bbox_xywh"] == [5, 5, 1, 1]


def test_takes_and_releases_gpu_lock(tmp_path, fake_npx):
    from render_qa.common import gpu_lock_dir
    seen = []

    def runner(cmd, cwd, log, lock=None):
        seen.append(gpu_lock_dir().is_dir())
        return _fake_runner([])(cmd, cwd, log, lock)

    seek_parity.main(["-c", "Comp", "--frames", "1", "--no-machine", "-o", str(tmp_path / "o.json")], runner=runner)
    assert seen and all(seen)
    assert not gpu_lock_dir().exists()


@pytest.mark.skipif(sys.platform != "win32" or shutil.which("node") is None,
                    reason="checks quoting through a Windows .cmd shim (like npx.cmd)")
def test_chromium_flags_survive_cmd_shim_quoting(tmp_path):
    shim = tmp_path / "fake-npx.cmd"
    shim.write_text('@node -e "console.log(JSON.stringify(process.argv.slice(1)))" -- %*\r\n', encoding="ascii")
    args = seek_parity.gpu_args("angle", DEFAULT_FLAGS, None)
    r = subprocess.run([str(shim), *args], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout.strip().splitlines()[-1]) == ["--gl=angle", f"--chromium-flags={DEFAULT_FLAGS}"]


def test_default_frames_seek_forward_back_and_middle(tmp_path, fake_npx):
    calls = []
    out = tmp_path / "o.json"
    assert seek_parity.main(["-c", "Comp", "--no-machine", "-o", str(out)], runner=_fake_runner(calls)) == 0
    assert "--frames=0-29" in calls[0]
    assert [a for c in calls[1:] for a in c if a.startswith("--frame=")] == ["--frame=29", "--frame=1", "--frame=15"]
    z = read_envelope(out)
    assert z["data"]["warnings"] == [] and isinstance(z["data"]["lock_wait_s"], float)


def test_frame_zero_only_and_sequence_dir_are_flagged(tmp_path, fake_npx, capsys):
    out = tmp_path / "o.json"
    seek_parity.main(["-c", "Comp", "--frames", "0", "--no-machine", "-o", str(out)], runner=_fake_runner([]))
    assert any("frame 0" in w for w in read_envelope(out)["data"]["warnings"])
    seq = tmp_path / "seq"
    seq.mkdir()
    Image.fromarray(scene(seed=1)).save(seq / "element-1.png")
    seek_parity.main(["-c", "Comp", "--frames", "1", "--sequence-dir", str(seq), "--no-machine", "-o", str(out)],
                     runner=_fake_runner([]))
    d = read_envelope(out)["data"]
    assert d["sequence_source"] == "provided (flags unknown)"
    assert any("--sequence-dir" in w for w in d["warnings"])
    assert "--sequence-dir" in capsys.readouterr().err


def test_bad_frame_list_is_an_error(tmp_path, fake_npx):
    for bad in ("a,b", "", "-1"):
        with pytest.raises(SystemExit):
            seek_parity.main(["-c", "Comp", "--frames", bad, "--no-machine"], runner=_fake_runner([]))


@pytest.mark.parametrize("arg", ["--props=50%done", "--props=%PATH%", "--remotion-arg=a&b", "--x=a^b", "--x=a|b"])
def test_cmd_shim_rewrites_are_rejected(monkeypatch, arg):
    monkeypatch.setattr(seek_parity.sys, "platform", "win32")
    with pytest.raises(SystemExit, match="cmd.exe"):
        seek_parity.check_cmd_shim_args("tools/npx.cmd", [arg])
    seek_parity.check_cmd_shim_args("tools/npx.exe", [arg])  # not a batch file: nothing to rewrite
    seek_parity.check_cmd_shim_args("tools/npx.cmd", ["--props=my props/p.json", DEFAULT_FLAGS])


@pytest.mark.skipif(sys.platform != "win32" or shutil.which("node") is None,
                    reason="checks quoting through a Windows .cmd shim (like npx.cmd)")
def test_what_the_cmd_shim_keeps_and_what_it_would_rewrite(tmp_path):
    shim = tmp_path / "fake-npx.cmd"
    shim.write_text('@node -e "console.log(JSON.stringify(process.argv.slice(1)))" -- %*\r\n', encoding="ascii")

    def through(*args):
        r = subprocess.run([str(shim), *args], capture_output=True, text=True)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else None

    kept = ["--props=my props/p.json", f"--chromium-flags={DEFAULT_FLAGS}", "--x=a b"]
    assert through(*kept) == kept
    seek_parity.check_cmd_shim_args(str(shim), kept)
    for arg in ("--x=a^b", "--x=a&b", "--x=%OS%"):
        assert through(arg) != [arg]  # cmd.exe changes it ...
        with pytest.raises(SystemExit):  # ... so seek-parity refuses it up front
            seek_parity.check_cmd_shim_args(str(shim), [arg])


FAKE_REMOTION = "import time\nprint('fake render started', flush=True)\ntime.sleep(60)\n"


def test_hard_killed_seek_parity_does_not_leave_its_render_holding_the_gpu(tmp_path):
    """seek-parity is killed hard while a render runs. The render's tree is recorded in the lock, so the lock
    is not handed out while it runs; on Windows the kill-on-close job ends the render with seek-parity."""
    lock = common.gpu_lock_dir()
    project = tmp_path / "proj"
    project.mkdir()
    # npx = this python, so `npx remotion render ...` runs the script `remotion` in the project directory
    (project / "remotion").write_text(FAKE_REMOTION, encoding="utf-8")
    env = dict(os.environ, RENDER_QA_GPU_LOCK=str(lock), RENDER_QA_NPX=sys.executable)
    p = subprocess.Popen([sys.executable, "-m", "render_qa.seek_parity", "-c", "Comp", "--frames", "1",
                          "--project", str(project), "--no-machine", "-o", str(tmp_path / "o.json")],
                         env=env, cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    owner = None
    deadline = time.time() + 30
    while time.time() < deadline:
        owner = common.read_lock_owner(lock)
        if isinstance(owner, dict) and owner.get("tree"):
            break
        time.sleep(0.05)
    else:
        p.kill()
        raise AssertionError("seek-parity did not record its render in the lock")
    render = [psutil.Process(r["pid"]) for r in owner["tree"] if psutil.pid_exists(r["pid"])]
    assert render
    try:
        holder = psutil.Process(owner["pid"])
        holder.kill()  # TerminateProcess / SIGKILL: no finally block runs
        holder.wait(10)
        p.wait(10)
    finally:
        if p.poll() is None:
            p.kill()
    assert lock.is_dir()
    try:
        if sys.platform == "win32":
            _, alive = psutil.wait_procs(render, timeout=10)
            assert not alive, f"render left running: {alive}"
        else:
            stale, why = common.lock_is_stale(lock)
            assert not stale and "pid" in why
            for q in render:
                q.kill()
            psutil.wait_procs(render, timeout=10)
    finally:
        for q in render:
            try:
                q.kill()
            except psutil.NoSuchProcess:
                pass
    assert common.lock_is_stale(lock)[0]


def test_run_tracked_records_the_tree_and_returns_the_exit_code(tmp_path):
    calls = []

    class FakeLock:
        def set_tree(self, records):
            calls.append(records)
            return True

    code = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(0.6)']); sys.exit(3)"
    with open(tmp_path / "log.txt", "wb") as f:
        rc = proctree.run_tracked([sys.executable, "-c", code], cwd=str(tmp_path), stdout=f, lock=FakeLock(),
                                  poll_s=0.05)
    assert rc == 3
    assert calls and max(len(c) for c in calls) >= 2  # the child's own child was recorded too
    assert all({"pid", "create_time", "name"} <= set(r) for c in calls for r in c)


# ---------------------------------------------------------------- the adapter is verified, not assumed

def _main(tmp_path, *extra, runner):
    out = tmp_path / "o.json"
    rc = seek_parity.main(["-c", "Comp", "--frames", "3,1", "--no-machine", "-o", str(out), *extra], runner=runner)
    return rc, read_envelope(out)


def test_commands_ask_for_the_browser_log_unless_the_caller_chose_a_level(tmp_path, fake_npx):
    calls = []
    _main(tmp_path, runner=_fake_runner(calls))
    assert all("--log=verbose" in c for c in calls)
    calls.clear()
    _main(tmp_path, "--remotion-arg=--log=info", runner=_fake_runner(calls))
    assert all("--log=info" in c and "--log=verbose" not in c for c in calls)


def test_default_gl_with_a_software_adapter_is_a_fail(tmp_path, fake_npx):
    rc, z = _main(tmp_path, runner=_fake_runner([], adapter=SWIFT))
    assert rc == 1 and z["result"] == "FAIL"           # the pixels are identical (both on SwiftShader): the adapter alone fails it
    assert z["data"]["gl_check"]["verdict"] == "software" and "software rasteriser" in z["summary"]
    assert all(f["identical"] for f in z["data"]["frames"])


def test_sequence_on_the_card_and_a_still_on_another_adapter_is_a_fail(tmp_path, fake_npx):
    for other in (SWIFT, INTEL):
        rc, z = _main(tmp_path, runner=_fake_runner([], adapter=RTX, still_adapter=other))
        assert rc == 1 and z["result"] == "FAIL", other
        assert z["data"]["adapters"]["sequence"] == [RTX] and z["data"]["adapters"]["still_3"] == [other]


def test_no_adapter_line_is_notm_never_pass(tmp_path, fake_npx):
    rc, z = _main(tmp_path, runner=_fake_runner([], adapter=None))
    assert rc == 1 and z["result"] == "NOTM" and z["data"]["gl_check"]["verdict"] == "missing"
    assert all(f["identical"] for f in z["data"]["frames"])


def test_a_still_that_prints_no_adapter_is_notm_even_when_the_sequence_proved_the_card(tmp_path, fake_npx):
    rc, z = _main(tmp_path, runner=_fake_runner([], adapter=RTX, silent_stills=True))
    assert rc == 1 and z["result"] == "NOTM", z["result"]
    assert z["data"]["gl_check"]["verdict"] == "missing" and "still_3" in z["data"]["gl_check"]["reason"]
    assert z["data"]["adapters"]["sequence"] == [RTX] and z["data"]["adapters"]["still_3"] == []
    assert all(f["identical"] for f in z["data"]["frames"])
    # the explicit opt-out accepts it, with a warning
    rc, z = _main(tmp_path, "--allow-unverified-gl", runner=_fake_runner([], adapter=RTX, silent_stills=True))
    assert rc == 0 and z["result"] == "PASS" and any("allow-unverified-gl" in w for w in z["data"]["warnings"])


def test_check_flags_every_silent_call_and_exempts_only_an_unrun_sequence():
    from render_qa import gl_adapter as g
    r = g.check({"sequence": [RTX], "still_1": [], "still_2": [RTX]}, software_ok=False)
    assert r["verdict"] == "missing" and r["result"] == "NOTM" and "still_1" in r["reason"] and "still_2" not in r["reason"]
    r = g.check({"sequence": [], "still_1": [RTX]}, software_ok=False)
    assert r["result"] == "NOTM" and "sequence" in r["reason"]
    assert g.check({"sequence": [], "still_1": [RTX]}, software_ok=False, sequence_unknown=True)["verdict"] == "ok"


def test_a_masked_adapter_is_notm(tmp_path, fake_npx):
    rc, z = _main(tmp_path, runner=_fake_runner([], adapter="MASKED:WebKit WebGL"))
    assert rc == 1 and z["result"] == "NOTM" and z["data"]["gl_check"]["verdict"] == "masked"


def test_a_pixel_diff_stays_a_fail_even_when_the_adapter_is_unverified(tmp_path, fake_npx):
    out = tmp_path / "o.json"
    rc = seek_parity.main(["-c", "Comp", "--frames", "3", "--no-machine", "-o", str(out)],
                          runner=_fake_runner([], adapter=None, corrupt_frame=3))
    assert rc == 1 and read_envelope(out)["result"] == "FAIL"


def test_allow_unverified_gl_accepts_missing_and_masked_with_a_warning_but_not_software(tmp_path, fake_npx, capsys):
    for adapter in (None, "MASKED:WebKit WebGL"):
        rc, z = _main(tmp_path, "--allow-unverified-gl", runner=_fake_runner([], adapter=adapter))
        assert rc == 0 and z["result"] == "PASS", adapter
        assert any("allow-unverified-gl" in w for w in z["data"]["warnings"])
    rc, z = _main(tmp_path, "--allow-unverified-gl", runner=_fake_runner([], adapter=SWIFT))
    assert rc == 1 and z["result"] == "FAIL"


def test_explicit_software_choices_may_use_swiftshader(tmp_path, fake_npx):
    for extra in (("--gl", "swangle"), ("--gl", "swiftshader"), ("--chromium-flags", '{"disable-gpu":true}'),
                  ("--remotion-arg=--gl=swangle",)):
        rc, z = _main(tmp_path, *extra, runner=_fake_runner([], adapter=SWIFT))
        assert rc == 0 and z["result"] == "PASS", extra
        assert z["data"]["gl_check"]["software_intended"] is True
    # an explicit software choice does not excuse an unverifiable adapter
    rc, z = _main(tmp_path, "--gl", "swangle", runner=_fake_runner([], adapter=None))
    assert rc == 1 and z["result"] == "NOTM"


def test_hardware_adapter_passes_and_is_recorded(tmp_path, fake_npx):
    rc, z = _main(tmp_path, runner=_fake_runner([]))
    assert rc == 0 and z["result"] == "PASS"
    assert z["data"]["gl_check"]["verdict"] == "ok" and z["data"]["gl_check"]["adapters"] == [RTX]
    assert set(z["data"]["adapters"]) == {"sequence", "still_3", "still_1"}


def test_adapters_of_an_earlier_run_in_the_shared_log_do_not_count(tmp_path, fake_npx):
    """The log is appended to across runs: only the bytes a call wrote are read."""
    work = tmp_path / "out" / "render-qa" / "seek-parity" / "Comp"
    work.mkdir(parents=True)
    (work / "remotion_log.txt").write_text(f"old run\nGL_ADAPTER {SWIFT}\n", encoding="utf-8")
    rc, z = _main(tmp_path, runner=_fake_runner([]))
    assert rc == 0 and z["data"]["gl_check"]["adapters"] == [RTX]


def test_sequence_dir_checks_the_stills_and_says_the_sequence_adapter_is_unknown(tmp_path, fake_npx):
    seq = tmp_path / "seq"
    seq.mkdir()
    for i in range(4):
        Image.fromarray(scene(seed=i)).save(seq / f"element-{i}.png")
    rc, z = _main(tmp_path, "--sequence-dir", str(seq), runner=_fake_runner([], adapter=SWIFT))
    assert rc == 1 and z["result"] == "FAIL"
    rc, z = _main(tmp_path, "--sequence-dir", str(seq), runner=_fake_runner([]))
    assert rc == 0 and z["data"]["gl_check"]["sequence_adapter_unknown"] is True


def test_notm_is_not_counted_as_a_measurement_by_summary(tmp_path, fake_npx):
    from render_qa import summary
    rc, z = _main(tmp_path, runner=_fake_runner([], adapter=None))
    recs = [{"groups": ["g"], "result": z["result"]}]
    assert summary.group_status(recs)["g"]["status"] != "PASS"


def test_gl_adapter_rules():
    from render_qa import gl_adapter as g
    log = f"x\n\x1b[90mGL_ADAPTER {RTX}\x1b[0m\nGL_ADAPTER {SWIFT}\"\n"
    assert g.adapters_in(log) == [RTX, SWIFT] and g.adapters_in("") == [] and g.adapters_in(None) == []
    for n in (SWIFT, "llvmpipe (LLVM 15)", "Microsoft Basic Render Driver", "ANGLE (Microsoft, Direct3D11 WARP)",
              "Mesa Offscreen", "softpipe", "Apple Software Renderer", "SWIFTSHADER"):
        assert g.classify(n) == "software", n
    for n in ("", "null", "WebKit WebGL", "Mozilla", "MASKED:WebKit WebGL", "masked:ANGLE (NVIDIA)", "ANGLE", "angle", " ANGLE "):
        assert g.classify(n) == "masked", n
    for n in (RTX, INTEL, "NVIDIA GeForce RTX 4060"):
        assert g.classify(n) == "hardware", n
    assert g.software_intended("swangle", None, None) and g.software_intended("angle", None, ["--gl=swiftshader"])
    assert g.software_intended("angle", '{"disable-gpu":true}', None)
    assert not g.software_intended("angle", '{"disable-gpu":false}', None) and not g.software_intended("", None, None)
    assert not g.software_intended("angle", "not json", None)
    assert g.check({"sequence": [RTX], "still_1": [RTX]}, software_ok=False)["verdict"] == "ok"
    assert g.check({"sequence": [RTX], "still_1": [INTEL]}, software_ok=False)["verdict"] == "mixed"
    assert g.check({"sequence": [SWIFT, SWIFT]}, software_ok=True)["verdict"] == "ok"


def test_stored_result_has_no_absolute_path(tmp_path, fake_npx):
    """project, sequence_dir and the recorded Remotion commands are stored by file name only."""
    from leakcheck import assert_no_leak
    out = tmp_path / "res" / "o.json"
    seq = tmp_path / "work" / "seq_dir"
    seq.mkdir(parents=True)
    Image.fromarray(scene(seed=1)).save(seq / "element-1.png")
    proj = tmp_path / "proj_dir"
    proj.mkdir()
    seek_parity.main(["-c", "Comp", "--frames", "1", "--project", str(proj), "--sequence-dir", str(seq),
                      "--props", str(tmp_path / "props.json"), "--no-machine", "-o", str(out)],
                     runner=_fake_runner([]))
    z = read_envelope(out)
    assert z["data"]["project"] == "proj_dir" and z["data"]["sequence_dir"] == "seq_dir"
    assert any("--props=props.json" in c for cmd in z["data"]["commands"] for c in cmd)
    assert_no_leak(z, tmp_path)


def test_stored_gpu_args_keep_the_first_flag_name(tmp_path, fake_npx):
    from leakcheck import assert_no_leak
    out = tmp_path / "res" / "o.json"
    seq = tmp_path / "work" / "seq_dir"
    seq.mkdir(parents=True)
    Image.fromarray(scene(seed=1)).save(seq / "element-1.png")
    seek_parity.main(["-c", "Comp", "--frames", "1", "--sequence-dir", str(seq), "--gl", "angle",
                      "--props", str(tmp_path / "p.json"), "--no-machine", "-o", str(out)],
                     runner=_fake_runner([]))
    z = read_envelope(out)
    assert z["data"]["gpu_args"][0] == "--gl=angle" and "--props=p.json" in z["data"]["gpu_args"]
    assert_no_leak(z, tmp_path)
