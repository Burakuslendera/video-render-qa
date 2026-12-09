"""No tool stores an absolute path in its `data` or in the envelope `machine` record (follows #141, which covers
the envelope `command`). Every tool runs with absolute paths under a temp dir; the whole stored JSON is checked.

Sample paths are assembled from parts so that no absolute path is written literally in this file.
"""
import getpass
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from conftest import FakeProc, scene, write_sequence
from leakcheck import assert_no_leak
from render_qa import blender_run, machine
from render_qa.blender_run import BlenderResult, result_data
from render_qa.pathscrub import scrub_text

BS = chr(92)


def win(*parts, drive="C"):
    return drive + ":" + BS + BS.join(parts)


def run_cli(module, *args, ok=(0, 1)):
    p = subprocess.run([sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True)
    assert p.returncode in ok, p.stderr
    return p


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- color-check, cut-jump

def test_color_check_stores_the_input_name_only(tmp_path):
    src = tmp_path / "shots" / "clip_a.png"
    src.parent.mkdir()
    Image.fromarray(scene(seed=1)).save(src)
    out = tmp_path / "res" / "cc.json"
    run_cli("render_qa.color_check", src, "--region", "bg:200,10,40,40=#EBEBEB", "--no-machine", "-o", out)
    z = load(out)
    assert z["data"]["input"] == "clip_a.png"
    assert_no_leak(z, tmp_path)


def test_color_check_of_a_png_directory_stores_the_directory_name(tmp_path):
    seq = tmp_path / "work" / "seq_dir"
    write_sequence(seq, 2)
    out = tmp_path / "res" / "cc.json"
    run_cli("render_qa.color_check", seq, "--frames", "last", "--region", "bg:200,10,40,40=#EBEBEB", "--no-machine",
            "-o", out)
    z = load(out)
    assert z["data"]["input"] == "seq_dir"
    assert_no_leak(z, tmp_path)


def test_cut_jump_stores_source_names_only(tmp_path):
    a, b = tmp_path / "left" / "shot_a.png", tmp_path / "right" / "shot_b.png"
    for i, p in enumerate((a, b)):
        p.parent.mkdir()
        Image.fromarray(scene(seed=i)).save(p)
    out = tmp_path / "res" / "cj.json"
    run_cli("render_qa.cut_jump", a, b, "--no-machine", "-o", out)
    z = load(out)
    assert z["data"]["a"]["path"] == "shot_a.png" and z["data"]["b"]["path"] == "shot_b.png"
    assert_no_leak(z, tmp_path)


# ---------------------------------------------------------------- frame-hash

def test_frame_hash_stores_names_and_still_compares_pixels(tmp_path):
    r1, r2, r3 = (tmp_path / "runs" / n for n in ("run_one", "run_two", "run_three"))
    write_sequence(r1, 3)
    write_sequence(r2, 3)
    shutil.copytree(r1, r3)
    img = scene(seed=1).copy()
    img[5:9, 5:9] = 0
    Image.fromarray(img).save(r3 / "frame-001.png")
    res = tmp_path / "res"
    res.mkdir()
    run_cli("render_qa.frame_hash", "hash", r1, "--no-machine", "-o", res / "h1.json", "--framemd5", res / "h1.txt")
    h1 = load(res / "h1.json")
    assert h1["data"]["input"] == "run_one"
    assert_no_leak(h1, tmp_path)
    assert_no_leak({"framemd5": (res / "h1.txt").read_text(encoding="utf-8")}, tmp_path)

    run_cli("render_qa.frame_hash", "compare", r1, r2, "--no-machine", "-o", res / "c12.json")
    c12 = load(res / "c12.json")
    assert c12["result"] == "PASS" and (c12["data"]["a"], c12["data"]["b"]) == ("run_one", "run_two")
    assert_no_leak(c12, tmp_path)

    # the pixel-level diff still reads the real folders (in memory), the stored result holds names
    run_cli("render_qa.frame_hash", "compare", r1, r3, "--pixel", "--no-machine", "-o", res / "c13.json")
    c13 = load(res / "c13.json")
    px = c13["data"]["first_differing_pixels"]
    assert c13["result"] == "FAIL" and px and px["diff_pixels"] > 0
    assert_no_leak(c13, tmp_path)

    # a stored hash JSON is a valid compare input; it carries a name, so it is not re-read for pixels
    run_cli("render_qa.frame_hash", "compare", res / "h1.json", r2, "--no-machine", "-o", res / "c1j.json")
    c1j = load(res / "c1j.json")
    assert c1j["result"] == "PASS" and c1j["data"]["a"] == "run_one"
    assert_no_leak(c1j, tmp_path)


def test_frame_hash_of_an_old_result_with_an_absolute_input_is_not_stored_absolute(tmp_path):
    r1 = tmp_path / "runs" / "run_one"
    write_sequence(r1, 2)
    res = tmp_path / "res"
    res.mkdir()
    run_cli("render_qa.frame_hash", "hash", r1, "--no-machine", "-o", res / "h.json")
    old = load(res / "h.json")
    old["data"]["input"] = str(r1)                       # a result written before this change
    (res / "old.json").write_text(json.dumps(old), encoding="utf-8")
    run_cli("render_qa.frame_hash", "hash", res / "old.json", "--no-machine", "-o", res / "again.json")
    assert load(res / "again.json")["data"]["input"] == "run_one"
    assert_no_leak(load(res / "again.json"), tmp_path)


# ---------------------------------------------------------------- summary

def test_summary_stores_paths_relative_to_the_summarised_folder(tmp_path):
    root = tmp_path / "results"
    (root / "one").mkdir(parents=True)
    (root / "two").mkdir()
    ok = {"tool": "t", "result": "PASS", "groups": ["g"], "summary": "ok", "criterion": "c", "measured_at": "x"}
    for sub in ("one", "two"):                                    # same file name in two folders stays distinguishable
        (root / sub / "m.json").write_text(json.dumps(ok), encoding="utf-8")
    (root / "one" / "notes.json").write_text(json.dumps({"hello": 1}), encoding="utf-8")
    (root / "two" / "broken.json").write_text("{oops", encoding="utf-8")
    outside = tmp_path / "elsewhere" / "single.json"
    outside.parent.mkdir()
    outside.write_text(json.dumps(ok), encoding="utf-8")
    missing = tmp_path / "nowhere" / "gone.json"
    md, js = tmp_path / "out" / "s.md", tmp_path / "out" / "s.json"
    md.parent.mkdir()
    run_cli("render_qa.summary", root, outside, missing, "-o", md, "--json", js, "--info")
    z = load(js)
    assert sorted(r["file"] for r in z["records"]) == ["one/m.json", "single.json", "two/m.json"]
    assert sorted((k["file"], k["reason"].split(" (")[0]) for k in z["skipped"]) == [
        ("gone.json", "not found"),
        ("one/notes.json", "not a measurement envelope"),
        ("two/broken.json", "unreadable JSON"),
    ]
    assert_no_leak(z, tmp_path)
    assert_no_leak({"markdown": md.read_text(encoding="utf-8")}, tmp_path)


# ---------------------------------------------------------------- blender-run (data builder; no Blender needed)

def test_blender_run_data_has_no_path(tmp_path):
    exe = tmp_path / "apps" / "blender.exe"
    blend, script = tmp_path / "proj" / "scene.blend", tmp_path / "proj" / "make.py"
    cmd = blender_run.build_command(exe, ["-P", script, "--", "--out", tmp_path / "out" / "r.png"], blend)
    res = BlenderResult(cmd, 0, False, "", "", 1.5,
                        {"path": str(exe), "version": "5.3.0", "raw": "Blender 5.3.0", "error": None})
    d = result_data(res, timeout_s=60.0, exit_code=0, gpu_lock=False, gpu_lock_mode="off")
    assert d["blender"]["path"] == "blender.exe" and d["blender"]["version"] == "5.3.0"
    assert d["cmd"][0] == "blender.exe" and "scene.blend" in d["cmd"] and "make.py" in d["cmd"] and "r.png" in d["cmd"]
    assert_no_leak(d, tmp_path)
    assert res.blender["path"] == str(exe) and res.cmd[0] == str(exe)   # the real paths stay in memory


def test_blender_run_data_scrubs_a_probe_error_that_names_a_folder(tmp_path):
    exe = tmp_path / "apps" / "blender.exe"
    res = BlenderResult([str(exe)], 1, False, "", "", 0.1,
                        {"path": str(exe), "version": None, "raw": "", "error": f"OSError: cannot start {exe}"})
    assert_no_leak(result_data(res, timeout_s=None, exit_code=1, gpu_lock=False, gpu_lock_mode="off"), tmp_path)


def test_blender_run_failure_summary_has_no_path(tmp_path, capsys):
    out = tmp_path / "res" / "br.json"
    out.parent.mkdir()
    a = SimpleNamespace(output=str(out), group=None, gpu_lock=False)
    blender_run._failure(a, 2, f"cannot create the GPU lock {tmp_path / 'state' / 'gpu.lock'}: denied")
    z = load(out)
    assert "gpu.lock" in z["summary"]
    assert_no_leak(z, tmp_path)


# ---------------------------------------------------------------- machine record

@pytest.fixture
def account(monkeypatch):
    """A made-up account name installed where the code reads it (never a literal in a path)."""
    user = "tester" + "zq"
    monkeypatch.setattr(getpass, "getuser", lambda: user)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/" + "hm/" + user)))
    return user


def test_machine_record_render_commands_have_no_path(account, fake_process_table):
    u = account
    short = win("Users", "TESTER~1", "proj", "render_job.py")                 # 8.3 short name of the home folder
    other_case = win("Users", u.upper(), "clips", "in_clip.mp4")             # different-case spelling of the home path
    non_home = win("work", "out", "final_cut.mp4", drive="D")                # an absolute path outside the home folder
    fake_process_table.append(FakeProc(
        41010, "ffmpeg.exe", [win("tools", "bin", "ffmpeg.exe", drive="D"), "-i", other_case, non_home], cpu=20.0))
    fake_process_table.append(FakeProc(41011, "python.exe", [win("py", "python.exe"), short, "--out=" + non_home],
                                       cpu=20.0))
    d = machine.machine_state(interval=0.1)
    cmds = {r["pid"]: r["command"] for r in d["render_processes"]}
    assert cmds[41010] == "ffmpeg.exe -i in_clip.mp4 final_cut.mp4"
    assert 41011 in cmds and "render_job.py" in cmds[41011] and "final_cut.mp4" in cmds[41011]
    assert_no_leak(d, Path(win("work")), extra=(u, "TESTER~1"))


def test_machine_record_lock_folder_owner_and_blockers_have_no_path(account, fake_process_table, tmp_path,
                                                                    monkeypatch):
    import os
    from render_qa.common import OWNER_FILE
    lock = tmp_path / "locks" / "gpu_main.lock"
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(lock))
    lock.mkdir(parents=True)
    label = "render of " + win("Users", account, "proj", "scene.blend") + " from " + str(tmp_path / "x" / "run.py")
    (lock / OWNER_FILE).write_text(json.dumps({"owner": label, "pid": os.getpid() + 1, "name": "python.exe"}),
                                   encoding="utf-8")
    monkeypatch.setattr(machine, "lock_is_stale", lambda lk: (False, f"held: {lock} by {win('a', 'b', 'c.exe')}"))
    d = machine.machine_state(interval=0.1)
    assert d["gpu_lock_folder"] == "gpu_main.lock"
    assert "scene.blend" in d["gpu_lock"]["owner"]["owner"] and "run.py" in d["gpu_lock"]["owner"]["owner"]
    assert any("GPU lock is held" in b for b in d["blockers"])
    assert_no_leak(d, tmp_path, extra=(account,))


def test_machine_record_game_and_busy_process_names_with_a_path_are_reduced(account, fake_process_table, tmp_path):
    odd = win("games", "steamapps", "common", "title", "game.exe", drive="D")
    fake_process_table.append(FakeProc(41020, odd, [], cpu=40.0, exe=odd))
    fake_process_table.append(FakeProc(41021, win("opt", "busy_tool.exe"), [], cpu=900.0))
    d = machine.machine_state(interval=0.1)
    names = [p["name"] for p in d["game_processes"] + d["busy_processes"]]
    assert "game.exe" in names and "busy_tool.exe" in names
    assert_no_leak(d, tmp_path, extra=(account,))


def test_scrub_text_keeps_plain_text_and_ratios():
    assert scrub_text("held: pid 4, 3/4 done, GPU 90%") == "held: pid 4, 3/4 done, GPU 90%"
    assert scrub_text("lock " + win("a b", "c d", "m.lock") + " busy") == "lock m.lock busy"
