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
    assert sorted(r["file"] for r in z["records"]) == ["results/one/m.json", "results/two/m.json", "single.json"]
    assert sorted((k["file"], k["reason"].split(" (")[0]) for k in z["skipped"]) == [
        ("gone.json", "not found"),
        ("results/one/notes.json", "not a measurement envelope"),
        ("results/two/broken.json", "unreadable JSON"),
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


# ---------------------------------------------------------------- audit follow-ups

def test_summary_two_roots_with_the_same_relative_file_do_not_collide(tmp_path):
    ok = {"tool": "t", "result": "PASS", "groups": ["g"], "summary": "ok", "criterion": "c", "measured_at": "x"}
    for r in ("run_a", "run_b"):
        (tmp_path / r / "sub").mkdir(parents=True)
        (tmp_path / r / "sub" / "m.json").write_text(json.dumps(ok), encoding="utf-8")
    js = tmp_path / "s.json"
    run_cli("render_qa.summary", tmp_path / "run_a", tmp_path / "run_b", "--json", js, "-o", tmp_path / "s.md")
    z = load(js)
    assert sorted(r["file"] for r in z["records"]) == ["run_a/sub/m.json", "run_b/sub/m.json"]
    assert_no_leak(z, tmp_path)


def test_summary_root_named_like_the_account_is_scrubbed(account, tmp_path):
    from render_qa import summary
    root = tmp_path / account
    root.mkdir()
    (root / "m.json").write_text(json.dumps({"tool": "t", "result": "PASS"}), encoding="utf-8")
    recs = summary.collect([str(root)])
    assert recs[0]["file"] == "<user>/m.json"


def test_scrub_text_short_home_name_in_a_path_and_alone(account):
    short = account[:6].upper() + "~1"
    label = "job in " + win("Users", short)
    out = scrub_text(label)
    assert short not in out and "<user>" in out
    assert short not in scrub_text("see " + short.lower() + " and " + account[:6] + "~2 here")


def test_scrub_text_file_urls_drive_after_colon_and_plain_urls(account):
    u = account
    assert scrub_text("label:" + win("work", "x.json")) == "label:x.json"
    got = scrub_text("file" + ":///" + "C" + ":/" + "Us" + "ers/" + u + "/my%20clips/a%20b.png")
    assert got == "a b.png" and u not in got
    assert scrub_text("file:///home/" + u + "/c/d.png") == "d.png"
    assert scrub_text("see https://example.org/docs/page?x=1 now") == "see https://example.org/docs/page?x=1 now"
    assert scrub_text("https://example.org/~" + u + "/p") == "https://example.org/~<user>/p"


def test_safe_name_scrubs_the_account_name(account, tmp_path, monkeypatch):
    from render_qa.pathscrub import safe_name
    assert safe_name(win("a", account)) == "<user>"
    d = tmp_path / account
    d.mkdir()
    monkeypatch.chdir(d)
    assert safe_name(".") == "<user>"


def test_blender_run_tails_are_scrubbed(account, tmp_path):
    out = "Saved: " + win("Users", account, "render", "frame.png") + " by " + account
    res = BlenderResult(["blender"], 0, False, out, "err at " + win("Users", account, "x", "s.py") + ":4", 0.1,
                        {"path": "blender", "version": "5.3.0"})
    d = result_data(res, timeout_s=1.0, exit_code=0, gpu_lock=False, gpu_lock_mode="off")
    assert "frame.png" in d["stdout_tail"] and "s.py" in d["stderr_tail"]
    assert_no_leak(d, tmp_path, extra=(account,))


def test_frame_hash_pixel_compare_of_a_stored_json_does_not_read_the_cwd(tmp_path, monkeypatch):
    r1, r3 = tmp_path / "runs" / "run_one", tmp_path / "runs" / "run_three"
    write_sequence(r1, 2)
    shutil.copytree(r1, r3)
    img = scene(seed=1).copy()
    img[5:9, 5:9] = 0
    Image.fromarray(img).save(r3 / "frame-001.png")
    res = tmp_path / "res"
    res.mkdir()
    run_cli("render_qa.frame_hash", "hash", r1, "--no-machine", "-o", res / "h1.json")
    shutil.copytree(r1, res / "run_one")                # a same-named folder in the cwd must not be read
    monkeypatch.chdir(res)
    run_cli("render_qa.frame_hash", "compare", res / "h1.json", r3, "--pixel", "--no-machine", "-o", res / "c.json")
    d = load(res / "c.json")["data"]
    assert d["first_differing_pixels"] is None and "stored hash JSON" in d["first_differing_pixels_reason"]
    assert any("--pixel" in w for w in d["warnings"])
    assert_no_leak(load(res / "c.json"), tmp_path)


def test_gate_result_ffmpeg_texts_are_scrubbed(account, tmp_path, monkeypatch):
    import subprocess as sp
    from render_qa import final_mux
    bad = SimpleNamespace(returncode=1, stderr="Error opening " + win("Users", account, "clips", "v.mp4") + ": no")
    monkeypatch.setattr(sp, "run", lambda *a, **k: bad)
    with pytest.raises(RuntimeError) as ei:
        final_mux.measure_loudness(tmp_path / "v.mp4")
    assert_no_leak({"e": str(ei.value)}, tmp_path, extra=(account,))
    assert "v.mp4" in str(ei.value)


def test_screen_gates_ffmpeg_texts_are_scrubbed(account, tmp_path, monkeypatch):
    import subprocess as sp
    from render_qa import screen_gates
    bad = SimpleNamespace(returncode=1, stderr="Error opening " + win("Users", account, "clips", "v.mp4") + ": no",
                          stdout="")
    monkeypatch.setattr(sp, "run", lambda *a, **k: bad)
    for fn in (screen_gates._signalstats, screen_gates.detect_cuts):
        with pytest.raises(RuntimeError) as ei:
            fn(tmp_path / "v.mp4")
        assert_no_leak({"e": str(ei.value)}, tmp_path, extra=(account,))


def test_machine_record_gpu_error_text_is_scrubbed(account, fake_process_table, tmp_path, monkeypatch):
    err = "OSError: cannot start " + win("Users", account, "tools", "nvidia-smi.exe")
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": err})
    d = machine.machine_state(interval=0.1)
    assert d["gpu"].get("error")
    assert_no_leak(d, tmp_path, extra=(account,))


# ---------------------------------------------------------------- stitch-audit

def test_stitch_audit_stores_base_names_only(tmp_path):
    from synth_media import moving_frames, write_video
    d = tmp_path / "work" / "sections"
    d.mkdir(parents=True)
    a = write_video(d / "sec_a.mp4", moving_frames(10, w=96, h=54))
    b = write_video(d / "sec_b.mp4", moving_frames(10, seed=4, w=96, h=54))
    out = tmp_path / "res" / "st.json"
    out.parent.mkdir()
    run_cli("render_qa.stitch_audit", "--sections", f"{a},{b}", "--expected-frames", "10,10", "--source", a,
            "--grid", "4x3", "-o", out)
    z = load(out)
    assert {g["id"] for g in z["gates"]} >= {"ST01", "ST02", "ST03", "ST04", "ST05", "ST06"}
    assert any("sec_a.mp4" in k for k in z["inputs"])
    assert_no_leak(z, tmp_path)


def test_stitch_audit_ffmpeg_failure_text_is_scrubbed(tmp_path):
    from render_qa import stitch_audit
    bad = tmp_path / "private_dir" / "not_a_video.mp4"
    bad.parent.mkdir()
    bad.write_bytes(b"not a video")
    g = stitch_audit.gate_st05([bad], 30.0, False)
    assert_no_leak(g, tmp_path)


def _cut_mid_path_text(account):
    """A long absolute path first, then filler: a 300-character cut (from either end) lands inside the path."""
    path = win("Users", account, "AppData", "Local", "Temp", "private_render_dir_alpha", "private_render_dir_beta",
               "private_render_dir_gamma", "private_render_dir_delta", "private_render_dir_epsilon", "section_a.mp4")
    return path + ": Invalid data found when processing input " + "x" * 400 + " " + path


def test_stitch_audit_ffmpeg_stderr_is_scrubbed_before_it_is_cut(tmp_path, monkeypatch):
    from synth_media import moving_frames, write_video
    from render_qa import stitch_audit
    account = "Z" + chr(0xF6) + "e " + chr(0xDC) + "ser"
    text = _cut_mid_path_text(account)
    a = write_video(tmp_path / "a.mp4", moving_frames(8, w=96, h=54))
    b = write_video(tmp_path / "b.mp4", moving_frames(8, seed=4, w=96, h=54))
    real = subprocess.run

    def fake(cmd, *args, **kw):
        if any("freezedetect" in str(c) for c in cmd):
            return SimpleNamespace(returncode=1, stdout="", stderr=text)
        return real(cmd, *args, **kw)

    monkeypatch.setattr(stitch_audit.subprocess, "run", fake)
    g = stitch_audit.gate_st02([a, b], -45.0, 0.5, False)
    assert g["status"] == "NOTM"
    assert_no_leak(g, tmp_path, extra=(account, "private_render_dir"))


def test_frame_stream_failure_text_is_scrubbed_before_it_is_cut(tmp_path, monkeypatch):
    import io
    from render_qa import frame_stream
    account = "Z" + chr(0xF6) + "e " + chr(0xDC) + "ser"
    text = _cut_mid_path_text(account)

    class FakeFfmpeg:
        def __init__(self, cmd, stdout=None, stderr=None, **kw):
            stderr.write(text.encode("utf-8"))
            self.stdout = io.BytesIO(b"")

        def kill(self):
            pass

        def wait(self):
            return 1

    monkeypatch.setattr(frame_stream.subprocess, "Popen", FakeFfmpeg)
    with pytest.raises(RuntimeError) as e:
        list(frame_stream._stream(["ffmpeg"], 10))
    msg = str(e.value)
    assert "section_a.mp4" in msg and len(msg) < 400
    assert_no_leak({"m": msg}, tmp_path, extra=(account, "private_render_dir"))
# ---------------------------------------------------------------- glyph-check

def test_glyph_check_stores_font_names_only(tmp_path):
    import struct
    sys.path.insert(0, str(Path(__file__).parent))
    from test_glyph_check import font, BASIC
    d = tmp_path / "fonts" / "private_dir"
    d.mkdir(parents=True)
    f = d / "face.ttf"
    f.write_bytes(font(BASIC))
    out = tmp_path / "res" / "gl.json"
    out.parent.mkdir()
    run_cli("render_qa.glyph_check", "--font", f, "-o", out)
    z = load(out)
    assert z["inputs"] and list(z["inputs"]) == ["face.ttf"]
    assert z["gates"][0]["detail"]["fonts"] == ["face.ttf"]
    assert_no_leak(z, tmp_path)
    bad = d / "w.woff"
    bad.write_bytes(b"wOFF" + bytes(80))
    p = run_cli("render_qa.glyph_check", "--font", bad, ok=(2,))
    assert_no_leak({"stderr": p.stderr}, tmp_path)


# ---------------------------------------------------------------- screen-gates --words

def test_screen_gates_words_input_is_stored_by_name_only(tmp_path):
    import synth_media as sm
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not available")
    (tmp_path / "clips").mkdir()
    v = sm.write_video(tmp_path / "clips" / "clip_a.mp4", sm.frozen_tail(sm.moving_frames(100), 40))
    w = tmp_path / "narration" / "words_a.json"
    w.parent.mkdir()
    w.write_text(json.dumps({"schema": "word-timings/1", "words": [{"start_s": 1.0, "end_s": 2.0, "word": "x"}]}),
                 encoding="utf-8")
    out = tmp_path / "res" / "sg.json"
    out.parent.mkdir()
    run_cli("render_qa.screen_gates", "--video", v, "--words", w, "--only", "S01", "-o", out)
    z = load(out)
    s01 = z["gates"][0]
    assert s01["detail"]["words_input"] == "words_a.json"
    assert "words_a.json" in z["inputs"] and "clip_a.mp4" in z["inputs"]
    assert_no_leak(z, tmp_path)


def test_screen_gates_missing_words_file_does_not_print_the_path(tmp_path, capsys):
    from render_qa import screen_gates
    secret = tmp_path / "private_dir_xyz"
    secret.mkdir()
    rc = screen_gates.main(["--words", str(secret / "missing.json"), "--only", "S01"])
    err = capsys.readouterr().err
    assert rc == 3 and "io error" in err
    assert str(tmp_path) not in err and "private_dir_xyz" not in err
    assert_no_leak(err, tmp_path)
