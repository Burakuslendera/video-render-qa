import json
import os
import re
from pathlib import Path

import pytest

from render_qa import config, machine, summary
from render_qa.common import envelope, write_json


def _env(tmp, name, tool, result, groups, idle=True):
    z = envelope(tool, groups=groups, result=result, summary=f"{tool} {result}", criterion="c",
                 machine={"idle": idle})
    write_json(z, tmp / "results" / name)


def test_summary_groups_and_markdown(tmp_path):
    _env(tmp_path, "a.json", "frame-hash.compare", "PASS", ["determinism"])
    _env(tmp_path, "b.json", "cut-jump", "FAIL", ["cuts"], idle=False)
    _env(tmp_path, "c.json", "frame-hash", "INFO", ["determinism"])
    (tmp_path / "results" / "not-an-envelope.json").write_text('{"x": 1}', encoding="utf-8")
    recs = summary.collect([str(tmp_path / "results")])
    assert len(recs) == 3
    st = summary.group_status(recs, expected=["audio"])
    assert st["determinism"]["status"] == "PASS" and st["cuts"]["status"] == "FAIL"
    assert st["audio"]["status"] == summary.NOT_MEASURED
    out = tmp_path / "S.md"
    assert summary.main([str(tmp_path / "results"), "-o", str(out), "--expect", "audio",
                         "--png", str(tmp_path / "s.png"), "--json", str(tmp_path / "s.json")]) == 0
    md = out.read_text(encoding="utf-8")
    assert "| cuts | **FAIL** | 1 | 1 |" in md
    assert "frame-hash |" not in md  # INFO hidden without --info
    assert (tmp_path / "s.png").is_file()
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["groups"]["audio"]["status"] == "not measured"


def test_envelope_keys():
    z = envelope("x", groups="g")
    assert list(z) == ["tool", "version", "measured_at", "command", "groups", "result", "summary", "criterion",
                       "machine", "data"]
    assert z["groups"] == ["g"] and z["result"] == "INFO"


def test_config_defaults_have_no_fixed_drive_or_user_path(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    assert config.gpu_lock_setting() is None      # the GPU lock is opt-in: no setting, no default folder
    assert config.work_dir() == Path("out") / "render-qa"
    assert config.font_dir() is None
    d = config.seek_parity_defaults()
    assert d["gl"] == "angle" and json.loads(d["chromium_flags"]) == {"force_high_performance_gpu": True}
    src = Path(config.__file__).parent
    for f in src.glob("*.py"):
        assert not re.search(r"\b[A-Za-z]:[\\/]+\w", f.read_text(encoding="utf-8")), f.name


def test_config_file_and_env_precedence(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (tmp_path / "render-qa.toml").write_text('[paths]\nwork_dir = "from-file"\ngpu_lock = "file-lock"\n',
                                             encoding="utf-8")
    config.load_file.cache_clear()
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    # file values are relative to the config file
    assert config.work_dir() == root / "from-file" and config.gpu_lock_setting() == root / "file-lock"
    # environment values are relative to the current directory
    monkeypatch.setenv("RENDER_QA_WORK_DIR", "from-env")
    assert config.work_dir().resolve() == root / "from-env"
    sub = tmp_path / "conf"
    sub.mkdir()
    other = sub / "elsewhere.toml"
    other.write_text('[paths]\nwork_dir = "named-file"\n', encoding="utf-8")
    monkeypatch.delenv("RENDER_QA_WORK_DIR")
    monkeypatch.setenv("RENDER_QA_CONFIG", str(other))
    config.load_file.cache_clear()
    assert config.work_dir() == root / "conf" / "named-file"


def test_config_is_found_in_a_parent_directory_and_paths_follow_it(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (tmp_path / "render-qa.toml").write_text('[paths]\ngpu_lock = "state/gpu.lock"\n'
                                             '[seek_parity]\nframes = "5,2"\n', encoding="utf-8")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    monkeypatch.delenv("RENDER_QA_GPU_LOCK")
    config.load_file.cache_clear()
    assert config.find_config_file() == root / "render-qa.toml"
    assert config.gpu_lock_setting() == root / "state" / "gpu.lock"  # not <cwd>/state/gpu.lock
    assert config.seek_parity_defaults()["frames"] == "5,2"


def test_config_search_stops_at_the_repository_root(tmp_path, monkeypatch):
    (tmp_path / "render-qa.toml").write_text('[paths]\nwork_dir = "outside"\n', encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "src").mkdir()
    monkeypatch.chdir(repo / "src")
    config.load_file.cache_clear()
    assert config.find_config_file() is None
    assert config.work_dir() == Path("out") / "render-qa"


def test_missing_named_config_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RENDER_QA_CONFIG", str(tmp_path / "typo.toml"))
    config.load_file.cache_clear()
    with pytest.raises(SystemExit, match="missing file"):
        config.work_dir()


def test_summary_strict_and_skipped_files(tmp_path, capsys):
    _env(tmp_path, "a.json", "frame-hash.compare", "PASS", ["determinism"])
    res = tmp_path / "results"
    assert summary.main([str(res), "--strict", "-o", str(tmp_path / "s.md")]) == 0
    assert summary.main([str(res), "--strict", "--expect", "audio", "-o", str(tmp_path / "s.md")]) == 1
    (res / "broken.json").write_text("{", encoding="utf-8")
    (res / "other.json").write_text("[1, 2]", encoding="utf-8")
    skipped = []
    assert len(summary.collect([str(res), str(tmp_path / "nope.json")], skipped)) == 1
    assert sorted(k["reason"].split(" ")[0] for k in skipped) == ["not", "not", "unreadable"]
    assert summary.main([str(res), "-o", str(tmp_path / "s.md")]) == 0  # skipped files alone: not strict
    assert "skipped 2 file(s)" in capsys.readouterr().err
    assert "Skipped 2 file(s)" in (tmp_path / "s.md").read_text(encoding="utf-8")
    assert summary.main([str(res), "--strict", "-o", str(tmp_path / "s.md")]) == 1
    _env(tmp_path, "b.json", "cut-jump", "FAIL", ["cuts"])
    (res / "broken.json").unlink()
    (res / "other.json").unlink()
    assert summary.main([str(res), "--strict", "-o", str(tmp_path / "s.md")]) == 1


@pytest.mark.parametrize("name,cmd,kind", [
    ("python.exe", ["work/video-render-qa/python/.venv/Scripts/python.exe", "-m", "pytest", "-q"], None),
    ("python.exe", ["work/video-render-qa/python/.venv/Scripts/python.exe",
                    "work/video-render-qa/python/.venv/Scripts/machine-idle", "-o", "m.json"], None),
    ("python", ["srv/render-farm/.venv/bin/python", "-m", "render_qa.resource_sampler", "--", "x"], None),
    ("python", ["srv/renders/.venv/bin/python", "server.py"], None),
    ("python", ["python", "surrender.py"], None),
    ("python.exe", ["python", "-m", "manim", "-qh", "scene.py"], "python -m manim"),
    ("python.exe", ["python", "render_frames.py", "--all"], "python script (render_frames.py)"),
    ("python.exe", ["python", "tools/bake_lights.py"], "python script (bake_lights.py)"),
    ("python.exe", ["python", "-c", "import bpy; bpy.ops.render.render()"], "python -c (bpy)"),
    ("python.exe", ["python", "cli.py", "render", "shot1"], "python (render subcommand)"),
    ("node.exe", ["node", "proj/node_modules/@remotion/cli/remotion-cli.js", "render", "Comp"],
     "node (remotion render)"),
    ("node.exe", ["node", "work/video-render-qa/tools/leak-guard/leak-guard.mjs", "scan"], None),
    ("node.exe", ["node", "proj/node_modules/@remotion/cli/remotion-cli.js", "studio"], None),
    ("blender.exe", ["blender", "-b", "scene.blend", "-a"], "blender -b"),
    ("blender.exe", ["blender", "scene.blend"], "blender-gui"),
    ("chrome.exe", ["chrome", "--headless=new"], "chrome --headless"),
    ("chrome.exe", ["chrome"], None),
    # our own names in directories or arguments never hide a real render
    ("python.exe", ["python", "-m", "manim", "render", "scene.py", "--media_dir", "out/render-qa/x"],
     "python -m manim"),
    ("python.exe", ["work/video-render-qa/python/.venv/Scripts/python.exe", "bake_render.py"],
     "python script (bake_render.py)"),
    ("python.exe", ["python", "tools/render_qa_helpers/render_shots.py"], "python script (render_shots.py)"),
    ("python.exe", ["python", "-m", "pytest", "tests/test_render.py"], None),
    ("python.exe", ["python", "work/.venv/Scripts/pytest-script.py", "-q"], None),
    ("python.exe", ["python", "work/.venv/Scripts/seek-parity", "-c", "Comp"], None),
    ("ffmpeg.exe", ["ffmpeg", "-i", "a.mp4"], "ffmpeg.exe"),
    # values of argument-taking interpreter flags are not the script name
    ("python.exe", ["python", "-X", "utf8", "render_scene.py"], "python script (render_scene.py)"),
    ("python.exe", ["python", "-W", "ignore", "-X", "dev", "bake_all.py"], "python script (bake_all.py)"),
    ("python.exe", ["python", "-X", "utf8", "tool.py", "render"], "python (render subcommand)"),
    ("python.exe", ["python", "-X", "render_cache", "tool.py"], None),
    ("python.exe", ["python", "-W", "error::render", "check.py"], None),
    ("python.exe", ["python", "-Xutf8", "render_scene.py"], "python script (render_scene.py)"),
])
def test_process_classification(name, cmd, kind):
    assert machine.classify(name, cmd) == kind


def test_machine_idle_does_not_count_itself_as_a_render(fake_process_table):
    d = machine.machine_state(interval=0.1)
    assert all(r["pid"] != os.getpid() for r in d["render_processes"]), d["render_processes"]
    assert [r["pid"] for r in d["render_processes"]] == [41001]      # the fake blender -b is counted, we are not


def test_machine_idle_treats_an_unreadable_lock_as_held(tmp_path, fake_process_table):
    from render_qa.common import OWNER_FILE, gpu_lock_dir
    lock = gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / OWNER_FILE).write_text("{oops", encoding="utf-8")
    d = machine.machine_state(interval=0.1)
    assert d["gpu_lock"]["stale"] is False and d["gpu_lock"]["owner"] == {"unreadable": True}
    assert any("GPU lock is held" in b for b in d["blockers"])


def test_machine_idle_reports_lock_state(tmp_path, fake_process_table):
    from render_qa.common import OWNER_FILE, gpu_lock_dir
    lock = gpu_lock_dir()
    lock.mkdir(parents=True)
    (lock / OWNER_FILE).write_text(json.dumps({"owner": "gone", "pid": 2**22 + 7, "create_time": 1.0}),
                                   encoding="utf-8")
    d = machine.machine_state(interval=0.1)
    assert d["gpu_lock"]["stale"] is True
    assert not any("GPU lock" in b for b in d["blockers"])
    assert {"idle", "blockers", "cpu_pct", "render_processes"} <= set(d)
    out = tmp_path / "m.json"
    rc = machine.main(["--interval", "0.1", "-o", str(out)])
    z = json.loads(out.read_text(encoding="utf-8"))
    assert z["tool"] == "machine-idle" and rc == (0 if z["machine"]["idle"] else 1)
    assert os.path.isdir(lock)  # machine-idle never removes anything


@pytest.mark.slow
def test_machine_state_on_the_real_process_table_is_consistent():
    """The one test that walks the real process table (8-30 s on Windows). Run with `pytest -m slow`."""
    d = machine.machine_state(interval=0.1)
    assert all(r["pid"] != os.getpid() for r in d["render_processes"]), d["render_processes"]
    assert isinstance(d["idle"], bool) and d["load_label"] in ("clean", "noisy", "unknown")
    assert d["idle"] == (not d["blockers"] and not d["unknown"])      # idle is true only with no blocker, nothing unknown
