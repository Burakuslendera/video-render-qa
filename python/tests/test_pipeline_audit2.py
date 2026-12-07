"""Regression tests for round 2 of the independent audit of pipeline-run (PR #48, head 5a8ac61).

N1 environment key (explicit allow set), N2 nonce copied by an unrelated process, N3 nesting in every order,
N4 same-version reinstall and .pth / editable code, plus the minors of that round.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import venv
from pathlib import Path

import pytest

from pipeline_helpers import CHILD_PY, PY, SRC, STAGE_PY, Proj, git, start
from render_qa import gpu_lock as gl
from render_qa.pipeline import keying, manifest as mf, runner


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


def single(proj, extra="", args=None, **kw):
    return '[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", *(args or [])],
                                                  outputs={"o": "out/s1.txt"}, extra=extra, **kw)


def wait_for(pred, what, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def run_child(proj, env_extra=None, *args):
    p = start(proj, *args, env=env_extra)
    out, err = p.communicate(timeout=180)
    return p.returncode, out, err


# ---------------------------------------------------------------- N1: only an explicit allow set is keyed

SESSION_NOISE_A = {"CLAUDE_CODE_SESSION_ID": "aaa", "CLAUDE_PID": "111", "CLAUDE_CODE_MESSAGING_SOCKET": "sock-a",
                   "CLAUDE_CODE_MESSAGING_TOKEN": "token-a", "CLAUDE_EFFORT": "high", "TERM": "xterm", "MSYSTEM": "MINGW64",
                   "SHELL": "/usr/bin/bash", "PSMODULEPATH": "x;y", "EXEPATH": "a",
                   "MY_SERVICE_API_KEY": "key-a", "VSCODE_PID": "7"}
SESSION_NOISE_B = {"CLAUDE_CODE_SESSION_ID": "bbb", "CLAUDE_PID": "222", "CLAUDE_CODE_MESSAGING_SOCKET": "sock-b",
                   "CLAUDE_CODE_MESSAGING_TOKEN": "token-b", "CLAUDE_EFFORT": "low", "TERM": "dumb", "MSYSTEM": "",
                   "SHELL": "pwsh", "PSMODULEPATH": "other", "EXEPATH": "b",
                   "MY_SERVICE_API_KEY": "key-b", "VSCODE_PID": "9"}


def test_same_stage_from_two_different_sessions_and_shells_is_a_cache_hit(proj, capsys):
    proj.write(proj.chain(2))
    code, out, err = run_child(proj, SESSION_NOISE_A)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"}
    code, out, err = run_child(proj, SESSION_NOISE_B)             # another session, another shell
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "CACHE", "s2": "CACHE"}
    assert [proj.runs("s1"), proj.runs("s2")] == [1, 1]


def test_changing_the_path_value_alone_is_not_a_key_change_but_is_surfaced_as_drift(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("PATH", os.environ["PATH"] + os.pathsep + str(proj.side))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    assert proj.table()["stages"][0]["drift"] == ["PATH"]


def test_secret_looking_variables_never_enter_the_key_or_the_record(proj, capsys, monkeypatch):
    proj.write(single(proj))
    monkeypatch.setenv("MY_API_TOKEN", "first")
    assert proj.run(capsys)[0] == 0
    d1 = proj.table()["stages"][0]["digest"]
    monkeypatch.setenv("MY_API_TOKEN", "second")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    assert proj.table()["stages"][0]["digest"] == d1


def test_a_declared_stage_env_variable_change_runs_the_stage(proj, capsys):
    text = single(proj, env={"VARIANT": "one"})
    proj.write(text)
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    proj.write(text.replace('"one"', '"two"'))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_a_variable_named_in_env_allow_changes_the_key_only_when_named(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("MY_RESULT_SWITCH", "a")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}          # not named: ignored
    proj.write('[pipeline]\nrepo = "."\nenv_allow = ["MY_RESULT_*"]\n' + single(proj).split("\n", 2)[2])
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}           # manifest changed: one run
    monkeypatch.setenv("MY_RESULT_SWITCH", "b")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}           # named: part of the key
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    proj.write(single(proj, 'env_allow = ["MY_RESULT_SWITCH"]'))                     # stage level
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("MY_RESULT_SWITCH", "c")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_old_manifests_with_env_allow_still_load(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text('[pipeline]\nrepo = "."\nenv_allow = ["STUDIO_*", "OMP_NUM_THREADS"]\n'
                 '[[stage]]\nname = "a"\ncommand = ["x"]\nenv_allow = ["FOO"]\n', encoding="utf-8")
    m = mf.load(p)
    assert m.env_allow == ("STUDIO_*", "OMP_NUM_THREADS") and m.stages[0].env_allow == ("FOO",)


def test_the_built_in_set_is_small_and_has_no_session_or_secret_names():
    env = {**SESSION_NOISE_A, **SESSION_NOISE_B, "PATH": "x", "HOME": "y", "OMP_NUM_THREADS": "3", "MUJOCO_GL": "egl",
           "STUDIO_GPU_LOCK_HELD": "z|n", "RENDER_QA_GPU_LOCK": "p", "STUDIO_PROFILE": "final"}
    assert keying.env_slice(env) == {"OMP_NUM_THREADS": "3", "MUJOCO_GL": "egl", "STUDIO_PROFILE": "final"}


# ---------------------------------------------------------------- N4: same-version reinstall and .pth / editable code

def _ascii_path(p: Path) -> Path:
    """A profile name with a non-ASCII letter breaks ANSI launchers on Windows (the venv python.exe cannot start
    from such a path), so the test venv is created through the 8.3 short form of its parent."""
    if os.name != "nt":
        return p
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024)
    return Path(buf.value) if 0 < n < 1024 else p


def _make_venv(tmp_path):
    d = _ascii_path(tmp_path) / "venvx"
    venv.create(d, with_pip=False, symlinks=False)
    py = d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    sp = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                        capture_output=True, text=True, timeout=120).stdout.strip()
    return py, Path(sp)


def _dist(sp: Path, name="edmod", version="1.1", record="a"):
    di = sp / f"{name}-{version}.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    (di / "RECORD").write_text(f"{name}.py,sha256={record},10\n", encoding="utf-8")


def test_same_version_reinstall_with_other_contents_changes_the_key(tmp_path):
    py, sp = _make_venv(tmp_path)
    _dist(sp, record="build-2")
    h1 = keying.python_probe(str(py))[0]
    assert keying.python_probe(str(py))[0] == h1
    _dist(sp, record="build-3")                                      # same name and version, other files
    assert keying.python_probe(str(py))[0] != h1


def test_stage_reruns_after_a_same_version_reinstall_in_its_venv(proj, capsys, tmp_path):
    py, sp = _make_venv(tmp_path)
    _dist(sp, record="build-2")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=[str(py), "stage.py", "--out", "{out:o}"],
                                                       outputs={"o": "out/s1.txt"}))
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    _dist(sp, record="build-3")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_pth_code_outside_the_repository_is_not_cacheable_unless_hashed(proj, capsys, tmp_path):
    py, sp = _make_venv(tmp_path)
    src = tmp_path / "editable_src"
    src.mkdir()
    (src / "edmod.py").write_text("X = 'ed-1'\n", encoding="utf-8")
    (sp / "edmod.pth").write_text(str(src) + "\n", encoding="utf-8")
    prog = [str(py), "stage.py", "--out", "{out:o}"]
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=prog, outputs={"o": "out/s1.txt"}))
    assert proj.run(capsys)[0] == 0
    row = proj.table()["stages"][0]
    assert row["cacheable"] is False and any(".pth" in n for n in row["notes"])
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=prog, outputs={"o": "out/s1.txt"},
                                                       extra="hash_undeclared = true"))
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    (src / "edmod.py").write_text("X = 'ed-2'\n", encoding="utf-8")   # the audit's case: editable source changed
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_editable_distribution_without_pth_is_found_through_direct_url(tmp_path):
    py, sp = _make_venv(tmp_path)
    src = tmp_path / "ed2"
    src.mkdir()
    _dist(sp, name="ed2mod", record="x")
    du = {"url": src.as_uri(), "dir_info": {"editable": True}}
    (sp / "ed2mod-1.1.dist-info" / "direct_url.json").write_text(json.dumps(du), encoding="utf-8")
    extra = keying.python_probe(str(py))[1]
    assert [os.path.normcase(os.path.normpath(e)) for e in extra] == [os.path.normcase(os.path.normpath(str(src)))]


# ---------------------------------------------------------------- N2: a copied nonce is not enough

HOLDER = textwrap.dedent('''
    import os, pathlib, subprocess, sys, time
    sys.path.insert(0, {src!r})
    from render_qa import gpu_lock as gl
    up, stop, child_out = sys.argv[1:4]
    with gl.gpu_lock("holder [{nonce}]", wait_s=0.05):
        env = dict(os.environ, STUDIO_GPU_LOCK_HELD=os.path.abspath(str(gl.gpu_lock_dir())) + "|{nonce}")
        r = subprocess.run([sys.executable, "-c", {probe!r}], env=env, capture_output=True, text=True)
        pathlib.Path(child_out).write_text(r.stdout.strip())
        pathlib.Path(up).write_text("up")
        while os.path.exists(stop):
            time.sleep(0.05)
''')
PROBE = "import sys; sys.path.insert(0, %r); from render_qa import gpu_lock as gl; print(gl.held_by_ancestor())" % SRC
NONCE = "0123456789ab"


def test_nonce_copied_from_owner_json_does_not_let_an_unrelated_process_in(proj, tmp_path):
    up, stop, child_out = tmp_path / "up", tmp_path / "stop", tmp_path / "child_out"
    stop.write_text("x")
    script = tmp_path / "holder.py"
    script.write_text(HOLDER.format(src=SRC, nonce=NONCE, probe=PROBE), encoding="utf-8")
    holder = subprocess.Popen([CHILD_PY, str(script), str(up), str(stop), str(child_out)], stderr=subprocess.PIPE, text=True)
    try:
        wait_for(lambda: up.exists(), "the holder to take the lock")
        assert child_out.read_text() == "True"                      # a real descendant of the holder passes
        owner = json.loads((gl.gpu_lock_dir() / "owner.json").read_text(encoding="utf-8"))
        nonce = owner["owner"].rsplit("[", 1)[1].rstrip("]")        # what any local process can read
        env = dict(os.environ, STUDIO_GPU_LOCK_HELD=f"{os.path.abspath(str(gl.gpu_lock_dir()))}|{nonce}")
        r = subprocess.run([CHILD_PY, "-c", PROBE], env=env, capture_output=True, text=True, timeout=60)
        assert r.stdout.strip() == "False", r.stdout + r.stderr    # the test process is not a descendant
        code = ("import sys; sys.path.insert(0, %r); from render_qa import gpu_run; "
                "sys.exit(gpu_run.main(['--owner', 'thief', '--wait', '0.2', '--max-wait', '1.5', '--', %r, '-c', 'print(1)']))"
                % (SRC, CHILD_PY))
        t0 = time.monotonic()
        r = subprocess.run([CHILD_PY, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 75 and time.monotonic() - t0 < 30, r.stdout + r.stderr
    finally:
        stop.unlink(missing_ok=True)
        holder.communicate(timeout=60)


def test_descends_from_needs_the_same_start_time(monkeypatch):
    import psutil
    me = psutil.Process()
    parent = me.parent()
    rec = {"pid": parent.pid, "create_time": parent.create_time()}
    assert gl.descends_from(rec) is True
    assert gl.descends_from({"pid": parent.pid, "create_time": parent.create_time() + 500}) is False   # reused pid
    assert gl.descends_from({"pid": 99999999}) is False
    assert gl.descends_from({"pid": os.getpid()}) is False         # a process is not its own ancestor
    assert gl.descends_from({"pid": 1, "tree": [rec]}) is True      # a recorded tree process counts


# ---------------------------------------------------------------- N3: nesting works in every order

def _engine_gpu_run_cmd(inner: list[str], max_wait=25):
    code = ("import sys; sys.path.insert(0, %r); from render_qa import gpu_run; "
            "sys.exit(gpu_run.main(['--owner', 'outer', '--wait', '0.2', '--max-wait', '%s', '--', *%r]))"
            % (SRC, max_wait, inner))
    return [CHILD_PY, "-c", code]


def _replica(tmp_path):
    from test_pipeline_audit import STUDIO_REPLICA
    f = tmp_path / "gpu_lock_run_replica.py"
    f.write_text(STUDIO_REPLICA, encoding="utf-8")
    return f


def test_engine_gpu_run_exports_the_contract_and_a_studio_style_wrapper_below_it_does_not_wait(proj, tmp_path):
    replica = _replica(tmp_path)
    lock = os.environ["RENDER_QA_GPU_LOCK"]
    cmd = _engine_gpu_run_cmd([CHILD_PY, str(replica), lock, "studio", "--", CHILD_PY, "-c", "print('inner ran')"])
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "inner ran" in r.stdout, r.stdout + r.stderr
    assert time.monotonic() - t0 < 25 and "REPLICA" not in r.stderr
    assert not gl.gpu_lock_dir().exists()


def test_engine_gpu_run_inside_engine_gpu_run_does_not_wait(tmp_path):
    inner = _engine_gpu_run_cmd([CHILD_PY, "-c", "print('innermost')"], max_wait=5)
    t0 = time.monotonic()
    r = subprocess.run(_engine_gpu_run_cmd(inner), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "innermost" in r.stdout, r.stdout + r.stderr
    assert "held by a parent process" in r.stderr and time.monotonic() - t0 < 25
    assert "lock released" in r.stderr and "stays with the parent" in r.stderr     # honest pass-through log
    assert not gl.gpu_lock_dir().exists()


def test_pipeline_run_with_a_gpu_stage_below_engine_gpu_run_does_not_wait(proj, tmp_path):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"},
                                                       count=False, extra='lock = "gpu"\ntimeout_s = 60'))
    code = "import sys; sys.path.insert(0, %r); from render_qa.pipeline.cli import main; sys.exit(main([%r, '--lock-wait', '0.2']))" % (
        SRC, str(proj.manifest_path))
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    t0 = time.monotonic()
    r = subprocess.run(_engine_gpu_run_cmd([CHILD_PY, "-c", code]), capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert proj.statuses() == {"s1": "PASS"} and time.monotonic() - t0 < 60
    assert "held by a parent process" in r.stderr
    assert not gl.gpu_lock_dir().exists()


# ---------------------------------------------------------------- minors of round 2

def test_directory_with_tracked_and_ignored_files_is_not_a_cache_hit_after_the_ignored_one_changes(proj, capsys):
    d = proj.root / "mixed"
    d.mkdir()
    (d / "a.txt").write_text("tracked", encoding="utf-8")
    (proj.root / ".gitignore").write_text("ignored/\npipeline.toml\n*.npz\n", encoding="utf-8")
    git(proj.root, "add", ".")
    git(proj.root, "commit", "-q", "-m", "mixed")
    (d / "big.npz").write_text("v1", encoding="utf-8")              # ignored, in the same directory as a tracked file
    proj.write(single(proj, args=["--text", str(d)]))
    assert proj.run(capsys)[0] == 0
    (d / "big.npz").write_text("v2", encoding="utf-8")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"} and proj.runs("s1") == 2
    assert proj.table()["stages"][0]["cacheable"] is False


def test_the_stage_runs_and_is_keyed_by_the_file_found_on_the_childs_path(proj, capsys, tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    copy = first / Path(PY).name
    shutil.copy2(PY, copy)
    cfg = Path(PY).parent.parent / "pyvenv.cfg"
    if cfg.exists():
        shutil.copy2(cfg, first.parent / "pyvenv.cfg")
        shutil.copy2(cfg, first / "pyvenv.cfg")
    with open(copy, "ab") as f:                                       # different bytes than the interpreter in PATH
        f.write(b"\0")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage(
        "s1", prog=[Path(PY).name, "stage.py", "--out", "{out:o}"], outputs={"o": "out/s1.txt"},
        env={"PATH": str(first) + os.pathsep + str(Path(PY).parent)}))
    code, out, err = proj.run(capsys)
    if code != 0:
        pytest.skip("a copied interpreter cannot run here")
    rec = json.loads((proj.root / ".pipeline" / "stages" / "s1" / "run.json").read_text(encoding="utf-8"))
    key = "exe/" + Path(PY).name.lower()
    assert rec["implicit"][key] == hashlib.sha256(copy.read_bytes()).hexdigest()    # the file that was on the path
    assert rec["implicit"][key] != hashlib.sha256(Path(PY).read_bytes()).hexdigest()


def test_old_stale_leftovers_are_moved_aside_not_deleted(proj, capsys):
    proj.write(proj.chain(1))
    assert proj.run(capsys)[0] == 0
    old = proj.root / ".pipeline" / "stale" / "s1"
    old.mkdir(parents=True)
    (old / "leftover.txt").write_text("keep", encoding="utf-8")
    (proj.root / "data" / "a.txt").write_text("changed", encoding="utf-8")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    kept = list((proj.root / ".pipeline" / "_eski").glob("s1-*/leftover.txt"))
    assert len(kept) == 1 and kept[0].read_text() == "keep" and not old.exists()


def test_lock_files_nobody_touched_for_a_month_are_moved_to_eski(tmp_path):
    ldir = tmp_path / "pipeline-locks"
    ldir.mkdir()
    oldf, newf = ldir / "old.lock", ldir / "new.lock"
    oldf.write_text("")
    newf.write_text("")
    month = time.time() - 40 * 86400
    os.utime(oldf, (month, month))
    runner._prune_lock_files(ldir)
    assert not oldf.exists() and newf.exists() and len(list((ldir / "_eski").glob("old.lock.*"))) == 1


def test_a_held_old_lock_file_is_left_alone(tmp_path):
    ldir = tmp_path / "pipeline-locks"
    ldir.mkdir()
    f = ldir / "held.lock"
    f.write_text("")
    month = time.time() - 40 * 86400
    os.utime(f, (month, month))
    with runner._file_locks([f], "x"):
        runner._prune_lock_files(ldir)
        assert f.exists()


def test_mask_hides_the_whole_home_subtree(monkeypatch, tmp_path):
    from render_qa.pipeline.mask import mask
    home = tmp_path / "home_dir" / "alexanderq"
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    deep = home / "AppData" / "Local" / "Temp" / "claude" / "session-1234" / "file.json"
    m = mask(f"cannot read {deep} now")
    assert m == "cannot read ~/file.json now", m
    assert mask(f"in {home}") == "in ~"
    assert "session-1234" not in mask(f"'{deep}' failed")
