"""Regression tests for the independent audit of pipeline-run (PR #48): every case the audit reproduced.

Blockers: --resume / --from trusting stale results, a directory token bypassing the cache-key rules, a nested GPU
lock waiting on itself. Majors: the environment and interpreter in the key, outputs outside the project, path
masking. Minors: dry run, names and timeouts, crashes, two work directories on the same outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from pipeline_helpers import CHILD_PY, PY, SRC, STAGE_PY, Proj, git, start
from render_qa import gpu_lock as gl
from render_qa.pipeline import keying, manifest as mf


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


def commit_code_fix(proj):
    (proj.root / "stage.py").write_text(STAGE_PY + "\n# a committed fix\n", encoding="utf-8")
    git(proj.root, "add", "stage.py")
    git(proj.root, "commit", "-q", "-m", "fix")


def single(proj, extra="", args=None, **kw):
    """One stage that writes out/s1.txt; ``args`` are extra command words."""
    return '[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", *(args or [])],
                                                  outputs={"o": "out/s1.txt"}, extra=extra, **kw)


def wait_for(pred, what, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def all_files_text(proj) -> str:
    root = proj.root / ".pipeline"
    return "\n".join(p.read_text(encoding="utf-8") for p in (root / "table.md", root / "table.json",
                                                              root / "gate-result.json"))


# ---------------------------------------------------------------- blocker 1: --resume and --from are key-checked

def test_resume_after_a_committed_code_fix_reruns_every_stage(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    commit_code_fix(proj)
    code, out, err = proj.run(capsys, "--resume")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS", "s3": "PASS"}
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [2, 2, 2]


def test_resume_after_an_uncommitted_change_reruns_and_is_preliminary(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    (proj.root / "stage.py").write_text(STAGE_PY + "\n# dirty\n", encoding="utf-8")
    code, out, err = proj.run(capsys, "--resume")
    assert code == 0 and proj.statuses() == {"s1": "PASS", "s2": "PASS"}
    assert proj.table()["stages"][0]["preliminary"] is True


@pytest.mark.parametrize("name,value", [("OMP_NUM_THREADS", "7"), ("MUJOCO_GL", "egl"), ("RENDER_BACKEND", "cuda")])
def test_resume_after_an_environment_change_reruns(proj, capsys, monkeypatch, name, value):
    proj.write(proj.chain(2))
    monkeypatch.delenv(name, raising=False)
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv(name, value)
    code, out, err = proj.run(capsys, "--resume")
    assert code == 0 and proj.statuses() == {"s1": "PASS", "s2": "PASS"}
    assert [proj.runs(s) for s in ("s1", "s2")] == [2, 2]


def test_resume_is_never_weaker_than_a_plain_run(proj, capsys, monkeypatch):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys, "--resume")[0] == 0 and proj.statuses() == {"s1": "CACHE", "s2": "CACHE", "s3": "CACHE"}
    monkeypatch.setenv("RENDER_BACKEND", "x")
    resumed = proj.run(capsys, "--resume")[0], proj.statuses()
    monkeypatch.setenv("RENDER_BACKEND", "y")
    plain = proj.run(capsys)[0], proj.statuses()
    assert resumed == plain == (0, {"s1": "PASS", "s2": "PASS", "s3": "PASS"})


def test_from_with_a_stale_upstream_stage_is_a_usage_error_and_runs_nothing(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    (proj.root / "data" / "a.txt").write_text("changed", encoding="utf-8")
    code, out, err = proj.run(capsys, "--from", "s2")
    assert code == 2 and "stale upstream" in err and "s1" in err
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]
    assert proj.out("s3.txt").read_text() == "alpha[s1][s2][s3]"          # nothing was touched


def test_from_after_an_environment_change_or_a_code_fix_is_stale_too(proj, capsys, monkeypatch):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("MUJOCO_GL", "egl")
    assert proj.run(capsys, "--from", "s3")[0] == 2
    monkeypatch.delenv("MUJOCO_GL")
    commit_code_fix(proj)
    code, out, err = proj.run(capsys, "--only", "s2")
    assert code == 2 and "stale upstream" in err
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]


def test_from_with_a_current_upstream_still_works(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    code, out, err = proj.run(capsys, "--from", "s2")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "SKIP", "s2": "CACHE", "s3": "CACHE"}
    assert proj.run(capsys, "--from", "s2", "--no-cache")[0] == 0
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 2, 2]


# ---------------------------------------------------------------- blocker 2: a directory token is not a bypass

def _data_dir(proj, content="v1"):
    d = proj.root / "ignored" / "data"                      # git-ignored: not in the source-tree hash
    d.mkdir(parents=True, exist_ok=True)
    (d / "big.npz").write_text(content, encoding="utf-8")
    return d


def test_directory_token_makes_the_stage_uncacheable_and_always_runs(proj, capsys):
    d = _data_dir(proj)
    proj.write(single(proj, args=["--text", str(d)]))
    assert proj.run(capsys)[0] == 0
    row = proj.table()["stages"][0]
    assert row["cacheable"] is False and any("directory" in n for n in row["notes"])
    (d / "big.npz").write_text("v2", encoding="utf-8")                # the audit's case: ignored data changes
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.runs("s1") == 2
    assert proj.run(capsys)[0] == 0 and proj.runs("s1") == 3           # never a stale hit


def test_directory_token_with_a_declared_whole_tree_hash_is_cached_until_any_file_changes(proj, capsys):
    d = _data_dir(proj)
    proj.write(single(proj, "hash_undeclared = true", args=["--text", str(d)]))
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    (d / "big.npz").write_text("v2", encoding="utf-8")                # ignored file inside the tree
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    (d / "new.bin").write_text("x", encoding="utf-8")                 # a new file
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


def test_pythonpath_outside_the_repositories_is_uncacheable_unless_hashed(proj, capsys, monkeypatch):
    lib = proj.side / "lib"
    lib.mkdir()
    (lib / "helper.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(lib))
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    row = proj.table()["stages"][0]
    assert row["cacheable"] is False and any("PYTHONPATH" in n for n in row["notes"])
    proj.write(single(proj, "hash_undeclared = true"))
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    (lib / "helper.py").write_text("X = 2\n", encoding="utf-8")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_pythonpath_inside_the_repository_is_keyed_by_value(proj, capsys, monkeypatch):
    (proj.root / "lib").mkdir()
    (proj.root / "lib2").mkdir()
    for d in ("lib", "lib2"):
        (proj.root / d / "m.py").write_text("X = 1\n", encoding="utf-8")
    git(proj.root, "add", ".")
    git(proj.root, "commit", "-q", "-m", "libs")
    proj.write(single(proj))
    monkeypatch.setenv("PYTHONPATH", str(proj.root / "lib"))
    assert proj.run(capsys)[0] == 0 and proj.table()["stages"][0]["cacheable"] is True
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    monkeypatch.setenv("PYTHONPATH", str(proj.root / "lib2"))        # another module path is another environment
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


# ---------------------------------------------------------------- blocker 3: nested GPU lock

# A replica of the studio contract (blender/gpu_lock_run.py): held_here() decides from the environment and the
# owner file of the lock, nothing from this engine.
STUDIO_REPLICA = textwrap.dedent('''
    import json, os, subprocess, sys
    lock, rest = sys.argv[1], sys.argv[4:]
    def norm(p):
        p = os.path.abspath(p)
        return p.lower() if os.name == "nt" else p
    v = os.environ.get("STUDIO_GPU_LOCK_HELD", "")
    held = False
    if "|" in v:
        d, nonce = v.rsplit("|", 1)
        if nonce and norm(d) == norm(lock):
            o = json.load(open(os.path.join(lock, "owner.json"), encoding="utf-8"))
            held = "[" + nonce + "]" in str(o.get("owner", ""))
    if not held:
        print("REPLICA: lock is NOT held by an ancestor", file=sys.stderr)
        sys.exit(75)
    sys.exit(subprocess.run(rest).returncode)
''')


def _gpu_stage(proj, prog, timeout=20):
    return '[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=prog, outputs={"o": "out/s1.txt"}, count=False,
                                                  extra=f'lock = "gpu"\ntimeout_s = {timeout}')


def _inner_writer():
    return [PY, "-c", "import pathlib; pathlib.Path('out').mkdir(exist_ok=True); "
                      "pathlib.Path('out/s1.txt').write_text('ok')"]


def test_stage_child_that_follows_the_studio_contract_does_not_wait_on_the_pipelines_lock(proj, capsys):
    replica = proj.side / "gpu_lock_run_replica.py"
    replica.write_text(STUDIO_REPLICA, encoding="utf-8")
    lock = os.environ["RENDER_QA_GPU_LOCK"]
    inner = _inner_writer()
    # the stage writes out/s1.txt straight away: no {out:} placeholder, so the stage is non-atomic
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage(
        "s1", prog=[CHILD_PY, str(replica), lock, "stage", "--", *inner], outputs={"o": "out/s1.txt"}, count=False,
        extra='lock = "gpu"\natomic = false\ntimeout_s = 30\nhash_undeclared = true'))
    t0 = time.monotonic()
    code, out, err = proj.run(capsys, "--lock-wait", "0.2")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS"} and time.monotonic() - t0 < 20
    assert (proj.root / "out" / "s1.txt").read_text() == "ok"
    assert not gl.gpu_lock_dir().exists()


def test_engine_gpu_run_child_does_not_wait_on_the_pipelines_lock(proj, capsys):
    inner = _inner_writer()
    code_text = ("import sys; sys.path.insert(0, " + repr(SRC) + "); from render_qa import gpu_run; "
                 "sys.exit(gpu_run.main(['--owner', 'child', '--wait', '5', '--max-wait', '8', '--', *" + repr(inner) + "]))")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage(
        "s1", prog=[CHILD_PY, "-c", code_text], outputs={"o": "out/s1.txt"}, count=False,
        extra='lock = "gpu"\natomic = false\ntimeout_s = 30\nhash_undeclared = true'))
    t0 = time.monotonic()
    code, out, err = proj.run(capsys, "--lock-wait", "0.2")
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS"} and time.monotonic() - t0 < 25
    log = (proj.root / ".pipeline" / "logs" / "s1.log").read_text(encoding="utf-8", errors="replace")
    assert "held by a parent" in log and "rc 75" not in log
    assert not gl.gpu_lock_dir().exists()


def test_without_the_contract_a_nested_child_would_still_wait(proj, capsys, monkeypatch):
    # guard for the tests above: a child that is NOT told about the lock must not be let through
    monkeypatch.setenv("STUDIO_GPU_LOCK_HELD", "somewhere/else|abc")
    assert gl.held_by_ancestor() is False
    monkeypatch.setenv("STUDIO_GPU_LOCK_HELD", f"{gl.gpu_lock_dir()}|abc")
    assert gl.held_by_ancestor() is False                              # nobody holds it
    with gl.gpu_lock("tester [abc]", wait_s=0.05):
        # the holder itself is not its own descendant; the child cases are in test_pipeline_audit2.py
        assert gl.held_by_ancestor() is False
        monkeypatch.setenv("STUDIO_GPU_LOCK_HELD", f"{gl.gpu_lock_dir()}|zzz")
        assert gl.held_by_ancestor() is False                          # wrong nonce


@pytest.mark.skipif(not os.environ.get("STUDIO_GPU_LOCK_RUN"), reason="STUDIO_GPU_LOCK_RUN (studio gpu_lock_run.py) not set")
def test_real_studio_gpu_lock_run_as_a_stage_child(proj, capsys, monkeypatch):
    monkeypatch.setenv("VIDEO_RENDER_QA", str(Path(SRC).parents[1]))
    lock = os.environ["RENDER_QA_GPU_LOCK"]
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage(
        "s1", prog=[CHILD_PY, "-I", os.environ["STUDIO_GPU_LOCK_RUN"], lock, "studio", "--", *_inner_writer()],
        outputs={"o": "out/s1.txt"}, count=False, extra='lock = "gpu"\natomic = false\ntimeout_s = 40\nhash_undeclared = true'))
    t0 = time.monotonic()
    code, out, err = proj.run(capsys, "--lock-wait", "0.2")
    assert code == 0, out + err
    assert time.monotonic() - t0 < 35


# ---------------------------------------------------------------- major: the whole environment is keyed

def test_built_in_backend_variable_changes_the_key(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("RENDER_BACKEND", "cuda")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


def test_env_ignore_removes_a_built_in_variable_from_the_key(proj, capsys, monkeypatch):
    proj.write(single(proj, 'env_ignore = ["MUJOCO_*"]'))
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    assert proj.run(capsys)[0] == 0
    monkeypatch.setenv("MUJOCO_GL", "egl")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    monkeypatch.setenv("OMP_NUM_THREADS", "9")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_the_env_slice_hashes_values_and_distinguishes_unset_from_empty():
    d = ("A",)
    a = keying.env_slice({"A": "1"}, (), (), d)
    assert a == keying.env_slice({"A": "1", "SHLVL": "3", "PWD": "x"}, (), (), d)
    assert a != keying.env_slice({"A": "2"}, (), (), d) and a != keying.env_slice({"A": ""}, (), (), d)
    assert a != keying.env_slice({}, (), (), d)


# ---------------------------------------------------------------- major: the interpreter as it will actually run

def test_bare_program_name_is_resolved_with_the_childs_path_not_the_parents(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for d in (first, second):
        d.mkdir()
        shutil.copy2(PY, d / Path(PY).name)
    base = tmp_path / "cwd"
    base.mkdir()
    name = Path(PY).name
    env = {"PATH": os.pathsep.join([str(first), str(second)]), "PATHEXT": os.environ.get("PATHEXT", ".EXE")}
    assert Path(keying.resolve_program(name, env, base)) == first / name
    env["PATH"] = str(second)
    assert Path(keying.resolve_program(name, env, base)) == second / name
    assert keying.resolve_program("no-such-program-xyz", env, base) is None


def test_the_stage_runs_the_file_that_was_measured(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=[Path(PY).name, "stage.py", "--out", "{out:o}"],
                                                       outputs={"o": "out/s1.txt"},
                                                       env={"PATH": str(Path(PY).parent)}))
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    rec = json.loads((proj.root / ".pipeline" / "stages" / "s1" / "run.json").read_text(encoding="utf-8"))
    assert any(k.startswith("exe/") for k in rec["implicit"])


def test_package_change_in_the_stage_environment_changes_the_key(proj, capsys, monkeypatch):
    seen = {"v": "1" * 64}
    monkeypatch.setattr(keying, "python_probe", lambda exe, env=None: (seen["v"], [], []))
    # the simulated upgrade is also what the independent recount (B5, #58) must see
    monkeypatch.setattr(keying, "fresh_dist_hash", lambda exe, env=None: seen["v"])
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    seen["v"] = "2" * 64                                               # a package was upgraded in the stage venv
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    rec = json.loads((proj.root / ".pipeline" / "stages" / "s1" / "run.json").read_text(encoding="utf-8"))
    assert any(k.startswith("pydists/") for k in rec["implicit"])


def test_python_distributions_is_stable_and_a_failing_interpreter_query_is_not_cacheable(proj, capsys, monkeypatch):
    assert keying.python_distributions(PY) == keying.python_distributions(PY) and len(keying.python_distributions(PY)) == 64

    def boom(exe, env=None):
        raise OSError("cannot ask")
    monkeypatch.setattr(keying, "python_probe", boom)
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    row = proj.table()["stages"][0]
    assert row["cacheable"] is False and any("installed packages" in n for n in row["notes"])


# ---------------------------------------------------------------- major: nothing outside the project, nothing deleted

def test_output_outside_the_project_is_refused_with_exit_2_and_touches_nothing(proj, capsys):
    victim = proj.side / "precious.txt"
    victim.write_text("keep me", encoding="utf-8")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": str(victim)}))
    code, out, err = proj.run(capsys)
    assert code == 2 and "outside" in err
    assert victim.read_text(encoding="utf-8") == "keep me" and proj.runs("s1") == 0


def test_relative_escape_out_of_the_project_is_refused_too(proj, capsys):
    outside = proj.root.parent / "escaped.txt"
    outside.write_text("keep me", encoding="utf-8")
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "../escaped.txt"}))
    code, out, err = proj.run(capsys)
    assert code == 2 and outside.read_text(encoding="utf-8") == "keep me"


def test_a_failing_rerun_moves_the_old_output_to_stale_instead_of_deleting_it(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    (proj.root / "data" / "a.txt").write_text("changed", encoding="utf-8")
    proj.write(proj.chain(2, fail_at=2))
    assert proj.run(capsys)[0] == 1
    assert not proj.out("s2.txt").exists()                              # not left looking current
    kept = list((proj.root / ".pipeline" / "stale" / "s2").glob("s2.txt.*"))
    assert len(kept) == 1 and kept[0].read_text() == "alpha[s1][s2]"     # the old bytes are still there


def test_a_file_that_the_pipeline_did_not_make_is_never_deleted(proj, capsys):
    stray = proj.root / "out" / "s1.txt.keep"
    stray.parent.mkdir()
    stray.write_text("mine", encoding="utf-8")
    proj.write(single(proj))
    assert proj.run(capsys)[0] == 0
    assert stray.read_text() == "mine"


# ---------------------------------------------------------------- major: no machine-specific paths in the table files

@pytest.fixture
def fake_home(proj, monkeypatch):
    home = proj.side / "Users" / "alexanderq"
    (home / "state").mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERNAME", "alexanderq")
    monkeypatch.setenv("USER", "alexanderq")
    monkeypatch.setenv("LOGNAME", "alexanderq")
    return home


def test_program_not_found_does_not_leak_the_home_directory_or_user_name(proj, capsys, fake_home):
    missing = fake_home / "tools" / "nope.exe"
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=[str(missing), "x"], outputs={"o": "out/s1.txt"}, count=False,
                                                       extra="atomic = false"))
    code, out, err = proj.run(capsys)
    assert code == 1
    text = all_files_text(proj) + out
    assert "alexanderq" not in text and "Users" not in text
    assert "nope.exe" in text                                            # the useful part stays


def test_lock_timeout_does_not_leak_the_home_directory(proj, capsys, fake_home, monkeypatch):
    monkeypatch.setenv("RENDER_QA_GPU_LOCK", str(fake_home / "state" / "gpu.lock"))
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"},
                                                       count=False, extra='lock = "gpu"'))
    started, release = threading.Event(), threading.Event()

    def hold():
        with gl.gpu_lock("someone else", wait_s=0.05):
            started.set()
            release.wait(30)
    t = threading.Thread(target=hold)
    t.start()
    assert started.wait(30)
    try:
        code, out, err = proj.run(capsys, "--lock-wait", "0.1", "--lock-max-wait", "0.5")
    finally:
        release.set()
        t.join(30)
    assert code == 1 and proj.statuses() == {"s1": "NOTM"}
    assert "GPU lock not acquired" in out
    text = all_files_text(proj) + out
    assert "alexanderq" not in text and "Users" not in text


def test_publish_error_does_not_leak_the_home_directory(proj, capsys, fake_home, monkeypatch):
    from render_qa.pipeline import atomic

    real = atomic.replace_file

    def broken(src, dst):
        if Path(dst).name != "s1.txt":
            return real(src, dst)
        raise OSError(f"cannot move {fake_home / 'x' / 'y.txt'} to {fake_home / 'z'}")
    monkeypatch.setattr(atomic, "replace_file", broken)
    proj.write(single(proj))
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM"}
    text = all_files_text(proj) + out
    assert "alexanderq" not in text and "could not publish" in text


def test_mask_turns_home_into_tilde_and_other_absolute_paths_into_their_last_part():
    from render_qa.pipeline.mask import mask
    home = str(Path.home())
    m = mask(f"cannot open {home}{os.sep}data{os.sep}a.png")
    assert m.startswith("cannot open ~") and m.endswith("a.png") and Path(home).name not in m
    other = os.path.join(os.path.abspath(os.sep), "somewhere", "else", "b.txt")
    m = mask(f"read {other} failed")
    assert "somewhere" not in m and "b.txt" in m


# ---------------------------------------------------------------- minors

def test_dry_run_with_non_ascii_text_survives_a_cp1252_pipe(proj):
    proj.write('[pipeline]\nname = "caf\u00e9 \u65e5\u672c\u8a9e"\nrepo = "."\n' + proj.stage(
        "s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"}))
    p = start(proj, "--dry-run", env={"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    assert "Traceback" not in err and "WOULD-RUN" in out
    out.encode("ascii")


def test_dry_run_with_a_missing_program_exits_non_zero(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=["definitely-not-a-program-xyz"],
                                                       outputs={"o": "out/s1.txt"}, count=False,
                                                       extra="atomic = false"))
    code, out, err = proj.run(capsys, "--dry-run")
    assert code == 1 and "WOULD-NOTM" in out
    assert not (proj.root / ".pipeline").exists() or not (proj.root / ".pipeline" / "table.md").exists()


def _manifest_errors(tmp_path, body: str) -> list[str]:
    p = tmp_path / "m.toml"
    p.write_text(body, encoding="utf-8")
    with pytest.raises(mf.ManifestError) as e:
        mf.load(p)
    return e.value.errors


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-5", "0.0"])
def test_timeout_must_be_finite_and_positive(tmp_path, value):
    errs = _manifest_errors(tmp_path, f'[pipeline]\nrepo = "."\n[[stage]]\nname = "a"\ncommand = ["x"]\ntimeout_s = {value}\n')
    assert any("timeout_s" in e for e in errs), errs


@pytest.mark.parametrize("name", ["a.", "a ", "nul", "CON", "com1", "LPT9", "aux", "Prn"])
def test_windows_reserved_and_trailing_dot_or_space_names_are_rejected(tmp_path, name):
    errs = _manifest_errors(tmp_path, f'[pipeline]\nrepo = "."\n[[stage]]\nname = "{name}"\ncommand = ["x"]\n')
    assert errs, name


def test_a_python_crash_is_notm_not_fail(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=[PY, "-c", "raise RuntimeError('boom')"],
                                                       outputs={"o": "out/s1.txt"}, count=False,
                                                       extra="atomic = false"))
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "NOTM"}
    assert "crash" in proj.table()["stages"][0]["detail"].lower()


def test_a_plain_exit_1_is_still_a_fail(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", prog=[PY, "-c", "raise SystemExit(1)"],
                                                       outputs={"o": "out/s1.txt"}, count=False,
                                                       extra="atomic = false"))
    assert proj.run(capsys)[0] == 1 and proj.statuses() == {"s1": "FAIL"}


def test_two_work_directories_cannot_run_the_same_manifest_at_once(proj, capsys):
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}"], outputs={"o": "out/s1.txt"}, hold=True,
                                                       extra="timeout_s = 90"))
    proj.hold.write_text("x")
    p = start(proj, "--work", str(proj.side / "w1"))
    try:
        wait_for(lambda: proj.runs("s1") == 1, "the first run to start its stage")
        code, out, err = proj.run(capsys, "--work", str(proj.side / "w2"))
        assert code == 3 and "another pipeline-run" in err
        assert proj.runs("s1") == 1
    finally:
        proj.hold.unlink(missing_ok=True)
        p.communicate(timeout=60)
    assert p.returncode == 0
    assert proj.run(capsys, "--work", str(proj.side / "w2"))[0] == 0     # free again afterwards


def test_run_counts_make_the_wall_time_claim_without_a_clock(proj, capsys):
    proj.write(proj.chain(3))
    assert proj.run(capsys)[0] == 0
    assert proj.run(capsys)[0] == 0
    assert proj.statuses() == {"s1": "CACHE", "s2": "CACHE", "s3": "CACHE"}
    assert [proj.runs(s) for s in ("s1", "s2", "s3")] == [1, 1, 1]       # the second run started no stage process
    assert all(r["duration_s"] == 0 for r in proj.table()["stages"])
