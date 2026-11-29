"""provenance: run.json record, version asserts, git state, privacy, digest, CLI exit codes."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys

import pytest

from render_qa import gates, provenance

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")
H = "a" * 40
CLEAN = {"commit": H, "dirty": False, "tree_hash": "t1"}
NO_REPO = {"commit": None, "dirty": None, "tree_hash": None}


def _tools(**kw):
    t = dict.fromkeys(provenance.TOOL_KEYS)
    t.update(python="3.13.1", numpy="2.5.5", mujoco="4.0.1", ffmpeg="8.0", render_qa="0.1.0")
    t.update(kw)
    return t


def _running(tools=None, repos=None, errors=None, locks=None):
    return {"tools": tools or _tools(), "tool_notes": {}, "tool_errors": errors or {},
            "repos": repos or {"engine": dict(CLEAN)}, "locks": locks or {}}


def _rec(tmp_path, tools=None, repos=None, **kw):
    f = tmp_path / "clip.npz"
    f.write_bytes(b"abc")
    rec = provenance.collect({"clip.npz": f}, command=["tool", "--x"], repo=tmp_path, **kw)
    rec["tools"] = tools or _tools()
    rec["repos"] = repos or {"engine": dict(CLEAN)}
    rec["cacheable"] = provenance.is_cacheable(rec["repos"])
    rec["digest"] = provenance.digest(rec)
    return rec, f


def _by_id(doc):
    return {g["id"]: g for g in doc["gates"]}


def _st(doc):
    return {k: g["status"] for k, g in _by_id(doc).items()}


def _git(tmp_path, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                   capture_output=True)


def _repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (tmp_path / "f.py").write_text("1\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "c", "--no-gpg-sign")


# ---------------------------------------------------------------- gates with injected environments

def test_matching_environment_passes(tmp_path):
    rec, f = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    gates.validate(doc)
    assert _st(doc) == {"P01": "PASS", "P02": "PASS", "P03": "PASS", "P04": "PASS", "P05": "SKIP", "P06": "SKIP"}
    assert gates.exit_code(doc) == 0


def test_recorded_inputs_not_given_are_notm_not_skipped(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running())
    g = _by_id(doc)["P04"]
    assert g["status"] == "NOTM" and g["detail"] == {"not_checked": ["clip.npz"]}
    assert gates.exit_code(doc) == 1


def test_mujoco_mismatch_fails_exit_1(tmp_path):
    rec, f = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(mujoco="4.1.0")), inputs={"clip.npz": f})
    g = _by_id(doc)["P01"]
    assert g["status"] == "FAIL" and g["value"] == {"recorded": "4.0.1", "running": "4.1.0"}
    assert gates.exit_code(doc) == 1


def test_mujoco_not_measurable_is_notm_with_note(tmp_path):
    rec, f = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(mujoco=None)), inputs={"clip.npz": f})
    g = _by_id(doc)["P01"]
    assert g["status"] == "NOTM" and "--python" in g["detail"]["note"]
    assert gates.exit_code(doc) == 1
    rec2, _ = _rec(tmp_path, tools=_tools(mujoco=None))
    both = provenance.check(rec2, running=_running(_tools(mujoco=None)), inputs={"clip.npz": f})
    assert _by_id(both)["P01"]["status"] == "SKIP"
    one = provenance.check(rec2, running=_running(), inputs={"clip.npz": f})
    assert _by_id(one)["P01"]["status"] == "NOTM"


@pytest.mark.parametrize("rm,nm", [("unknown", "unknown"), ("4.0.1", "unknown"), ("", "4.0.1")])
def test_unknown_mujoco_version_never_passes(tmp_path, rm, nm):
    rec, f = _rec(tmp_path, tools=_tools(mujoco=rm))
    doc = provenance.check(rec, running=_running(_tools(mujoco=nm)), inputs={"clip.npz": f})
    assert _by_id(doc)["P01"]["status"] == "NOTM"


def test_other_tool_difference_warns_only(tmp_path):
    rec, f = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(numpy="2.6.0")), inputs={"clip.npz": f})
    g = _by_id(doc)["P02"]
    assert g["status"] == "WARN" and g["value"] == {"numpy": {"recorded": "2.5.5", "running": "2.6.0"}}
    assert gates.exit_code(doc) == 0


def test_requested_blender_that_fails_is_notm_not_pass(tmp_path):
    rec, f = _rec(tmp_path, tools=_tools(blender="5.2.0"))
    run = _running(errors={"blender": "blender: timed out after 20 s"})
    doc = provenance.check(rec, running=run, inputs={"clip.npz": f})
    g = _by_id(doc)["P02"]
    assert g["status"] == "NOTM" and "blender" in g["detail"]["unmeasured"]
    assert gates.exit_code(doc) == 1


def test_recorded_tool_not_measured_now_is_notm(tmp_path):
    rec, f = _rec(tmp_path, tools=_tools(blender="5.2.0"))
    doc = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    assert _by_id(doc)["P02"]["status"] == "NOTM"


def test_git_record_without_commit_is_notm_not_pass(tmp_path):
    """Blocker E1: the code version of the output cannot be verified."""
    rec, f = _rec(tmp_path, repos={"engine": dict(NO_REPO)})
    doc = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    g = _by_id(doc)["P03"]
    assert g["status"] == "NOTM"
    assert "cannot be verified" in g["detail"]["notes"]["engine"][0]
    assert gates.exit_code(doc) == 1


def test_git_running_without_repo_is_notm_and_no_repo_anywhere_is_skip(tmp_path):
    rec, f = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(repos={"engine": dict(NO_REPO)}), inputs={"clip.npz": f})
    assert _by_id(doc)["P03"]["status"] == "NOTM"
    rec2, _ = _rec(tmp_path, repos={"engine": dict(NO_REPO)})
    doc2 = provenance.check(rec2, running=_running(repos={"engine": dict(NO_REPO)}), inputs={"clip.npz": f})
    assert _by_id(doc2)["P03"]["status"] == "SKIP"  # same rule as P01: nothing on either side
    assert _by_id(doc2)["P01"]["status"] == "PASS"
    assert gates.exit_code(doc2) == 0


def test_git_dirty_other_commit_other_content_warn(tmp_path):
    rec, f = _rec(tmp_path)
    kw = {"inputs": {"clip.npz": f}}
    dirty = dict(CLEAN, dirty=True, tree_hash="t2")
    d1 = provenance.check(rec, running=_running(repos={"engine": dirty}), **kw)
    assert _by_id(d1)["P03"]["status"] == "WARN" and gates.exit_code(d1) == 0
    d2 = provenance.check(rec, running=_running(repos={"engine": dict(CLEAN, commit="b" * 40)}), **kw)
    assert _by_id(d2)["P03"]["status"] == "WARN"
    d3 = provenance.check(rec, running=_running(repos={"engine": dict(CLEAN, tree_hash="t9")}), **kw)
    assert "content differs" in _by_id(d3)["P03"]["detail"]["notes"]["engine"][0]
    rec_dirty, _ = _rec(tmp_path, repos={"engine": dirty})
    assert _by_id(provenance.check(rec_dirty, running=_running(repos={"engine": dirty}), **kw))["P03"]["status"] \
        == "WARN"


def test_studio_repo_recorded_but_not_given_is_notm(tmp_path):
    repos = {"engine": dict(CLEAN), "studio": dict(CLEAN, commit="c" * 40)}
    rec, f = _rec(tmp_path, repos=repos)
    doc = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    assert _by_id(doc)["P03"]["status"] == "NOTM"
    ok = provenance.check(rec, running=_running(repos=repos), inputs={"clip.npz": f})
    assert _by_id(ok)["P03"]["status"] == "PASS"


def test_input_and_output_hash_checks(tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"video")
    rec, f = _rec(tmp_path, outputs={"out.mp4": out})
    kw = {"running": _running(), "outputs": {"out.mp4": out}}
    assert _st(provenance.check(rec, inputs={"clip.npz": f}, **kw))["P05"] == "PASS"
    f.write_bytes(b"abd")
    bad = provenance.check(rec, inputs={"clip.npz": f}, **kw)
    assert _st(bad)["P04"] == "FAIL" and gates.exit_code(bad) == 1
    gone = provenance.check(rec, inputs={"clip.npz": tmp_path / "missing"}, **kw)
    assert _st(gone)["P04"] == "FAIL"
    unknown = provenance.check(rec, inputs={"other": f}, **kw)
    assert _st(unknown)["P04"] == "FAIL"
    out.write_bytes(b"changed")
    assert _st(provenance.check(rec, inputs={"clip.npz": f}, **kw))["P05"] == "FAIL"


def test_lock_file_gate(tmp_path):
    rec, f = _rec(tmp_path)
    rec["locks"] = {"uv.lock": "l1"}
    rec["digest"] = provenance.digest(rec)
    kw = {"inputs": {"clip.npz": f}}
    assert _st(provenance.check(rec, running=_running(locks={"uv.lock": "l1"}), **kw))["P06"] == "PASS"
    assert _st(provenance.check(rec, running=_running(locks={"uv.lock": "l2"}), **kw))["P06"] == "WARN"
    assert _st(provenance.check(rec, running=_running(), **kw))["P06"] == "NOTM"


# ---------------------------------------------------------------- names, privacy, digest

def test_names_are_normalised(tmp_path):
    f = tmp_path / "Clip.NPZ"
    f.write_bytes(b"1")
    assert list(provenance.parse_files([str(f)])) == ["clip.npz"]
    assert list(provenance.parse_files([f"Sub\\X.npz={f}"])) == ["sub/x.npz"]
    with pytest.raises(provenance.ProvenanceError):
        provenance.parse_files([str(f), f"CLIP.npz={f}"])
    for bad in (str(tmp_path / "y"), "/abs/y", "../up", ""):
        with pytest.raises(provenance.ProvenanceError):
            provenance.normalize_name(bad)


def test_command_has_no_absolute_paths(tmp_path):
    # real absolute paths of this OS (drive prefix and backslashes on Windows) plus a POSIX form
    root = tmp_path / "secretdir" / "job"
    f = tmp_path / "clip.npz"
    f.write_bytes(b"1")
    argv = [str(root / "tools" / "prov.py"), "record", "-i", str(root / "data" / "clip.npz"),
            "--blender=" + str(root / "bl" / "blender.exe"), "--artifact", "NAME=" + str(root / "o.mp4"),
            "--note", "/srv/job/x", "--x=/srv/job/data/y.bin", "-o", str(root / "run.json")]
    rec = provenance.collect({"clip.npz": f}, command=argv, repo=tmp_path)
    text = json.dumps(rec)
    # the drive prefix and every directory component are gone (generic stripping, nothing special-cased)
    leaks = [p for p in tmp_path.parts[1:]] + ["secretdir", "job", "/srv", "srv/"]
    if tmp_path.drive:
        leaks.append(tmp_path.drive)
    for leaked in leaks:
        assert leaked not in text, leaked
    assert "tools" not in json.dumps(rec["command"]) and "data" not in json.dumps(rec["command"])
    assert rec["command"][0] == "prov"
    assert rec["command"][1:] == ["record", "-i", "clip.npz", "--blender=blender.exe", "--artifact",
                                  "NAME=o.mp4", "--note", "<dir>", "--x=y.bin"]
    out = tmp_path / "run.json"
    provenance.write(out, rec)
    assert "secretdir" not in out.read_text(encoding="ascii")
    assert provenance.collect({}, command=argv, repo=tmp_path, no_command=True)["command"] == []


def test_default_command_is_sanitised_sys_argv(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "secretdir" / "run_stage.py"), "--n", "3"])
    rec = provenance.collect({}, repo=tmp_path)
    assert rec["command"] == ["run_stage", "--n", "3"]


@needs_git
def test_digest_is_a_safe_cache_key(tmp_path):
    _repo(tmp_path)
    f = tmp_path / "in.bin"
    f.write_bytes(b"x")

    def mk(command=("t",)):
        return provenance.collect({"in.bin": f}, repo=tmp_path, command=list(command))

    base = mk()
    # ignored files do not matter; the digest is stable
    (tmp_path / "x.log").write_text("noise\n", encoding="utf-8")
    again = mk()
    assert again["digest"] == base["digest"] and again["inputs"] == base["inputs"]
    assert base["cacheable"] is True
    # another command changes the digest
    assert mk(("t", "--fast"))["digest"] != base["digest"]
    # uncommitted edit of a tracked file: dirty flag and content are in the digest
    (tmp_path / "f.py").write_text("2\n", encoding="utf-8")
    edited = mk()
    assert edited["repos"]["engine"]["dirty"] is True and edited["digest"] != base["digest"]
    (tmp_path / "f.py").write_text("3\n", encoding="utf-8")
    assert mk()["digest"] != edited["digest"]  # same dirty flag, other content
    # a new untracked source file also changes it
    _git(tmp_path, "checkout", "f.py")
    assert mk()["digest"] == base["digest"]
    (tmp_path / "new.py").write_text("import os\n", encoding="utf-8")
    new = mk()
    assert new["repos"]["engine"]["dirty"] is True and new["digest"] != base["digest"]


def test_digest_ignores_kernel_release_and_timestamp(tmp_path):
    rec, _ = _rec(tmp_path)
    d = provenance.digest(rec)
    r2 = json.loads(json.dumps(rec))
    r2["platform"]["release"] = "99.0"
    r2["created"] = "2000-01-01T00:00:00+00:00"
    r2["tool_notes"] = {"x": "y"}
    assert provenance.digest(r2) == d


def test_digest_validated_on_read(tmp_path):
    rec, _ = _rec(tmp_path)
    out = tmp_path / "run.json"
    provenance.write(out, rec)
    assert provenance.read(out) == rec
    data = json.loads(out.read_text(encoding="utf-8"))
    data["inputs"]["clip.npz"] = "0" * 64
    out.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(provenance.ProvenanceError, match="digest"):
        provenance.read(out)


def test_write_lf_ascii_and_equal_bytes(tmp_path):
    rec, _ = _rec(tmp_path)
    out = tmp_path / "run.json"
    provenance.write(out, rec)
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    raw.decode("ascii")
    provenance.write(tmp_path / "run2.json", rec)
    assert (tmp_path / "run2.json").read_bytes() == raw


@pytest.mark.parametrize("mut", [
    lambda d: d.update(schema="run-provenance/9"),
    lambda d: d.pop("tools"),
    lambda d: d.update(repos={}),
    lambda d: d.update(inputs={"a": ""}),
])
def test_invalid_record_rejected(tmp_path, mut):
    rec, _ = _rec(tmp_path)
    mut(rec)
    with pytest.raises(provenance.ProvenanceError):
        provenance.validate_record(rec)


# ---------------------------------------------------------------- real measurements

def test_record_has_planned_fields_and_explicit_notes(tmp_path):
    rec, _ = _rec(tmp_path)
    real = provenance.collect({}, command=["t"], repo=tmp_path)
    assert set(real["tools"]) == set(provenance.TOOL_KEYS)
    assert real["tools"]["render_qa"] and real["tools"]["python"] == platform.python_version()
    for k, v in real["tools"].items():
        if v is None:
            assert real["tool_notes"][k]  # a null always comes with a reason
    assert "not requested" in real["tool_notes"]["blender"]
    assert set(real["platform"]) == {"system", "machine"}
    assert set(rec["repos"]) == {"engine"} and "outputs" in real and "locks" in real


def test_probe_python_reads_another_interpreter():
    d = provenance.probe_python(sys.executable)
    assert d["python"] == platform.python_version()
    assert d["mujoco"] == provenance.dist_version("mujoco")
    assert d["numpy"] == provenance.dist_version("numpy")
    tools, notes, errors = provenance.tool_versions(python=sys.executable)
    assert tools["mujoco"] == d["mujoco"] and not errors


def test_requested_tool_that_cannot_be_measured_is_an_error(tmp_path):
    missing = str(tmp_path / "no-such-blender")
    with pytest.raises(provenance.ToolProbeError):
        provenance.collect({}, command=["t"], repo=tmp_path, blender=missing)
    with pytest.raises(provenance.ToolProbeError):
        provenance.collect({}, command=["t"], repo=tmp_path, python=missing)
    tools, notes, errors = provenance.tool_versions(blender=missing)
    assert tools["blender"] is None and "blender" in errors and notes["blender"].startswith("unmeasured")


def test_probe_timeout_kills_the_tree():
    with pytest.raises(provenance.ToolProbeError, match="timed out"):
        provenance._probe([sys.executable, "-c", "import time; time.sleep(60)"], timeout=1)


# ---------------------------------------------------------------- real git

@needs_git
def test_git_state_real(tmp_path):
    _repo(tmp_path)
    clean = provenance.git_state(tmp_path)
    assert clean["dirty"] is False and len(clean["commit"]) == 40 and clean["tree_hash"]
    (tmp_path / "x.log").write_text("ignored\n", encoding="utf-8")
    assert provenance.git_state(tmp_path) == clean  # .gitignore is respected
    (tmp_path / "new.py").write_text("print(1)\n", encoding="utf-8")
    st = provenance.git_state(tmp_path)
    assert st["dirty"] is True and st["tree_hash"] != clean["tree_hash"]  # untracked source counts
    assert provenance.git_state(tmp_path, exclude=[tmp_path / "new.py"]) == clean  # excluded output path
    (tmp_path / ".pipeline").mkdir()
    (tmp_path / ".pipeline" / "state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "new.py").unlink()
    assert provenance.git_state(tmp_path) == clean  # pipeline state dir never counts
    (tmp_path / "f.py").write_text("2\n", encoding="utf-8")
    assert provenance.git_state(tmp_path)["dirty"] is True


@needs_git
def test_dirty_record_warns_and_locks_are_found(tmp_path):
    _repo(tmp_path)
    (tmp_path / "uv.lock").write_text("lock\n", encoding="utf-8")
    _git(tmp_path, "add", "uv.lock")
    _git(tmp_path, "commit", "-q", "-m", "l", "--no-gpg-sign")
    (tmp_path / "f.py").write_text("2\n", encoding="utf-8")
    rec = provenance.collect({}, command=["t"], repo=tmp_path)
    assert rec["locks"] == {"uv.lock": gates.sha256_file(tmp_path / "uv.lock")}
    assert rec["repos"]["engine"]["dirty"] is True
    run = provenance.measure_running(repo=tmp_path)
    doc = provenance.check(rec, running=run)
    assert _by_id(doc)["P03"]["status"] == "WARN" and _by_id(doc)["P06"]["status"] == "PASS"


@needs_git
def test_studio_repo_is_recorded_separately(tmp_path):
    eng, stu = tmp_path / "eng", tmp_path / "stu"
    for d in (eng, stu):
        d.mkdir()
        _repo(d)
    (stu / "g.py").write_text("2" + chr(10), encoding="utf-8")
    _git(stu, "add", "g.py")
    _git(stu, "commit", "-q", "-m", "g", "--no-gpg-sign")
    rec = provenance.collect({}, command=["t"], repo=eng, studio_repo=stu)
    assert set(rec["repos"]) == {"engine", "studio"}
    assert rec["repos"]["engine"]["commit"] != rec["repos"]["studio"]["commit"]


def test_no_git_repo_state(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert provenance.git_state(tmp_path) == NO_REPO
    assert provenance.collect({}, command=["t"], repo=tmp_path)["cacheable"] is False


# ---------------------------------------------------------------- CLI

def test_cli_record_check_and_exit_codes(tmp_path, capsys):
    f = tmp_path / "clip.npz"
    f.write_bytes(b"abc")
    run = tmp_path / "run.json"
    given = ["-i", str(f), "--repo", str(tmp_path)]
    assert provenance.main(["record", "-o", str(run), *given]) == 0
    rec = json.loads(run.read_text(encoding="utf-8"))
    assert rec["inputs"] == {"clip.npz": gates.sha256_file(f)}
    # main records the argv it was given (not sys.argv), without absolute paths or the run.json path
    assert rec["command"] == ["provenance", "record", "-i", "clip.npz", "--repo", "<dir>"]
    assert str(tmp_path.parent) not in run.read_text(encoding="utf-8")
    # a recorded MuJoCo that differs from the running one exits 1
    rec["tools"]["mujoco"] = "0.0.1-recorded"
    rec["digest"] = provenance.digest(rec)
    run.write_text(json.dumps(rec), encoding="utf-8")
    capsys.readouterr()
    code = provenance.main(["check", str(run), "--python", sys.executable, *given])
    doc = gates.loads(capsys.readouterr().out)
    if provenance.dist_version("mujoco"):
        assert _by_id(doc)["P01"]["status"] == "FAIL" and code == 1
    else:
        assert _by_id(doc)["P01"]["status"] == "NOTM" and code == 1


def test_cli_exit_codes_2_3_4(tmp_path, monkeypatch, capsys):
    f = tmp_path / "clip.npz"
    f.write_bytes(b"1")
    run = tmp_path / "run.json"
    assert provenance.main(["bogus"]) == gates.EXIT_USAGE
    assert provenance.main(["record", "-o", str(run), "-i", str(f), "-i", f"CLIP.npz={f}", "--repo", str(tmp_path)]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert provenance.main(["check", str(bad)]) == gates.EXIT_USAGE
    assert provenance.main(["check", str(tmp_path / "nope.json")]) == gates.EXIT_IO
    assert provenance.main(["record", "-o", str(run), "--repo", str(tmp_path),
                            "--blender", str(tmp_path / "no-blender")]) == gates.EXIT_IO
    assert not run.exists()  # a requested tool that cannot be measured writes nothing

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(provenance, "collect", boom)
    assert provenance.main(["record", "-o", str(run), "--repo", str(tmp_path)]) == gates.EXIT_INTERNAL


# ---------------------------------------------------------------- follow-ups (cache safety)

def _leaks(text, tmp_path):
    parts = [p for p in tmp_path.parts[1:]] + ["secretdir", "/srv", "srv/", "job"]
    if tmp_path.drive:
        parts.append(tmp_path.drive)
    return [p for p in parts if p in text]


def test_sanitiser_closes_attached_relative_and_uri_gaps(tmp_path):
    root = tmp_path / "secretdir" / "job"
    clip = str(root / "clip.npz")
    cases = [
        ("-i" + clip, "-iclip.npz"),
        ("-i/srv/job/secretdir/clip.npz", "-iclip.npz"),
        ("../../secretdir/job/clip.npz", "clip.npz"),
        ("--in=../../secretdir/clip.npz", "--in=clip.npz"),
        ("NAME=../../a/b.npz", "NAME=b.npz"),
        ("file:///srv/job/secretdir/clip.npz", "clip.npz"),
        (root.as_uri() + "/clip.npz", "clip.npz"),
        ("--src=" + root.as_uri() + "/clip.npz", "--src=clip.npz"),
        ("plain", "plain"), ("--n=3", "--n=3"), ("-n3", "-n3"), ("3.5", "3.5"),
    ]
    out = provenance.sanitize_command(["tool"] + [c for c, _ in cases])
    assert out == ["tool"] + [e for _, e in cases]
    assert not _leaks(json.dumps(out), tmp_path)
    # an attached -o is the run.json path: dropped like "-o PATH"
    assert provenance.sanitize_command(["tool", "-o" + clip, "-x"]) == ["tool", "-x"]


@pytest.mark.skipif(sys.platform != "win32", reason="drive-relative paths exist on Windows only (see #35)")
def test_sanitiser_drive_relative_paths(tmp_path):
    rel = tmp_path.drive + "secretdir" + os.sep + "clip.npz"  # drive letter + relative path
    bare = tmp_path.drive + "clip.npz"
    out = provenance.sanitize_command(["tool", rel, bare, "-i" + rel])
    assert out == ["tool", "clip.npz", "clip.npz", "-iclip.npz"]
    assert not _leaks(json.dumps(out), tmp_path)


def _cli_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _repo(repo)
    data = tmp_path / "clip.npz"
    data.write_bytes(b"abc")
    return repo, data


@needs_git
def test_check_excludes_the_run_json_it_reads(tmp_path, capsys):
    repo, data = _cli_repo(tmp_path)
    run, gate = repo / "run.json", repo / "gate.json"
    assert provenance.main(["record", "-o", str(run), "-i", str(data), "--repo", str(repo)]) == 0
    assert provenance.git_state(repo)["dirty"] is True  # control: untracked run.json counts when not excluded
    capsys.readouterr()
    provenance.main(["check", str(run), "-i", str(data), "--repo", str(repo), "--out", str(gate)])
    doc = gates.loads(capsys.readouterr().out)
    assert _by_id(doc)["P03"]["status"] == "PASS"
    assert not _by_id(doc)["P03"]["detail"]


@needs_git
def test_outputs_inside_the_repo_do_not_change_the_key(tmp_path, capsys):
    repo, data = _cli_repo(tmp_path)
    out = repo / "out.bin"
    before = provenance.collect({"in": data}, command=["t"], repo=repo, exclude=[out])
    out.write_bytes(b"video")  # the stage writes its output into the repository
    after = provenance.collect({"in": data}, outputs={"out.bin": out}, command=["t"], repo=repo)
    assert after["repos"]["engine"]["dirty"] is False
    assert after["digest"] == before["digest"] and after["outputs"] == {"out.bin": gates.sha256_file(out)}
    control = provenance.collect({"in": data}, command=["t"], repo=repo)  # output not declared: dirty
    assert control["repos"]["engine"]["dirty"] is True and control["digest"] != before["digest"]
    # CLI: record and check with --artifact leave P03 clean
    run = tmp_path / "run.json"
    args = ["-i", str(data), "--artifact", str(out), "--repo", str(repo)]
    assert provenance.main(["record", "-o", str(run), *args]) == 0
    capsys.readouterr()
    provenance.main(["check", str(run), *args])
    doc = gates.loads(capsys.readouterr().out)
    assert _by_id(doc)["P03"]["status"] == "PASS" and _by_id(doc)["P05"]["status"] == "PASS"


def test_cacheable_is_covered_by_the_digest_and_validated(tmp_path):
    rec, _ = _rec(tmp_path)
    assert rec["cacheable"] is True
    bad = dict(rec, cacheable=False)
    with pytest.raises(provenance.ProvenanceError, match="cacheable"):
        provenance.validate_record(bad)
    assert provenance.digest(dict(rec, cacheable=False)) != provenance.digest(rec)
    nohash = {"engine": dict(CLEAN, tree_hash=None)}
    rec2, _ = _rec(tmp_path, repos=nohash)
    rec2["cacheable"] = provenance.is_cacheable(rec2["repos"])
    rec2["digest"] = provenance.digest(rec2)
    assert rec2["cacheable"] is False and provenance.validate_record(rec2)


def test_missing_tree_hash_never_passes(tmp_path):
    nohash = {"engine": dict(CLEAN, tree_hash=None)}
    rec, f = _rec(tmp_path, repos=nohash)
    rec["cacheable"] = provenance.is_cacheable(rec["repos"])
    rec["digest"] = provenance.digest(rec)
    both = provenance.check(rec, running=_running(repos=nohash), inputs={"clip.npz": f})
    assert _by_id(both)["P03"]["status"] == "NOTM" and gates.exit_code(both) == 1
    one = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    assert _by_id(one)["P03"]["status"] == "NOTM"


def test_kill_tree_is_imported_by_its_public_name():
    from render_qa import blender_run
    assert provenance.kill_tree is blender_run.kill_tree
    assert not hasattr(provenance, "_kill_tree")


# ---------------------------------------------------------------- lossless key, literal excludes, home dir

def test_command_key_separates_values_that_display_the_same(tmp_path):
    def key(*a):
        return provenance.collect({}, command=["t", *a], repo=tmp_path)["digest"]

    assert key("--fps=30000/1001") != key("--fps=24000/1001")
    assert key("--ratio=3/4") != key("--ratio=4/3")
    assert key("--vf=scale=iw/2:ih/2") != key("--vf=scale=iw/4:ih/4")
    assert key("--config", "presets/fast/cfg.toml") != key("--config", "presets/slow/cfg.toml")
    assert key("--config", "presets/fast/cfg.toml") == key("--config", "presets/fast/cfg.toml")


def test_display_keeps_values_that_are_not_paths(tmp_path):
    argv = ["t", "--fps=30000/1001", "--ratio=3/4", "--vf=scale=iw/2:ih/2", "--date=2026/11/29",
            "--url=https://example.org/api/v1", "--inputs=a/x.npz,b/y.npz", "--config", "presets/fast/cfg.toml"]
    assert provenance.sanitize_command(argv) == argv
    rec = provenance.collect({}, command=argv, repo=tmp_path)
    assert rec["command"] == argv and len(rec["command_sha256"]) == 64


@needs_git
def test_command_key_is_relative_to_the_repo_root(tmp_path):
    keys = []
    for name in ("a", "b"):
        repo = tmp_path / name
        repo.mkdir()
        _repo(repo)
        argv = ["t", "-i", str(repo / "data" / "clip.npz"), "--out-dir=" + str(repo / "out")]
        rec = provenance.collect({}, command=argv, repo=repo)
        keys.append(rec["command_sha256"])
        assert str(repo) not in json.dumps(rec)  # nothing readable holds the absolute path
    assert keys[0] == keys[1]  # same layout in two places: same key
    other = provenance.collect({}, command=["t", "-i", str(tmp_path / "a" / "data" / "other.npz")], repo=tmp_path / "a")
    assert other["command_sha256"] != keys[0]


@needs_git
def test_literal_exclude_does_not_hide_a_tracked_file(tmp_path):
    _repo(tmp_path)
    (tmp_path / "genx.txt").write_text("1" + chr(10), encoding="utf-8")
    _git(tmp_path, "add", "genx.txt")
    _git(tmp_path, "commit", "-q", "-m", "g", "--no-gpg-sign")
    odd = tmp_path / "gen[a-z].txt"  # a real file name that is also a glob
    odd.write_text("out" + chr(10), encoding="utf-8")
    base = provenance.collect({}, outputs={"o": odd}, command=["t"], repo=tmp_path)
    assert base["repos"]["engine"]["dirty"] is False
    (tmp_path / "genx.txt").write_text("2" + chr(10), encoding="utf-8")  # a real source change
    changed = provenance.collect({}, outputs={"o": odd}, command=["t"], repo=tmp_path)
    assert changed["repos"]["engine"]["dirty"] is True and changed["digest"] != base["digest"]


@needs_git
def test_tracked_file_as_artifact_is_refused(tmp_path, capsys):
    _repo(tmp_path)
    with pytest.raises(provenance.ProvenanceError, match="tracked"):
        provenance.collect({}, outputs={"f.py": tmp_path / "f.py"}, command=["t"], repo=tmp_path)
    run = tmp_path / "run.json"
    code = provenance.main(["record", "-o", str(run), "--artifact", str(tmp_path / "f.py"), "--repo", str(tmp_path)])
    assert code == gates.EXIT_USAGE and not run.exists()
    # check never excludes a tracked path either: a modified tracked file stays visible
    (tmp_path / "f.py").write_text("changed" + chr(10), encoding="utf-8")
    assert provenance.git_state(tmp_path, exclude=[tmp_path / "f.py"])["dirty"] is True


def test_home_directory_arguments_do_not_leak_the_user_name(tmp_path, monkeypatch):
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    argv = ["t", "HOME=" + str(home), "USERPROFILE=" + str(home), "--repo=" + str(home), "-i" + str(home),
            "HOME=/srv/job/someone", "--cache=/srv/job/cachedir", "-i", str(home / "clip.npz")]
    out = provenance.sanitize_command(argv)
    assert out == ["t", "HOME=~", "USERPROFILE=~", "--repo=~", "-i~", "HOME=<dir>", "--cache=<dir>", "-i", "clip.npz"]
    text = json.dumps(out)
    assert "fakehome" not in text and "someone" not in text and "cachedir" not in text
