"""provenance: run.json record, MuJoCo version assert, dirty git WARN, equal hashes on equal inputs."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from render_qa import gates, provenance

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


def _tools(**kw):
    t = {"python": "3.13.1", "numpy": "2.5.5", "mujoco": "4.0.1", "ffmpeg": "ffmpeg version 8.0", "blender": None}
    t.update(kw)
    return t


def _running(tools=None, git=None):
    return {"tools": tools or _tools(), "git": git or {"commit": "a" * 40, "dirty": False}}


def _rec(tmp_path, tools=None, git=None):
    f = tmp_path / "clip.npz"
    f.write_bytes(b"abc")
    rec = provenance.collect({"clip.npz": f}, command=["tool", "--x"], repo=tmp_path)
    rec["tools"] = tools or _tools()
    rec["git"] = git or {"commit": "a" * 40, "dirty": False}
    return rec, f


def _by_id(doc):
    return {g["id"]: g for g in doc["gates"]}


def test_matching_environment_passes(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running())
    gates.validate(doc)
    assert [g["status"] for g in doc["gates"]] == ["PASS", "PASS", "PASS"]
    assert gates.exit_code(doc) == 0


def test_mujoco_mismatch_fails_and_exit_1(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(mujoco="4.1.0")))
    g = _by_id(doc)["P01"]
    assert g["status"] == "FAIL"
    assert g["value"] == {"recorded": "4.0.1", "running": "4.1.0"}
    assert gates.exit_code(doc) == 1


def test_mujoco_missing_on_running_side_fails(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(mujoco=None)))
    assert _by_id(doc)["P01"]["status"] == "FAIL"
    assert gates.exit_code(doc) == 1


def test_mujoco_not_recorded_is_not_a_pass(tmp_path):
    rec, _ = _rec(tmp_path, tools=_tools(mujoco=None))
    doc = provenance.check(rec, running=_running())
    assert _by_id(doc)["P01"]["status"] == "NOTM"
    assert gates.exit_code(doc) == 1
    both = provenance.check(rec, running=_running(_tools(mujoco=None)))
    assert _by_id(both)["P01"]["status"] == "SKIP"


def test_other_tool_difference_warns_only(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(_tools(numpy="2.6.0")))
    assert _by_id(doc)["P02"]["status"] == "WARN"
    assert _by_id(doc)["P02"]["value"] == {"numpy": {"recorded": "2.5.5", "running": "2.6.0"}}
    assert gates.exit_code(doc) == 0


def test_tool_missing_on_one_side_is_not_a_difference(tmp_path):
    rec, _ = _rec(tmp_path, tools=_tools(blender="Blender 5.2.0"))
    doc = provenance.check(rec, running=_running())
    g = _by_id(doc)["P02"]
    assert g["status"] == "PASS"
    assert g["detail"] == {"not_compared": ["blender"]}


def test_dirty_git_warns(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(git={"commit": "a" * 40, "dirty": True}))
    g = _by_id(doc)["P03"]
    assert g["status"] == "WARN" and "dirty" in g["detail"]["notes"][0]
    assert gates.exit_code(doc) == 0
    rec2, _ = _rec(tmp_path, git={"commit": "a" * 40, "dirty": True})
    assert _by_id(provenance.check(rec2, running=_running()))["P03"]["status"] == "WARN"


def test_other_commit_warns_and_no_repo_is_notm(tmp_path):
    rec, _ = _rec(tmp_path)
    doc = provenance.check(rec, running=_running(git={"commit": "b" * 40, "dirty": False}))
    assert _by_id(doc)["P03"]["status"] == "WARN"
    doc = provenance.check(rec, running=_running(git={"commit": None, "dirty": None}))
    assert _by_id(doc)["P03"]["status"] == "NOTM"
    assert gates.exit_code(doc) == 1


def test_input_hash_check(tmp_path):
    rec, f = _rec(tmp_path)
    ok = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    assert _by_id(ok)["P04"]["status"] == "PASS"
    f.write_bytes(b"abd")
    bad = provenance.check(rec, running=_running(), inputs={"clip.npz": f})
    assert _by_id(bad)["P04"]["status"] == "FAIL"
    assert gates.exit_code(bad) == 1
    gone = provenance.check(rec, running=_running(), inputs={"clip.npz": tmp_path / "missing"})
    assert _by_id(gone)["P04"]["status"] == "FAIL"
    unknown = provenance.check(rec, running=_running(), inputs={"other": f})
    assert _by_id(unknown)["P04"]["status"] == "FAIL"


def test_same_inputs_equal_hashes_and_digest(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"x" * 3000)
    b.write_bytes(b"y")
    r1 = provenance.collect({"a": a, "b": b}, command=["t"], repo=tmp_path)
    r2 = provenance.collect({"b": b, "a": a}, command=["t", "--other"], repo=tmp_path)
    assert r1["inputs"] == r2["inputs"]
    assert r1["inputs"]["a"] == gates.sha256_file(a)
    assert r1["digest"] == r2["digest"]
    b.write_bytes(b"z")
    assert provenance.collect({"a": a, "b": b}, command=["t"], repo=tmp_path)["digest"] != r1["digest"]


def test_write_read_roundtrip_lf_ascii(tmp_path):
    rec, _ = _rec(tmp_path)
    rec["command"] = ["tool", "caf" + chr(233)]
    out = tmp_path / "run.json"
    provenance.write(out, rec)
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    raw.decode("ascii")
    assert provenance.read(out) == rec
    provenance.write(tmp_path / "run2.json", rec)
    assert (tmp_path / "run2.json").read_bytes() == raw


@pytest.mark.parametrize("mut", [
    lambda d: d.update(schema="run-provenance/9"),
    lambda d: d.pop("tools"),
    lambda d: d.update(inputs={"a": ""}),
])
def test_invalid_record_rejected(tmp_path, mut):
    rec, _ = _rec(tmp_path)
    mut(rec)
    with pytest.raises(provenance.ProvenanceError):
        provenance.validate_record(rec)


def test_parse_inputs(tmp_path):
    f = tmp_path / "x.npz"
    f.write_bytes(b"1")
    assert provenance.parse_inputs([str(f)]) == {"x.npz": f}
    assert provenance.parse_inputs([f"clip={f}"]) == {"clip": f}
    with pytest.raises(provenance.ProvenanceError):
        provenance.parse_inputs([str(f), f"x.npz={f}"])


def test_cli_exit_codes(tmp_path, capsys):
    f = tmp_path / "clip.npz"
    f.write_bytes(b"abc")
    run = tmp_path / "run.json"
    assert provenance.main(["record", "-o", str(run), "-i", str(f), "--repo", str(tmp_path)]) == 0
    rec = json.loads(run.read_text(encoding="utf-8"))
    assert rec["inputs"] == {"clip.npz": gates.sha256_file(f)}
    # tamper the recorded MuJoCo version -> exit 1 (when MuJoCo is installed, FAIL; otherwise the record is
    # compared with no MuJoCo at all, which is also FAIL because the record has one)
    rec["tools"]["mujoco"] = "0.0.0-recorded"
    run.write_text(json.dumps(rec), encoding="utf-8")
    capsys.readouterr()
    assert provenance.main(["check", str(run), "--repo", str(tmp_path)]) == 1
    doc = gates.loads(capsys.readouterr().out)
    assert _by_id(doc)["P01"]["status"] == "FAIL"
    assert provenance.main(["check", str(tmp_path / "nope.json")]) == gates.EXIT_IO
    assert provenance.main(["bogus"]) == gates.EXIT_USAGE


@needs_git
def test_dirty_git_tree_detected_for_real(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                       capture_output=True)
    git("init", "-q")
    (tmp_path / "f.txt").write_text("1\n", encoding="utf-8")
    git("add", "f.txt")
    git("commit", "-q", "-m", "c", "--no-gpg-sign")
    clean = provenance.git_state(tmp_path)
    assert clean["dirty"] is False and len(clean["commit"]) == 40
    (tmp_path / "untracked.txt").write_text("u\n", encoding="utf-8")
    assert provenance.git_state(tmp_path)["dirty"] is False  # untracked files do not count
    (tmp_path / "f.txt").write_text("2\n", encoding="utf-8")
    assert provenance.git_state(tmp_path)["dirty"] is True
    rec = provenance.collect({}, command=["t"], repo=tmp_path)
    assert rec["git"]["dirty"] is True
    doc = provenance.check(rec, running={"tools": rec["tools"], "git": provenance.git_state(tmp_path)})
    assert _by_id(doc)["P03"]["status"] == "WARN"
    assert gates.exit_code(doc) == 0


def test_no_git_repo_state(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert provenance.git_state(tmp_path) == {"commit": None, "dirty": None}
