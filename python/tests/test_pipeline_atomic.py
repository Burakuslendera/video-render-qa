"""pipeline-run: every output is written atomically; a crash leaves no half output under a final name."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from pipeline_helpers import PY, Proj
from render_qa.pipeline import atomic


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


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


def partials(directory):
    return sorted(p.name for p in directory.glob("*.partial*"))


# ---------------------------------------------------------------- the helper

def test_temp_name_keeps_the_extension_and_the_sweep_only_takes_its_own(tmp_path):
    final = tmp_path / "clip.mp4"
    tmp = atomic.partial_path(final, "0123456789ab")
    assert tmp.name == "clip.0123456789ab.partial.mp4"
    tmp.write_text("half")
    keep = [tmp_path / "clip.mp4", tmp_path / "clip.notahex.partial.mp4", tmp_path / "other.0123456789ab.partial.mp4",
            tmp_path / "clip.0123456789ab.partial.mov"]
    for k in keep:
        k.write_text("x")
    assert atomic.sweep_partials(final) == [tmp]
    assert all(k.exists() for k in keep) and not tmp.exists()


def test_writer_error_leaves_the_old_file_and_no_temp(tmp_path):
    target = tmp_path / "state.json"
    target.write_text("old")

    def boom(f):
        f.write("new but incomplete")
        raise RuntimeError("disk on fire")
    with pytest.raises(RuntimeError):
        atomic.write_atomic(target, boom)
    assert target.read_text() == "old" and partials(tmp_path) == []


def test_failed_rename_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "t.txt"
    target.write_text("old")
    monkeypatch.setattr(atomic, "replace_file", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(OSError):
        atomic.write_text_atomic(target, "new")
    assert target.read_text() == "old" and partials(tmp_path) == []


def test_new_file_appears_complete_or_not_at_all(tmp_path):
    target = tmp_path / "sub" / "t.txt"
    atomic.write_text_atomic(target, "x" * 100000)
    assert target.read_text() == "x" * 100000 and partials(target.parent) == []


# ---------------------------------------------------------------- killing the pipeline mid-write

def test_hard_kill_mid_write_leaves_no_output_under_the_final_name(proj, capsys):
    proj.write(proj.chain(2, hold_at=1).replace('"--out", "{out:o}"', '"--out", "{out:o}", "--half"', 1))
    proj.hold.write_text("x")
    p = _start(proj)
    out_dir = proj.root / "out"
    try:
        _wait_for(lambda: out_dir.exists() and partials(out_dir) and
                  any(f.stat().st_size > 0 for f in out_dir.glob("*.partial*")), "half of the output to be written")
        p.kill()                                    # no chance to clean up
        p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert not proj.out("s1.txt").exists()          # nothing half-written under the final name
    assert not proj.out("s2.txt").exists()
    state = json.loads((proj.root / ".pipeline" / "state.json").read_text())
    assert state["stages"]["s1"]["status"] == "RUNNING"    # never recorded as good
    assert partials(out_dir)                               # the temp file is all that is left (named as such)
    proj.hold.unlink()
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS", "s2": "PASS"}
    assert partials(out_dir) == []                          # swept at the next start
    assert proj.out("s2.txt").read_text() == "alpha[s1][s2]"


def test_stage_that_dies_mid_write_never_publishes_its_temp_file(proj, capsys):
    text = proj.chain(2).replace('"--out", "{out:o}"', '"--out", "{out:o}", "--half", "--exit", "1"', 1)
    proj.write(text)
    code, out, err = proj.run(capsys)
    assert code == 1 and proj.statuses() == {"s1": "FAIL", "s2": "BLOCKED"}
    assert not proj.out("s1.txt").exists() and partials(proj.root / "out") == []


def test_non_atomic_stage_is_flagged_and_its_old_output_is_removed_before_it_runs(proj, capsys):
    final = proj.root / "out" / "s1.txt"
    final.parent.mkdir()
    final.write_text("old content from an earlier run")
    text = "[pipeline]\nrepo = \".\"\n" + proj.stage("s1", ["--in", "{in:i}", "--out", str(final)],
                                                      inputs={"i": "data/a.txt"}, outputs={"o": "out/s1.txt"},
                                                      hold=True, extra="atomic = false")
    proj.write(text)
    proj.hold.write_text("x")
    p = _start(proj)
    try:
        _wait_for(lambda: proj.runs("s1") == 1, "the stage to start")
        _wait_for(lambda: final.exists() and final.stat().st_size > 0 and final.read_text() != "old content from an earlier run",
                  "the command to write")
        p.kill()
        p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    proj.hold.unlink()
    code, out, err = proj.run(capsys)
    assert code == 0, out + err
    assert proj.statuses() == {"s1": "PASS"} and final.read_text() == "alpha"
    assert "non-atomic outputs" in " ".join(proj.table()["stages"][0]["notes"])
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}


def test_state_and_table_files_are_written_atomically(proj, capsys):
    proj.write(proj.chain(2))
    root = proj.root / ".pipeline"
    (root).mkdir()
    leftovers = [root / "state.0123456789ab.partial.json", root / "table.0123456789ab.partial.md"]
    for f in leftovers:
        f.write_text("junk")
    assert proj.run(capsys)[0] == 0
    assert not any(f.exists() for f in leftovers)
    assert json.loads((root / "state.json").read_text())["schema"] == "pipeline-state/1"
    assert partials(root) == []


def test_run_json_of_each_stage_records_inputs_outputs_and_env(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    rec = json.loads((proj.root / ".pipeline" / "stages" / "s2" / "run.json").read_text())
    assert rec["schema"] == "run-provenance/1" and rec["cacheable"] is True
    assert list(rec["inputs"]) == ["in.i"] and list(rec["outputs"]) == ["out.o"]
    assert len(rec["env_sha256"]) == 64 and "implicit" in rec
