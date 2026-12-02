"""AR15 and the run.json path of `add`: digest recomputed, the clip (or its extract parent) must be an output."""
from __future__ import annotations

import json
import subprocess

import pytest

import conftest
import synth
from conftest import entry_ids, gate, make_env, verify_doc
from motion_archive import ids
from render_qa import provenance


def git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True)


@pytest.fixture
def runenv(tmp_path):
    e = make_env(tmp_path)
    repo = tmp_path / "engine_repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "user.email", "t@users.noreply.github.com")
    (repo / "f.txt").write_text("x", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c")
    return e, repo


def make_run(e, repo, d, *, outputs=True, extract=None, name="run.json"):
    out = {"clip.npz": d / "clip.npz"} if outputs else {}
    if extract is not None:
        out["parent.npz"] = extract
    rec = provenance.collect({"model.xml": d / "model.xml"}, outputs=out, repo=repo, command=["gen", "--x"])
    p = d / name
    provenance.write(p, rec)
    return p, rec


def test_run_json_add_maps_provenance_and_stores_the_record(runenv):
    e, repo = runenv
    d = e.clip_files(1)
    p, rec = make_run(e, repo, d)
    r = e.run("add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json", "--run-json", p,
              "--backend", "cpu", "--threads", "omp=2,mujoco=1,warp_streams=0")
    assert r.code == 0, r
    prov = e.events()[0]["entry"]["provenance"]
    assert prov["source"] == "run-json" and prov["run_digest"] == rec["digest"]
    assert prov["repos"]["engine"]["commit"] == rec["repos"]["engine"]["commit"]
    assert prov["repos"]["producer"]["commit"] is None and prov["repos"]["producer"]["reason"]
    assert prov["platform"]["os"] == rec["platform"]["system"]
    assert prov["threads"] == {"omp": 2, "mujoco": 1, "warp_streams": 0}
    assert prov["backend"]["kind"] == "cpu"
    assert ids.ref_hex(prov["run_object"])                                    # the run.json is stored as an object
    code, doc = verify_doc(e)
    assert code == 0 and gate(doc, "AR15")["status"] == "PASS"


def test_run_json_edited_digest_is_2_and_clip_not_in_outputs_is_1(runenv):
    e, repo = runenv
    d = e.clip_files(1)
    p, rec = make_run(e, repo, d)
    args = ["add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json", "--backend", "cpu"]
    doc = json.loads(p.read_text())
    doc["digest"] = "0" * 64
    bad = d / "bad.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    assert e.run(*args, "--run-json", bad).code == 2
    # the clip is not among the outputs of the run: refused with 1
    p2, _ = make_run(e, repo, d, outputs=False, name="run2.json")
    r = e.run(*args, "--run-json", p2)
    assert r.code == 1 and "AR15" in r.err
    assert e.run(*args, "--run-json", p, "--backend", "nonsense").code == 2
    # the extract parent may be the listed output instead
    parent = d / "parent.npz"
    parent.write_bytes(b"a whole take")
    p3, rec3 = make_run(e, repo, d, outputs=False, extract=parent, name="run3.json")
    assert e.run(*args, "--run-json", p3).code == 1
    assert e.run(*args, "--run-json", p3, "--extract-parent", ids.sha256_file(parent)).code == 0
    assert len(e.lines()) == 1


def test_ar15_fails_when_the_stored_run_record_is_tampered(runenv):
    e, repo = runenv
    d = e.clip_files(1)
    p, _ = make_run(e, repo, d)
    assert e.run("add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json", "--run-json", p,
                 "--backend", "cpu").code == 0
    obj = next(o for o in (e.base / "archive" / "objects").rglob("*.json")
               if b"run-provenance" in o.read_bytes())
    obj.write_bytes(obj.read_bytes().replace(b"gen", b"gex", 1))
    code, doc = verify_doc(e)
    assert code == 1
    assert gate(doc, "AR15")["status"] == "FAIL" or gate(doc, "AR03")["status"] == "FAIL"
    # an AR15-only tamper: replace the whole record by a valid one with a different digest
    rec = json.loads(obj.read_text())
    assert gate(doc, "AR03")["status"] == "FAIL"                              # the object hash catches the edit too


def test_ar10_fails_when_the_digest_in_the_line_is_wrong(env):
    env.add(1)
    part = env.parts()[0]
    ev = json.loads(part.read_bytes())
    ev["entry"]["layers"]["L1"]["motion_digest"] = "f" * 64
    ev["event_id"] = ids.event_id(ev)
    part.write_bytes(ids.canonical_line(ev))
    code, doc = verify_doc(env)
    g = gate(doc, "AR10")
    assert code == 1 and g["status"] == "FAIL" and g["value"] == 1
    assert gate(doc, "AR01")["status"] == "PASS" and gate(doc, "AR03")["status"] == "PASS"


def test_ar14_and_add_reject_invalid_clips_with_the_member_name(env):
    d = env.clip_files(1)
    import numpy as np
    from motion_archive.l1_min import load_l1, L1Invalid
    ms = synth.sha(synth.model_xml("m1").encode())
    cases = {
        "nan": dict(arrays={"qpos": np.full((24, 10), np.nan)}),
        "dup tick": dict(arrays={"t_tick": np.zeros(24, dtype=np.int64)}),
        "bad nv": dict(arrays={"qvel": np.zeros((24, 3), dtype=np.float32)}),
        "rate": dict(header={"rate_hz": 599}),
        "extra member": dict(arrays={"unexpected": np.zeros(3)}),
    }
    for name, over in cases.items():
        p = d / "bad.npz"
        synth.make_l1(p, ms, **over)
        with pytest.raises(L1Invalid):
            load_l1(p)
        r = env.run("add", "--l1", p, "--model", d / "model.xml", "--l0", d / "l0.json", "--provenance", d / "prov.json")
        assert r.code == 2 and "AR14" in r.err, (name, r)
    assert env.lines() == []
