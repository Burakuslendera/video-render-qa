"""A1.19 and A1.20: quality is computed on every read; hand-written 'final' is AR11 FAIL; report-only WARN is not final."""
from __future__ import annotations

import json

import conftest
import synth
from conftest import entry_ids, forge, gate, make_env, verify_doc
from motion_archive import ids, quality

REQ = '\n[gates]\nrequired = ["G01"]\n'


def req_env(tmp_path, name="r"):
    # [gates] already exists in the template; rewrite it
    e = make_env(tmp_path, name=name)
    p = e.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("required = []", 'required = ["G01"]'), encoding="utf-8")
    return e


def add_with(e, i, status="PASS", detail=None, dirty=False, value=0.5):
    d = e.clip_files(i, dirty=dirty)
    gp = synth.write_json(e.work / f"g{i}.json", synth.gate_doc([("G01", status, value, detail or {})]))
    r = e.run(*e.add_args(d, "--gates", gp))
    assert r.code == 0, r
    return r.out.split()[1]


def quality_of(e, mid):
    return json.loads(e.run("show", mid).out)["quality"]


def test_a1_19_quality_table(tmp_path):
    e = req_env(tmp_path)
    clean = add_with(e, 1)
    assert quality_of(e, clean) == "final"                        # clean + all required PASS
    assert e.events()[0]["entry"]["quality_at_add"] == "final"
    dirty = add_with(e, 2, dirty=True)
    assert quality_of(e, dirty) == "preliminary"                  # dirty tree
    notm = add_with(e, 3, status="NOTM")
    assert quality_of(e, notm) == "preliminary"                   # required gate not measured
    fail = add_with(e, 4, status="FAIL")
    assert quality_of(e, fail) == "preliminary"
    warn = add_with(e, 5, status="WARN")
    assert quality_of(e, warn) == "final"                         # WARN is acceptable
    code, doc = verify_doc(e)
    assert code == 0 and gate(doc, "AR11")["status"] == "PASS"


def test_a1_19_no_required_gates_means_never_final(env):
    d = env.clip_files(1)
    gp = synth.write_json(env.work / "g.json", synth.gate_doc([("G01", "PASS", 0.1, {})]))
    assert env.run(*env.add_args(d, "--gates", gp)).code == 0
    mid = entry_ids(env)[0]
    assert quality_of(env, mid) == "preliminary"
    assert env.events()[0]["entry"]["quality_at_add"] == "preliminary"


def test_a1_19_missing_tool_or_backend_is_preliminary(tmp_path):
    e = req_env(tmp_path)
    d = e.clip_files(1, extra_prov={"tools": {"mujoco": None, "numpy": "2", "python": "3"},
                                    "tool_notes": {"mujoco": "not installed"}})
    gp = synth.write_json(e.work / "g.json", synth.gate_doc([("G01", "PASS", 0.1, {})]))
    assert e.run(*e.add_args(d, "--gates", gp)).code == 0
    assert quality_of(e, entry_ids(e)[0]) == "preliminary"


def test_a1_19_mutation_hand_written_final_is_ar11_fail(tmp_path):
    e = req_env(tmp_path)
    mid = add_with(e, 1, dirty=True)                              # dirty -> preliminary at add
    part = e.parts()[0]
    ev = json.loads(part.read_bytes())
    ev["entry"]["quality_at_add"] = "final"                       # edited by hand, then re-hashed and re-canonicalised
    ev["event_id"] = ids.event_id(ev)
    part.write_bytes(ids.canonical_line(ev))
    code, doc = verify_doc(e)
    assert code == 1 and gate(doc, "AR11")["status"] == "FAIL" and gate(doc, "AR11")["value"] == 1
    assert gate(doc, "AR01")["status"] == "PASS"                  # the line itself is perfectly well formed


def test_a1_20_report_only_warn_with_failing_verdict_is_not_final(tmp_path):
    e = req_env(tmp_path)
    mid = add_with(e, 1, status="WARN", detail={"verdict": "FAIL"})
    assert quality_of(e, mid) == "preliminary"
    summary = e.events()[0]["entry"]["gates"]["G01"]
    assert summary["status"] == "WARN" and summary["verdict"] == "FAIL"
    # a PASS whose detail says FAIL is also a FAIL; NOTM never becomes better
    assert quality.measured_verdict("PASS", "FAIL") == "FAIL"
    assert quality.measured_verdict("NOTM", "PASS") == "NOTM"
    assert quality.measured_verdict("WARN", "PASS") == "WARN"


def test_classify_single_place():
    ok = {"G01": {"verdict": "PASS"}, "G02": {"verdict": "WARN"}}
    assert quality.classify(ok, ["G01", "G02"])[0] == "stable"
    assert quality.classify(ok, [])[0] == "excluded"                         # nothing configured
    assert quality.classify({"G01": {"verdict": "SKIP"}}, ["G01"])[0] == "excluded"   # only SKIP
    assert quality.classify({"G01": {"verdict": "PASS"}}, ["G01", "G02"])[0] == "excluded"  # G02 not measured = NOTM
    assert quality.classify({"G01": {"verdict": "PASS"}, "G02": {"verdict": "FAIL"}}, ["G01", "G02"])[0] == "excluded"
    assert quality.classify(ok, ["G01"], child_groups=["stable", "used"])[0] == "excluded"
    assert quality.classify({}, ["G01"])[0] == "excluded"


def test_a1_19_unrecorded_dirty_flag_is_not_final():
    base = {"repos": {"engine": {"dirty": False}, "producer": {"dirty": False}},
            "tools": {"mujoco": "3", "numpy": "2", "python": "3.12"}, "backend": {"kind": "cpu"}}
    gates = {"G01": {"verdict": "PASS", "status": "PASS", "doc": "sha256:" + "a" * 64}}
    assert quality.compute_quality(base, gates, ["G01"]) == "final"
    for name in ("engine", "producer"):
        for bad in ({}, {"dirty": None}, {"dirty": True}):
            prov = json.loads(json.dumps(base))
            prov["repos"][name] = bad
            assert quality.compute_quality(prov, gates, ["G01"]) == "preliminary", (name, bad)
