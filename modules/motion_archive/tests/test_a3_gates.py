"""A3 gate runner, applicability table and classification (acceptance 2, 3, 4, 17, 18, 19, 21)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from a3_helpers import make_a3, write_clip
from conftest import open_archive
from motion_archive import gates_runner as gr
from motion_archive import quality

SRC = Path(__file__).resolve().parents[1] / "src" / "motion_archive"


def _group_of(a, sha, rel):
    doc = a.plan_doc(sha)
    from motion_archive import importer
    ref = importer.candidate_ref("legacy", rel)
    return next(c for c in doc["candidates"] if c["ref"] == ref)


def test_zero_candidates_exit_1(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    r = a.plan()
    assert r.code == 1, r


def test_kind_missing_in_applicability_table_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies_by_kind={"motion": ["T01"]})
    write_clip(a.legacy, "ref", kind="reference")
    r = a.plan()
    assert r.code == 2, r


def test_unknown_gate_name_in_applies_exit_2(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T01", "T77"))
    write_clip(a.legacy, "walk")
    r = a.plan()
    assert r.code == 2 and "no import.gates command" in r.err


@pytest.mark.parametrize("snippet,msg", [
    ('[import.gates.T01]\ncmd = []\n', "non-empty list"),
    ('[import.gates.T01]\ncmd = ["x"]\nbogus = 1\n', "unknown key"),
    ('[import.gates.T01]\ncmd = ["x"]\ntimeout_s = 0\n', "timeout_s"),
    ('[import.gates.T01]\ncmd = ["x"]\nprovides = ["lower"]\n', "provides"),
    ('[import.gates]\nworkers = -1\n', "workers"),
])
def test_gate_config_errors_are_usage_errors(tmp_path, monkeypatch, snippet, msg):
    a = make_a3(tmp_path, monkeypatch, gates={})
    p = a.env.base / "motion-archive.toml"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace("[import.applies]", snippet + "\n[import.applies]").replace('motion = ["T01"]', "motion = []") \
        .replace('reference = ["T01"]', "reference = []").replace('take = ["T01"]', "take = []")
    p.write_text(txt, encoding="utf-8")
    write_clip(a.legacy, "walk")
    r = a.plan()
    assert r.code == 2 and msg in r.err, r


def test_not_applicable_gate_is_skip_and_ignored_by_classification(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T01",))
    f = write_clip(a.legacy, "walk")
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    out = gr.run_gates({f: None}, "motion", cfg, 1, base=a.env.base)
    s = out[f]
    assert s["T02"]["status"] == "SKIP" and s["T02"]["doc"] is None
    assert s["T01"]["verdict"] == "PASS"
    assert gr.classify_item(s, "motion", cfg) == ("stable", "ok")


@pytest.mark.parametrize("gate,extra,timeout,why", [
    ("T03", ["GARBAGE"], None, "no valid gate-result"),
    ("T04", ["NEEDFILE", "does-not-exist.audit"], None, "no valid gate-result"),
    ("T05", ["SLEEP"], 1, "timed out"),
    ("T07", ["OTHERROW"], None, "no row"),
])
def test_broken_gate_is_notm_and_candidate_excluded(tmp_path, monkeypatch, gate, extra, timeout, why):
    gates = {"T01": ["data"], gate: extra}
    a = make_a3(tmp_path, monkeypatch, applies=("T01", gate), gates=gates, timeouts={gate: timeout} if timeout else None)
    f = write_clip(a.legacy, "walk")
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    runs = gr.run_gates_detailed({f: None}, "motion", cfg, 2, base=a.env.base)
    run = runs[f]
    assert run.summaries[gate]["verdict"] == "NOTM" and run.summaries[gate]["value"] is None
    assert why in run.notes[gate]
    assert run.summaries["T01"]["verdict"] == "PASS"             # the other gate is unaffected
    assert gr.classify_item(run.summaries, "motion", cfg) == ("excluded", f"gate {gate} is NOTM")
    r = a.plan()
    assert r.code == 0 and "excluded" in r.out and f"{gate}=NOTM" in r.out


def test_missing_tool_is_notm(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T01", "T06"))
    p = a.env.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("[import.applies]", '[import.gates.T06]\ncmd = ["no-such-tool-xyzzy"]\n\n[import.applies]'),
                 encoding="utf-8")
    f = write_clip(a.legacy, "walk")
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    run = gr.run_gates_detailed({f: None}, "motion", cfg, 1, base=a.env.base)[f]
    assert run.summaries["T06"]["verdict"] == "NOTM" and "not found" in run.notes["T06"]


def test_audit_file_missing_makes_candidate_excluded_in_plan(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T01", "T04"), gates={"T01": ["data"], "T04": ["NEEDFILE", "missing.audit"]})
    write_clip(a.legacy, "walk")
    r = a.plan()
    assert r.code == 0 and "T04=NOTM" in r.out
    doc = a.plan_doc(a.plan_sha(r))
    assert doc["totals"] == {"used": 0, "stable": 0, "excluded": 1, "bytes": 0}


def test_warn_over_detail_fail_is_measured_fail(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T08",), gates={"T08": ["WARNFAIL"]})
    f = write_clip(a.legacy, "walk")
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    s = gr.run_gates({f: None}, "motion", cfg, 1, base=a.env.base)[f]
    assert s["T08"]["status"] == "WARN" and s["T08"]["verdict"] == "FAIL"
    assert gr.classify_item(s, "motion", cfg)[0] == "excluded"


def test_empty_applies_nothing_is_stable(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=())
    write_clip(a.legacy, "walk")
    write_clip(a.legacy, "run")
    r = a.plan()
    assert r.code == 0
    doc = a.plan_doc(a.plan_sha(r))
    assert doc["totals"]["stable"] == 0 and doc["totals"]["excluded"] == 2
    assert {c["reason"] for c in doc["candidates"]} == {"no gates configured"}


def test_all_skip_is_excluded_and_pass_plus_skip_is_stable(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, applies=("T02",))
    write_clip(a.legacy, "walk")
    doc = a.plan_doc(a.plan_sha(a.plan()))
    assert doc["candidates"][0]["group"] == "excluded" and doc["candidates"][0]["reason"] == "no gates measured"
    b = make_a3(tmp_path / "b", monkeypatch, applies=("T01", "T02")) if (tmp_path / "b").mkdir() is None else None
    write_clip(b.legacy, "walk")
    doc = b.plan_doc(b.plan_sha(b.plan()))
    assert doc["candidates"][0]["group"] == "stable"


def test_take_with_failing_child_is_excluded(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", "take_badchild")
    write_clip(a.legacy, "walk")
    r = a.plan(adapter="toy-mut")
    assert r.code == 0, r
    doc = a.plan_doc(a.plan_sha(r))
    c = doc["candidates"][0]
    assert c["kind"] == "take" and c["gates"]["T01"]["verdict"] == "PASS"
    assert c["group"] == "excluded" and c["reason"] == "a child is not stable"
    # the same take with a good child is stable
    monkeypatch.setenv("A3_MODE", "take")
    doc = a.plan_doc(a.plan_sha(a.plan(adapter="toy-mut")))
    assert doc["candidates"][0]["group"] == "stable"


def test_parallel_workers_give_the_same_result(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    fs = [write_clip(a.legacy, f"c{i}", bad=(i % 3 == 0)) for i in range(9)]
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    one = gr.run_gates({f: None for f in fs}, "motion", cfg, 1, base=a.env.base)
    many = gr.run_gates({f: None for f in fs}, "motion", cfg, 4, base=a.env.base)
    assert {k: v["T01"]["verdict"] for k, v in one.items()} == {k: v["T01"]["verdict"] for k, v in many.items()}
    assert sum(1 for v in many.values() if v["T01"]["verdict"] == "FAIL") == 3


def test_unknown_kind_in_applies_for(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    with pytest.raises(Exception) as e:
        cfg.applies_for("nonsense")
    assert getattr(e.value, "code", None) == 2


def test_classify_is_the_only_place_that_assigns_stable():
    """Acceptance 21: no other source line assigns, returns or labels the value "stable"."""
    assign = re.compile(r"""(?<![=!<>])=\s*["']stable["']|return\s*\(?\s*["']stable["']|["']group["']\s*:\s*["']stable["']""")
    bad = []
    seen_in_quality = False
    for p in sorted(SRC.rglob("*.py")):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if assign.search(line):
                if p.name == "quality.py":
                    seen_in_quality = True
                else:
                    bad.append(f"{p.name}:{n}")
    assert seen_in_quality and bad == []
    assert quality.classify({"T01": {"verdict": "PASS"}}, ["T01"]) == ("stable", "ok")
