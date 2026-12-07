"""Regression tests for round 5 of the independent audit of pipeline-run (PR #48, head 02d4d4d).

R5-M1: the gate document is derived from the run label in one place, so a dirty tree or --from/--only is a WARN for
whoever reads gate-result/1. R5-minor 1: the coverage marks must match the work that was done (evidence), not only
exist. R5-minor 2: the help texts say what the code does.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline_helpers import CHILD_PY, SRC, Proj, git
from render_qa import gates
from render_qa.pipeline import cli, keying, manifest as mf, runner
from test_pipeline_audit2 import single
from test_pipeline_audit3 import stage_of
from test_pipeline_audit4 import _node_project, gate_doc

DOCS = Path(__file__).resolve().parents[2] / "docs" / "PIPELINE.md"

INNER_CALL = (
    "import sys, shutil, pathlib\n"
    f"sys.path.insert(0, {SRC!r})\n"
    "from render_qa.pipeline.cli import main\n"
    "manifest, out, *flags = sys.argv[1:]\n"
    "main([manifest, *flags])\n"
    "shutil.copyfile(pathlib.Path(manifest).parent / '.pipeline' / 'gate-result.json', out)\n"
)


@pytest.fixture
def proj(tmp_path):
    (tmp_path / "in").mkdir()
    return Proj(tmp_path / "in")


@pytest.fixture
def outer(tmp_path):
    (tmp_path / "out").mkdir()
    return Proj(tmp_path / "out")


def run_outer(outer, inner, capsys, *flags):
    """A second pipeline whose only stage runs the inner pipeline and uses its gate-result/1 as its own gate."""
    outer.write('[pipeline]\nrepo = "."\n' + outer.stage(
        "wrap", ["--out", "{out:g}"], outputs={"g": "out/inner.gate.json"}, extra='gate = "g"',
        prog=[CHILD_PY, "-c", INNER_CALL, str(inner.manifest_path), "{out:g}", *flags]))
    code, o, e = outer.run_plain(capsys)
    return code, outer.table()


def make_dirty(p):
    (p.root / "note.txt").write_text("edited and not committed", encoding="utf-8")


# ---------------------------------------------------------------- R5-M1: every non-final label is a WARN row

def test_a_clean_default_run_is_pass_everywhere(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run_plain(capsys)[0] == 0
    assert proj.table()["label"] == "final" and gates.overall(gate_doc(proj)) == "PASS"


def test_dirty_tree_is_a_warn_in_the_gate_document(proj, capsys):
    proj.write(proj.chain(2))
    make_dirty(proj)
    code, out, _ = proj.run_plain(capsys)
    assert code == 0 and proj.table()["label"] == "preliminary"
    doc = gate_doc(proj)
    assert gates.overall(doc) == "WARN"
    assert "dirty tree" in json.dumps(doc)


@pytest.mark.parametrize("flag", ["--from", "--only"])
def test_from_and_only_are_a_warn_naming_the_stages_that_did_not_run(proj, capsys, flag):
    proj.write(proj.chain(2))
    assert proj.run_plain(capsys)[0] == 0
    assert proj.run_plain(capsys, flag, "s2")[0] == 0
    assert proj.table()["label"] == "partial"
    doc = gate_doc(proj)
    assert gates.overall(doc) == "WARN"
    run_row = doc["gates"][-1]
    assert run_row["name"] == "run" and "s1" in json.dumps(run_row) and "not run in this invocation" in json.dumps(run_row)


def test_a_failed_run_has_no_extra_warn_row(proj, capsys):
    proj.write(proj.chain(2, fail_at=1))
    assert proj.run_plain(capsys)[0] == 1
    assert gates.overall(gate_doc(proj)) == "FAIL" and all(g["name"] != "run" for g in gate_doc(proj)["gates"])


def test_an_outer_pipeline_reading_a_clean_inner_gate_is_final(proj, outer, capsys):
    proj.write(proj.chain(2))
    code, t = run_outer(outer, proj, capsys)
    assert code == 0 and t["label"] == "final" and gates.overall(gate_doc(outer)) == "PASS"


@pytest.mark.parametrize("case", ["dirty", "from", "only"])
def test_an_outer_pipeline_reading_the_inner_gate_sees_warn_not_pass(proj, outer, capsys, case):
    proj.write(proj.chain(2))
    flags: list[str] = []
    if case == "dirty":
        make_dirty(proj)
    else:
        assert proj.run_plain(capsys)[0] == 0
        flags = [f"--{case}", "s2"]
    code, t = run_outer(outer, proj, capsys, *flags)
    assert code == 0                                              # WARN is exit 0 like any WARN ...
    assert gates.overall(gate_doc(outer)) == "WARN"               # ... but the outer layer is not final
    assert t["label"] == "preliminary"


def test_mutation_without_the_warn_row_the_invariant_stops_the_run(proj, capsys, monkeypatch):
    proj.write(proj.chain(2))
    make_dirty(proj)
    monkeypatch.setattr(runner.RunResult, "run_row", lambda self, label, why: None)
    assert proj.run_plain(capsys)[0] == 4                         # PASS for a preliminary run is an internal error
    assert not (proj.root / ".pipeline" / "gate-result.json").exists()     # nothing was written


def test_mutation_without_the_invariant_the_run_is_still_checked_by_the_row(proj, capsys, monkeypatch):
    proj.write(proj.chain(2))
    make_dirty(proj)
    monkeypatch.setattr(runner.RunResult, "assert_gate", lambda self: None)
    assert proj.run_plain(capsys)[0] == 0 and gates.overall(gate_doc(proj)) == "WARN"      # the row alone holds


def _fake_result(*statuses, dirty=False):
    m = type("M", (), {"sha256": "", "name": "x"})()
    sts = [runner.StageResult(f"s{i}", s) for i, s in enumerate(statuses, 1)]
    sts[-1].dirty = dirty
    return runner.RunResult(m, sts, "now", 0.1)


def test_the_invariant_raises_for_a_pass_verdict_of_a_non_final_run(monkeypatch):
    monkeypatch.setattr(runner.RunResult, "run_row", lambda self, label, why: None)
    for r in (_fake_result("PASS", dirty=True), _fake_result("SKIP", "PASS")):
        with pytest.raises(AssertionError):
            r.assert_gate()


def test_the_invariant_calls_the_run_to_account_when_it_is_actually_called(proj, capsys, monkeypatch):
    proj.write(single(proj))

    def boom(self):
        raise AssertionError("invariant reached")
    monkeypatch.setattr(runner.RunResult, "assert_gate", boom)
    assert proj.run_plain(capsys)[0] == 4                         # it runs before the files are written


def test_the_invariant_accepts_a_final_pass():
    _fake_result("PASS").assert_gate()


# ---------------------------------------------------------------- R5 minor 1: marks must match the work done

def _node_stage(proj):
    _node_project(proj)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", "--text", "app.mjs"], outputs={"o": "out/s1.txt"}))


def test_a_node_probe_that_says_keyed_without_hashing_is_an_internal_error(proj, capsys, monkeypatch):
    _node_stage(proj)
    monkeypatch.setattr(keying, "_probe_node", lambda pc: pc.mark("node_deps", "keyed"))
    assert proj.run(capsys)[0] == 4


def test_a_node_probe_that_hashed_zero_files_while_node_modules_exists_is_an_internal_error(proj, capsys, monkeypatch):
    _node_stage(proj)
    monkeypatch.setattr(keying, "_probe_node", lambda pc: pc.mark("node_deps", "keyed", digest="x", items=0))
    assert proj.run(capsys)[0] == 4


def test_a_node_probe_that_says_absent_while_node_modules_exists_is_an_internal_error(proj, capsys, monkeypatch):
    _node_stage(proj)
    monkeypatch.setattr(keying, "_probe_node", lambda pc: pc.mark("node_deps", "absent", check="looked"))
    assert proj.run(capsys)[0] == 4


def test_a_python_stage_marked_absent_is_an_internal_error(proj, capsys, monkeypatch):
    proj.write(single(proj))

    def lie(pc):
        pc.mark("interpreter", "absent", check="not python")
        pc.mark("packages", "absent", check="not python")
    monkeypatch.setattr(keying, "_probe_python", lie)
    assert proj.run(capsys)[0] == 4


def test_an_observed_env_that_returns_nothing_is_an_internal_error(proj, capsys, monkeypatch):
    proj.write(single(proj))
    monkeypatch.setattr(keying, "observed_env", lambda *a, **k: {})
    assert proj.run(capsys)[0] == 4


def test_a_keyed_mark_without_its_evidence_is_rejected_for_every_probe(proj, capsys, monkeypatch):
    proj.write(single(proj))
    orig = keying.analyze

    def analyze(*a, **k):
        implicit, reasons, cov = orig(*a, **k)
        cov["program"] = {"status": "keyed"}                      # a digest-less mark
        return implicit, reasons, cov
    monkeypatch.setattr(keying, "analyze", analyze)
    assert proj.run(capsys)[0] == 4


def test_the_runner_assigns_no_category_by_hand():
    src = Path(runner.__file__).read_text(encoding="utf-8")
    for needle in ('cov["env_declared"]', 'cov["env_other"]', 'command="keyed"', 'inputs="keyed"', 'tool_versions="keyed"'):
        assert needle not in src


def test_assert_coverage_checks_the_evidence_against_independent_facts():
    ok = {c: keying.evidence("keyed", digest="d", items=1) for c in keying.CATEGORIES}
    keying.assert_coverage(ok, [], {"python": True, "node_dirs": True, "inputs": 1, "argv": 1, "repos": 1})
    absent = keying.evidence("absent", check="looked")
    for cat, expect in (("interpreter", {"python": True}), ("program", {"program": True}),
                        ("node_deps", {"node_dirs": True}), ("tools", {"tools": 1}),
                        ("path_tokens", {"tokens": 2}), ("code_paths", {"pythonpath": 1})):
        with pytest.raises(AssertionError):
            keying.assert_coverage({**ok, cat: absent}, [], expect)
    with pytest.raises(AssertionError):
        keying.assert_coverage({**ok, "env_other": keying.evidence("observed", names=["A"])}, [], {"observable": 3})
    with pytest.raises(AssertionError):
        keying.assert_coverage({**ok, "inputs": keying.evidence("keyed", digest="d", items=1)}, [], {"inputs": 2})
    with pytest.raises(AssertionError):
        keying.assert_coverage({**ok, "node_deps": keying.evidence("keyed", digest="d", items=0)}, [])


# ---------------------------------------------------------------- R5 minor 2: the help says what the code does

def test_the_help_texts_match_the_behaviour(proj, capsys):
    text = cli.build_parser().format_help()
    assert "not recomputed" not in text and "recomputed now" in text
    assert "overrides" not in text
    proj.write(single(proj))
    assert proj.run_plain(capsys, "--resume", "--no-cache")[0] == 2


def test_the_gate_derivation_is_documented():
    text = DOCS.read_text(encoding="utf-8")
    for needle in ("run-level", "not run in this invocation", "dirty tree", "evidence"):
        assert needle in text, needle
