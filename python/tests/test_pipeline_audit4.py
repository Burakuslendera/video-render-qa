"""Regression tests for round 4 of the independent audit of pipeline-run (PR #48, head 5cf2d86).

Decision of round 4: implicit inputs cannot be proven complete without access tracing, so an incomplete key must
never be able to produce a wrong FINAL result. The cache is opt-in and best-effort; a cache hit is never final.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pipeline_helpers import PY, Proj, git
from render_qa import gates
from render_qa.pipeline import keying
from test_pipeline_audit2 import single
from test_pipeline_audit3 import fake_tool, stage_of, with_path

DOCS = Path(__file__).resolve().parents[2] / "docs" / "PIPELINE.md"


@pytest.fixture
def proj(tmp_path):
    return Proj(tmp_path)


def gate_doc(proj) -> dict:
    return gates.read(proj.root / ".pipeline" / "gate-result.json")


# ---------------------------------------------------------------- 1, 2: the cache is opt-in and never final

def test_by_default_every_stage_runs_and_the_result_can_be_final(proj, capsys):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run_plain(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}      # not reused
    assert proj.runs("s1") == 2
    assert proj.table()["label"] == "final"


def test_a_cache_hit_is_reused_only_with_cache_and_is_never_final(proj, capsys):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0
    code, out, _ = proj.run_plain(capsys, "--cache")
    assert code == 0 and proj.statuses() == {"s1": "CACHE"} and proj.runs("s1") == 1
    t = proj.table()
    assert t["label"] == "preliminary" and any("cache hit" in w and "best-effort" in w for w in t["label_reasons"])
    code, _, _ = proj.run_plain(capsys, "--cache", "--strict-cache")
    assert code == 0 and proj.statuses() == {"s1": "CACHE"} and proj.table()["label"] == "preliminary"


def test_resume_reuses_a_completed_stage_but_is_labelled_preliminary(proj, capsys):
    proj.write(proj.chain(2))
    assert proj.run_plain(capsys)[0] == 0
    assert proj.run_plain(capsys, "--resume")[0] == 0
    assert proj.statuses() == {"s1": "CACHE", "s2": "CACHE"} and proj.table()["label"] == "preliminary"


def test_cache_and_no_cache_exclude_each_other(proj, capsys):
    proj.write(single(proj))
    assert proj.run_plain(capsys, "--cache")[0] == 0                       # the flag itself works ...
    assert proj.run_plain(capsys, "--cache", "--no-cache")[0] == 2         # ... and excludes --no-cache


# ---------------------------------------------------------------- 3: preliminary reaches gate-result/1

def test_a_cache_hit_is_warn_in_the_gate_document_never_pass(proj, capsys):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0
    assert gates.overall(gate_doc(proj)) == "PASS"
    assert proj.run_plain(capsys, "--cache")[0] == 0                      # exit code stays 0 ...
    doc = gate_doc(proj)
    assert gates.overall(doc) == "WARN"                                    # ... but an outside consumer sees WARN
    row = doc["gates"][0] if "gates" in doc else doc["rows"][0]
    text = json.dumps(row)
    assert "preliminary: cache hit s1" in text


def test_drift_names_reach_the_gate_document(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0
    monkeypatch.setenv("LC_ALL", "x")
    assert proj.run_plain(capsys, "--cache")[0] == 0
    doc = gate_doc(proj)
    assert gates.overall(doc) == "WARN" and "drift LC_ALL" in json.dumps(doc)


# ---------------------------------------------------------------- 4: shell noise, env_ignore, sticky drift

SHELL_NOISE = {"GCM_INTERACTIVE": "never", "GIT_ASKPASS": "x", "GIT_TERMINAL_PROMPT": "0", "NO_COLOR": "1",
               "PATHEXT": ".COM;.EXE", "PLINK_PROTOCOL": "ssh", "PSEXECUTIONPOLICYPREFERENCE": "Bypass"}


def test_the_measured_shell_noise_is_not_drift(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0
    for k, v in SHELL_NOISE.items():
        monkeypatch.setenv(k, v)
    assert proj.run_plain(capsys, "--cache")[0] == 0
    assert stage_of(proj)["drift"] == []


def test_env_ignore_silences_the_observation_too(proj, capsys, monkeypatch):
    proj.write('[pipeline]\nrepo = "."\nenv_ignore = ["MY_EDITOR_THING"]\n' + single(proj).split("\n", 2)[2])
    assert proj.run_plain(capsys)[0] == 0
    monkeypatch.setenv("MY_EDITOR_THING", "changed")
    assert proj.run_plain(capsys, "--cache")[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    assert stage_of(proj)["drift"] == []


def test_a_clean_run_records_the_observation_again_so_drift_is_not_sticky(proj, capsys, monkeypatch):
    proj.write(single(proj))
    assert proj.run_plain(capsys)[0] == 0
    monkeypatch.setenv("LC_ALL", "x")
    assert proj.run_plain(capsys, "--cache")[0] == 0 and stage_of(proj)["drift"] == ["LC_ALL"]
    assert proj.run_plain(capsys, "--no-cache")[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert proj.run_plain(capsys, "--cache")[0] == 0
    assert proj.statuses() == {"s1": "CACHE"} and stage_of(proj)["drift"] == []


def test_observed_hashes_are_salted_per_work_directory(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COMPUTERNAME_LIKE", "same-low-entropy-value")
    out = []
    for n in ("a", "b"):
        (tmp_path / n).mkdir()
        p = Proj(tmp_path / n)
        p.write(single(p))
        assert p.run_plain(capsys)[0] == 0
        out.append(json.loads((p.root / ".pipeline" / "stages" / "s1" / "observed.json").read_text(encoding="utf-8"))["env"])
    assert "COMPUTERNAME_LIKE" in out[0] and "COMPUTERNAME_LIKE" in out[1]
    assert out[0]["COMPUTERNAME_LIKE"] != out[1]["COMPUTERNAME_LIKE"]


# ---------------------------------------------------------------- 5: node dependencies, discriminating coverage

def _node_project(proj):
    (proj.root / ".gitignore").write_text("ignored/\npipeline.toml\nnode_modules/\n", encoding="utf-8")
    git(proj.root, "add", ".gitignore")
    git(proj.root, "commit", "-q", "-m", "ignore node_modules")
    pkg = proj.root / "node_modules" / "fakepkg"
    pkg.mkdir(parents=True)
    (pkg / "index.js").write_text("module.exports = 'remotion-4.0.547';\n", encoding="utf-8")
    (proj.root / "app.mjs").write_text("// stage script\n", encoding="utf-8")
    git(proj.root, "add", "app.mjs")
    git(proj.root, "commit", "-q", "-m", "app")
    return pkg / "index.js"


def test_a_git_ignored_node_dependency_that_changes_is_not_a_stale_cache(proj, capsys):
    index = _node_project(proj)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", "--text", "app.mjs"], outputs={"o": "out/s1.txt"}))
    assert proj.run(capsys)[0] == 0 and proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "CACHE"}
    index.write_text("module.exports = 'remotion-4.0.548-and-more';\n", encoding="utf-8")
    assert proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}


def test_a_node_dependency_tree_that_cannot_be_keyed_makes_the_stage_not_cacheable(proj, capsys, monkeypatch):
    _node_project(proj)
    proj.write('[pipeline]\nrepo = "."\n' + proj.stage("s1", ["--out", "{out:o}", "--text", "app.mjs"], outputs={"o": "out/s1.txt"}))

    def boom(d):
        raise OSError(5, "subdirectory x cannot be read (Access is denied)")
    monkeypatch.setattr(keying, "node_modules_stats", boom)
    assert proj.run(capsys)[0] == 0 and proj.run(capsys)[0] == 0 and proj.statuses() == {"s1": "PASS"}
    assert any("node_modules" in n and "cannot be keyed" in n for n in stage_of(proj)["notes"])


def test_a_stage_without_node_has_no_node_deps(proj, capsys):
    proj.write(single(proj))
    r = __import__("render_qa.pipeline.runner", fromlist=["x"])
    from render_qa.pipeline import manifest as mf
    run = r.Runner(mf.load(proj.manifest_path), r.Options())
    run.evaluate(run.m.stages[0])
    assert run._cov["s1"]["node_deps"]["status"] == "absent" and run._cov["s1"]["node_deps"]["check"]


PROBE_NAMES = ("_probe_program", "_probe_python", "_probe_code_paths", "_probe_tools", "_probe_node", "_probe_tokens")


@pytest.mark.parametrize("probe", PROBE_NAMES)
def test_a_probe_that_is_skipped_is_an_internal_error_not_a_silent_key(proj, capsys, monkeypatch, probe):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setattr(keying, probe, lambda pc: None)                   # the mutant: this probe never looks
    assert proj.run(capsys)[0] == 4


def test_the_coverage_check_also_runs_for_the_upstream_check_of_only(proj, capsys, monkeypatch):
    proj.write(proj.chain(2))
    assert proj.run(capsys)[0] == 0
    monkeypatch.setattr(keying, "_probe_node", lambda pc: None)
    assert proj.run(capsys, "--only", "s2")[0] == 4


def test_every_probe_of_a_real_stage_sets_its_own_category(proj):
    from render_qa.pipeline import manifest as mf, runner
    proj.write(single(proj))
    run = runner.Runner(mf.load(proj.manifest_path), runner.Options())
    run.evaluate(run.m.stages[0])
    assert set(run._cov["s1"]) == set(keying.CATEGORIES)
    assert all(e["status"] in keying.COVERAGE for e in run._cov["s1"].values())


# ---------------------------------------------------------------- 6: minors

def test_a_declared_tool_is_asked_for_its_version_once_per_content_and_never_in_a_dry_run(proj, capsys, monkeypatch):
    count = proj.side / "tool.count"
    d = proj.side / "bin"
    d.mkdir()
    if os.name == "nt":
        (d / "faketool.cmd").write_text('@echo run>> "%FAKE_COUNT%"\r\n@echo v1\r\n', encoding="utf-8")
    else:
        f = d / "faketool"
        f.write_text('#!/bin/sh\necho run >> "$FAKE_COUNT"\necho v1\n', encoding="utf-8")
        f.chmod(0o755)
    monkeypatch.setenv("FAKE_COUNT", str(count))
    with_path(monkeypatch, d)
    proj.write('[pipeline]\nrepo = "."\ntools = ["faketool"]\n' + single(proj).split("\n", 2)[2])
    assert proj.run_plain(capsys, "--dry-run")[0] == 0
    assert not count.exists()                                             # a dry run starts nothing
    assert proj.run_plain(capsys)[0] == 0 and proj.run_plain(capsys)[0] == 0 and proj.run_plain(capsys)[0] == 0
    assert len(count.read_text().split()) == 1                            # once for this file content


def test_drift_of_a_reused_upstream_stage_is_visible_with_only(proj, capsys, monkeypatch):
    proj.write(proj.chain(2))
    assert proj.run_plain(capsys)[0] == 0
    monkeypatch.setenv("LC_ALL", "x")
    assert proj.run_plain(capsys, "--only", "s2")[0] == 0
    row = stage_of(proj, "s1")
    assert row["status"] == "SKIP" and row["drift"] == ["LC_ALL"]


def test_the_contract_is_documented():
    text = DOCS.read_text(encoding="utf-8")
    for needle in ("--cache", "best-effort", "not proof", "never final", "preliminary: cache hit", "node_modules",
                   "env_ignore", "bare module", "salt"):
        assert needle in text, needle
