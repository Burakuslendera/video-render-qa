"""A3 branches not covered elsewhere: adapter contract errors, apply-time re-checks, takes with several motions,
human-confirmation modes, verify AR32/AR09 interplay."""
from __future__ import annotations

import json

import pytest

from a3_helpers import make_a3, write_clip
from conftest import entry_ids, gate, open_archive, verify_doc
from motion_archive import ids, importer
from motion_archive import gates_runner as gr


@pytest.mark.parametrize("mode,code,msg", [
    ("nomodel", 1, "could not be loaded"),
    ("badl0", 2, "l0 must hold exactly"),
    ("outside", 1, "could not be loaded"),
    ("take_nofile", 1, "could not be loaded"),
    ("take_nomotion", 1, "could not be loaded"),
    ("two_parts", 1, "could not be loaded"),
])
def test_adapter_contract_violations_stop_the_plan(tmp_path, monkeypatch, mode, code, msg):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", mode)
    write_clip(a.legacy, "walk")
    r = a.plan(adapter="toy-mut")
    assert r.code == code and msg in r.err, r
    assert a.env.events() == [] and entry_ids(a.env) == []


def test_take_with_two_extracted_motions(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", "multi_take")
    f = write_clip(a.legacy, "walk")
    rp = a.plan(adapter="toy-mut")
    assert rp.code == 0, rp
    sha = a.plan_sha(rp)
    c = a.plan_doc(sha)["candidates"][0]
    assert [m["label"] for m in c["motions"]] == ["left", "right"] and c["take_id"] == ids.take_id(ids.sha256_file(f))
    a.approve(sha)
    r = a.apply(sha)
    assert r.code == 0, r
    f_ = open_archive(a.env).fold()
    assert sorted(e.kind for e in f_.entries.values()) == ["motion", "motion", "take"]
    aliases = sorted(al for e in f_.entries.values() for al in e.latest["entry"]["aliases"])
    assert aliases == ["walk-left", "walk-right"]
    kids = [e for e in f_.entries.values() if e.kind == "motion"]
    assert all(k.latest["entry"]["take"]["id"] == c["take_id"] for k in kids)
    assert {k.latest["entry"]["take"]["label"] for k in kids} == {"left", "right"}
    assert all(k.latest["entry"]["parents"] and ":extract:" in k.latest["entry"]["parents"][0]["id"] + k.latest["entry"]["parents"][0].get("relation", "")
               or k.latest["entry"]["parents"] for k in kids)
    assert verify_doc(a.env)[0] == 0


def test_motion_ids_drift_between_plan_and_apply(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, plugin=True)
    monkeypatch.setenv("A3_MODE", "")
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan(adapter="toy-mut"))
    a.approve(sha)
    lines = a.env.lines()
    monkeypatch.setenv("A3_DRIFT", "1")
    r = a.apply(sha)
    assert r.code == 1 and "other motion ids" in r.err
    assert a.env.lines() == lines and not list(a.zips.iterdir())


def test_planned_source_removed_before_apply(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    f = write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    f.unlink()
    (a.legacy / "walk.json").unlink()
    r = a.apply(sha)
    assert r.code == 1 and "no longer exists" in r.err and entry_ids(a.env) == []


def test_cached_gate_document_missing_asks_for_a_new_plan(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    a.approve(sha)
    cache = a.env.base / "archive" / ".pending" / f"import-{sha[:12]}" / "gates"
    for p in cache.iterdir():
        p.unlink()
    r = a.apply(sha)
    assert r.code == 1 and "run the plan again" in r.err and entry_ids(a.env) == []


def test_plan_object_must_be_a_plan(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    assert a.approve("f" * 64).code == 1                          # no such object
    arc = open_archive(a.env)
    with arc.lock():
        ref = arc.store.put(b'{"schema": "other/1"}\n', "json", label="x")
    assert a.approve(ref[7:]).code == 1
    assert a.approve(sha).code == 0


def test_log_mode_approve_needs_quote_and_apply_follows(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha = a.plan_sha(a.plan())
    log = tmp_path / "outside" / "decisions.txt"
    log.parent.mkdir()
    row = f"2026-12-02 10:00 approve plan {sha[:12]} ; I approve the import plan"
    log.write_text(row + "\n", encoding="utf-8")
    assert a.env.run("decisions", "init", log).code == 0
    r = a.env.run("import-legacy", "approve", "--plan", sha)
    assert r.code == 2, r                                         # --quote is required
    r = a.env.run("import-legacy", "approve", "--plan", sha, "--quote", row,
                  "--quote-at", "2026-12-02 10:00")
    assert r.code == 0, r
    assert a.apply(sha).code == 0


def test_verify_ar32_and_orphans_after_full_import(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    write_clip(a.legacy, "two", bad=True)
    d = a.delivery("vid", **a.chain("vid", ["one.npz", "two.npz"]))
    sha, r = a.full("--delivery", d)
    assert r.code == 0, r
    code, v = verify_doc(a.env)
    assert code == 0
    assert gate(v, "AR32")["status"] == "PASS" and gate(v, "AR09")["status"] in ("PASS", "SKIP")


def test_orphan_check_still_flags_a_stray_object(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "one")
    sha, r = a.full()
    arc = open_archive(a.env)
    with arc.lock():
        arc.store.put(b'{"schema": "delivery/1", "note": "stray"}\n', "json", label="stray")
    code, v = verify_doc(a.env)
    assert gate(v, "AR09")["status"] in ("WARN", "FAIL")


def test_gate_runner_start_failure_and_workers(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch, extra_cfg="")
    f = write_clip(a.legacy, "walk")
    cfg = gr.GateConfig.from_config(open_archive(a.env).cfg)
    assert cfg.worker_count(3) == 3 and cfg.worker_count(0) >= 1 and cfg.worker_count() >= 1
    assert cfg.all_ids() == ["T01", "T02"]
    monkeypatch.setattr(gr.subprocess, "run", lambda *a_, **k: (_ for _ in ()).throw(PermissionError("x")))
    run = gr.run_gates_detailed([f], "motion", cfg, 1, base=a.env.base)[f]
    assert run.summaries["T01"]["verdict"] == "NOTM" and "could not be started" in run.notes["T01"]


def test_import_report_next_step_mentions_drill(tmp_path, monkeypatch):
    a = make_a3(tmp_path, monkeypatch)
    write_clip(a.legacy, "walk")
    sha, r = a.full()
    rep = json.loads(r.out.strip().splitlines()[-1])
    assert "drill" in rep["next"] and rep["originals_zip_members"] == 2 and rep["bytes"] > 0
