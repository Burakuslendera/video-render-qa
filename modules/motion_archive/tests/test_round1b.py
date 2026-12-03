"""Round-1 mutation follow-up: verify-gate branches that no earlier test pinned (AR11 NOTM, AR13 bands, AR15, AR17)."""
from __future__ import annotations

import json

import synth
from conftest import entry_ids, gate, make_env, verify_doc
from motion_archive import ids
from test_runjson import make_run, runenv  # noqa: F401  (runenv is a fixture)

APPLIES = '\n[import.applies]\nmotion = ["G01"]\n'


def _rewrite_first_event(env, mutate):
    part = env.parts()[0]
    lines = part.read_bytes().splitlines()
    ev = json.loads(lines[0])
    mutate(ev)
    ev["event_id"] = ids.event_id(ev)
    lines[0] = ids.canonical_line(ev).rstrip(b"\n")
    part.write_bytes(b"\n".join(lines) + b"\n")


def test_ar11_is_not_measured_when_the_applies_list_is_gone(tmp_path):
    e = make_env(tmp_path, config_extra=APPLIES)
    d = e.clip_files(1)
    gp = synth.write_json(e.work / "g.json", synth.gate_doc([("G01", "PASS", 0.1, {})]))
    assert e.run(*e.add_args(d, "--gates", gp, "--group", "stable")).code == 0
    code, doc = verify_doc(e)
    assert code == 0 and gate(doc, "AR11")["status"] == "PASS"
    cfg = e.base / "motion-archive.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(APPLIES, ""), encoding="utf-8")
    _, doc = verify_doc(e)
    assert gate(doc, "AR11")["status"] == "NOTM"            # a stable label that cannot be re-derived is not a PASS


def test_ar13_bands_follow_the_share_of_the_quota(tmp_path):
    e = make_env(tmp_path)
    assert e.add(1).code == 0
    _, doc = verify_doc(e)
    total = gate(doc, "AR13")["detail"]["bytes"]
    assert total > 0 and gate(doc, "AR13")["status"] == "PASS"
    cfg = e.base / "motion-archive.toml"
    text = cfg.read_text(encoding="utf-8")
    seen = {}
    for share in (0.2, 0.6, 0.95):
        quota = total / share / (1 << 30)
        cfg.write_text(text + f"\n[budget]\nlfs_quota_gib = {quota!r}\n", encoding="utf-8")
        _, doc = verify_doc(e)
        seen[share] = gate(doc, "AR13")["status"]
    assert seen == {0.2: "PASS", 0.6: "WARN", 0.95: "FAIL"}


def test_ar15_fails_when_the_clip_is_not_an_output_of_the_stored_run(runenv):  # noqa: F811
    e, repo = runenv
    args = lambda d, p: ["add", "--l1", d / "clip.npz", "--model", d / "model.xml", "--l0", d / "l0.json",
                         "--run-json", p, "--backend", "cpu"]
    d1, d2 = e.clip_files(1), e.clip_files(2)
    p1, _ = make_run(e, repo, d1)
    p2, rec2 = make_run(e, repo, d2)
    assert e.run(*args(d1, p1)).code == 0 and e.run(*args(d2, p2)).code == 0
    _, doc = verify_doc(e)
    assert gate(doc, "AR15")["status"] == "PASS"
    second = json.loads(e.events()[1]["entry"]["provenance"]["run_object"] and json.dumps(e.events()[1]["entry"]["provenance"]))

    def swap(ev):                                           # entry 1 now cites the run record of clip 2
        ev["entry"]["provenance"]["run_object"] = second["run_object"]
        ev["entry"]["provenance"]["run_digest"] = second["run_digest"]

    _rewrite_first_event(e, swap)
    code, doc = verify_doc(e)
    assert code == 1 and gate(doc, "AR15")["status"] == "FAIL"


def test_ar17_warns_when_two_observations_disagree_about_the_layers(env):
    d = env.clip_files(1)
    assert env.run(*env.add_args(d)).code == 0
    _, doc = verify_doc(env)
    assert gate(doc, "AR17")["status"] == "PASS"
    l0 = json.loads((d / "l0.json").read_text(encoding="utf-8"))
    l0["seed"]["entropy"] += 1
    synth.write_json(d / "l0.json", l0)
    import os
    os.environ["MOTION_ARCHIVE_TEST_NOW"] = "2026-11-30T13:00:00Z"
    try:
        assert env.run(*env.add_args(d)).code == 0
    finally:
        del os.environ["MOTION_ARCHIVE_TEST_NOW"]
    assert len(entry_ids(env)) == 1
    _, doc = verify_doc(env)
    g = gate(doc, "AR17")
    assert g["status"] == "WARN" and g["value"] == 1


def test_ar14_fails_when_a_stored_clip_is_not_a_valid_motion_l1(env):
    assert env.add(1).code == 0
    _, doc = verify_doc(env)
    assert gate(doc, "AR14")["status"] == "PASS"
    obj = next((env.base / "archive" / "objects").rglob("*.npz"))
    obj.write_bytes(b"this is not an npz archive")
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR14")["status"] == "FAIL" and gate(doc, "AR14")["value"] == 1


def test_a_gate_whose_status_is_not_acceptable_is_not_a_measurement_even_with_a_good_verdict():
    from motion_archive import quality
    base = {"repos": {"engine": {"dirty": False}, "producer": {"dirty": False}},
            "tools": {"mujoco": "3", "numpy": "2", "python": "3.12"}, "backend": {"kind": "cpu"}}
    doc = "sha256:" + "a" * 64
    assert quality.compute_quality(base, {"G01": {"verdict": "PASS", "status": "PASS", "doc": doc}}, ["G01"]) == "final"
    for status in ("FAIL", "NOTM", "SKIP"):
        assert quality.compute_quality(base, {"G01": {"verdict": "PASS", "status": status, "doc": doc}}, ["G01"]) \
            == "preliminary"


def test_confirmation_keys_are_closed_per_mode():
    from motion_archive import human
    t = {"schema": "human-confirmation/1", "mode": "terminal", "typed": "2"}
    lg = {"schema": "human-confirmation/1", "mode": "log", "quote": "a decent quote", "quote_at": "2026-12-01 10:00"}
    assert human.validate_confirmation(t) == [] and human.validate_confirmation(lg) == []
    assert human.validate_confirmation({**t, "extra": 1})
    assert human.validate_confirmation({**t, "quote_at": "2026-12-01 10:00"})
    assert human.validate_confirmation({**lg, "typed": "2"})


def test_ops_retract_asks_for_confirmation_up_front_for_a_retraction_of_a_confirmed_retraction(env):
    import pytest
    from conftest import TERMINAL, select_fields, setup_preview
    from motion_archive import human, ops
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [mids[1]], TERMINAL("1")))
        r1 = arc.append("retract", {"target_event": sel["event_id"], "reason": "no",
                                    "confirmation": TERMINAL(sel["event_id"][:8])})
    assert ops.decision_target(arc, r1["event_id"][:12]) == r1["event_id"]
    with pytest.raises(human.ConfirmationRefused, match="retracting a decision needs a human confirmation"):
        ops.retract(arc, r1["event_id"], "oops")


def test_a_log_quote_shorter_than_the_minimum_is_a_binding_problem_on_its_own():
    from motion_archive import human
    conf = {"quote": "abcd", "quote_at": "2026-12-01 10:00"}
    ev = {"event": "retract", "target_event": "abcd1234ef56" + "0" * 52}
    problems = human.log_binding_problems(ev, conf, "abcd1234")
    assert any("at least" in p for p in problems)
    row = "2026-12-01 10:00 retract abcd1234ef56"
    assert human.log_binding_problems(ev, {**conf, "quote": row}, "abcd1234") == []


def test_add_group_stable_is_refused_unless_classify_calls_the_clip_stable(tmp_path):
    e = make_env(tmp_path, config_extra=APPLIES)
    d = e.clip_files(1)
    bad = synth.write_json(e.work / "bad.json", synth.gate_doc([("G01", "FAIL", 1, {})]))
    r = e.run(*e.add_args(d, "--gates", bad, "--group", "stable"))
    assert r.code == 2 and "classify" in r.err and e.lines() == []
    good = synth.write_json(e.work / "good.json", synth.gate_doc([("G01", "PASS", 0.1, {})]))
    assert e.run(*e.add_args(d, "--gates", good, "--group", "stable")).code == 0
