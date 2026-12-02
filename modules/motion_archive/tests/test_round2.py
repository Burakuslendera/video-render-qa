"""Round-2 audit fixes: MAJOR-5 (commit() validation last guard) and mutants A10 / A03 / A01."""
from __future__ import annotations

import pytest

from conftest import entry_ids, forge, gate, open_archive, verify_doc
from motion_archive.archive import Archive
from motion_archive.errors import LintFailure, UsageError
from motion_archive.lint import Rules
from motion_archive.schema import LINE_MAX


def test_prepare_rejects_schema_invalid_event(env):
    arc = open_archive(env)
    with pytest.raises(UsageError, match="schema"):
        arc.prepare("annotate", {"target": "not-an-entry-id", "set": {"bogus": 1}})


def test_verify_ar07_fails_on_forged_lint_violation(env):
    assert env.add(1).code == 0
    mid = entry_ids(env)[0]
    code, doc = verify_doc(env)
    assert code == 0 and gate(doc, "AR07")["status"] == "PASS"

    forge(env, "annotate", {"target": mid, "set": {"tags_add": ["\u00e7al\u0131\u015fma"]}})
    code, doc = verify_doc(env)
    assert code == 1
    assert gate(doc, "AR07")["status"] == "FAIL"
    assert gate(doc, "AR07")["value"] >= 1


def test_commit_refuses_non_ascii_and_lint_violations_without_prepare(env):
    assert env.add(1).code == 0
    mid = entry_ids(env)[0]
    arc = open_archive(env)
    before = env.lines()
    non_ascii = "\u00e7al\u0131\u015fma"
    email = "user" + "@" + "example.org"

    with pytest.raises(LintFailure):
        arc.prepare("annotate", {"target": mid, "set": {"tags_add": [non_ascii]}})

    ev_non_ascii = arc.build_event("annotate", {"target": mid, "set": {"tags_add": [non_ascii]}})
    ev_email = arc.build_event("annotate", {"target": mid, "set": {"tags_add": [email]}})
    with arc.lock():
        with pytest.raises(LintFailure):
            arc.commit(ev_non_ascii)
        with pytest.raises(LintFailure):
            arc.commit(ev_email)

    arc_no_ascii = Archive(arc.cfg, rules=Rules(ascii_only=False))
    with arc_no_ascii.lock():
        with pytest.raises(LintFailure):
            arc_no_ascii.commit(ev_non_ascii)

    assert env.lines() == before
    assert env.run("ls").code == 0
    assert env.add(2).code == 0
    assert verify_doc(env)[0] == 0


def test_commit_refuses_schema_invalid_event_and_does_not_brick_part(env):
    assert env.add(1).code == 0
    arc = open_archive(env)
    before = env.lines()

    ev_bad = arc.build_event("annotate", {"target": "not-an-entry-id", "set": {"bogus": 1}})
    with arc.lock():
        with pytest.raises(UsageError, match="schema"):
            arc.commit(ev_bad)
        with pytest.raises(UsageError, match="schema"):
            arc.commit({"event": "bogus"})

    assert env.lines() == before
    assert env.run("ls").code == 0
    assert env.add(2).code == 0
    assert verify_doc(env)[0] == 0


def test_commit_refuses_mismatched_event_id_and_oversized_line(env):
    assert env.add(1).code == 0
    arc = open_archive(env)
    before = env.lines()

    ev_tampered = arc.prepare("plan", {"doc": "sha256:" + "a" * 64, "totals": {}})
    ev_tampered["totals"] = {"tampered": 1}

    ev_big = arc.build_event("plan", {"doc": "sha256:" + "b" * 64, "totals": {"pad": "x" * (LINE_MAX + 128)}})
    with arc.lock():
        with pytest.raises(UsageError, match="event_id"):
            arc.commit(ev_tampered)
        with pytest.raises(UsageError, match="64 KiB"):
            arc.commit(ev_big)

    assert env.lines() == before
    assert verify_doc(env)[0] == 0
