"""Round-1 audit fixes: B1 (terminal confirmation only from a console), B2 (retract chains), M2-M7, M9."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import conftest
import synth
from conftest import (TERMINAL, UNISSUED, FakeTTY, entry_ids, forge, gate, make_env, open_archive, select_fields, select_row,
                      setup_preview, verify_doc)
from motion_archive import catalog, human
from motion_archive.errors import ArchiveError

HERE = conftest.HERE


def _clean_env(**extra):
    e = dict(os.environ)
    e.pop(human.HOOK_ENV, None)
    e.update(extra)
    return e


def _py(code: str, *args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, env=None):
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], stdin=stdin, stdout=stdout,
                          stderr=subprocess.PIPE, text=True, env=env or _clean_env(), timeout=120)


# ---------------------------------------------------------------- B1

def test_b1_terminal_confirmation_is_refused_without_a_console_in_a_real_process():
    code = ("from motion_archive import human\n"
            "try:\n    human.terminal_confirmation('1')\n    print('ISSUED')\n"
            "except human.ConfirmationRefused:\n    print('REFUSED')\n")
    for stdin, stdout in ((subprocess.DEVNULL, subprocess.PIPE), (subprocess.DEVNULL, subprocess.DEVNULL),
                          (subprocess.PIPE, subprocess.PIPE)):
        r = _py(code, stdin=stdin, stdout=stdout)
        if stdout == subprocess.PIPE:
            assert r.stdout.strip() == "REFUSED", (stdin, stdout, r.stdout, r.stderr)
        else:
            assert r.returncode == 0, r.stderr                     # NUL for both: must also be REFUSED (nothing printed)


def test_b1_nul_device_is_not_a_console():
    code = ("import sys\nfrom motion_archive import human\n"
            "sys.exit(0 if (not human._real_console(sys.stdin) and not human._real_console(sys.stdout)) else 7)\n")
    r = _py(code, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr


def test_b1_a_duck_typed_terminal_is_refused_unless_the_test_hook_is_set(monkeypatch):
    monkeypatch.delenv(human.HOOK_ENV, raising=False)
    with pytest.raises(human.ConfirmationRefused):
        human.terminal_confirmation("1", stdin=FakeTTY(), stdout=FakeTTY())
    with pytest.raises(human.ConfirmationRefused):
        human.prompt_terminal("n? ", stdin=FakeTTY("1\n"), stdout=FakeTTY())


def test_b1_the_writer_refuses_a_terminal_confirmation_that_was_not_issued_here(env):
    arc, mids, pv = setup_preview(env)
    before = env.lines()
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused, match="interactive terminal"):
            arc.append("select", select_fields(pv, mids[0], [], UNISSUED("1")))
        with pytest.raises(human.ConfirmationRefused, match="interactive terminal"):
            arc.commit(arc.prepare("select", select_fields(pv, mids[0], [], UNISSUED("1"))))
    assert env.lines() == before


def test_b1_an_issued_confirmation_is_single_use(env):
    arc, mids, pv = setup_preview(env)
    conf = TERMINAL("1")
    with arc.lock():
        arc.append("select", select_fields(pv, mids[0], [], conf))
        with pytest.raises(human.ConfirmationRefused, match="interactive terminal"):
            arc.append("select", select_fields(pv, mids[0], [], conf))


def test_b1_cli_retract_of_a_decision_without_a_console_exits_2_in_a_real_process(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [], TERMINAL("1")))
    n = len(env.lines())
    r = env.sub("retract", "--event", sel["event_id"], "--reason", "r", env=_clean_env())
    assert r.code == 2 and "interactive terminal" in r.err
    assert len(env.lines()) == n


# ---------------------------------------------------------------- B2

def _confirmed_retraction(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [mids[1]], TERMINAL("1")))
        r1 = arc.append("retract", {"target_event": sel["event_id"], "reason": "no",
                                    "confirmation": TERMINAL(sel["event_id"][:8])})
    return arc, mids, pv, sel, r1


def test_b2_unconfirmed_retract_of_a_confirmed_retraction_is_refused_and_changes_nothing(env):
    arc, mids, pv, sel, r1 = _confirmed_retraction(env)
    assert arc.fold().entries[mids[0]].selected_in == []
    n = len(env.lines())
    r = env.run("retract", "--event", r1["event_id"], "--reason", "oops")             # no console
    assert r.code == 2 and "interactive terminal" in r.err
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused):
            arc.append("retract", {"target_event": r1["event_id"], "reason": "oops"})
    assert len(env.lines()) == n
    assert arc.fold().entries[mids[0]].selected_in == []


def test_b2_a_forged_unconfirmed_undo_stays_inert_and_ar33_fails(env):
    arc, mids, pv, sel, r1 = _confirmed_retraction(env)
    forge(env, "retract", {"target_event": r1["event_id"], "reason": "sneaky"})
    f = arc.fold()
    assert f.entries[mids[0]].selected_in == []                                       # the decision stays retracted
    assert r1["event_id"] in f.effective
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"


def test_b2_a_confirmed_undo_does_reactivate_the_decision(env):
    arc, mids, pv, sel, r1 = _confirmed_retraction(env)
    with arc.lock():
        arc.append("retract", {"target_event": r1["event_id"], "reason": "again",
                               "confirmation": TERMINAL(r1["event_id"][:8])})
    assert arc.fold().entries[mids[0]].selected_in == [sel["event_id"]]
    assert verify_doc(env)[0] == 0


def test_b2_needs_confirmation_follows_the_whole_chain(env):
    arc, mids, pv, sel, r1 = _confirmed_retraction(env)
    ev = arc.fold().events
    assert catalog.needs_confirmation(ev, sel["event_id"]) and catalog.needs_confirmation(ev, r1["event_id"])
    assert not catalog.needs_confirmation(ev, pv["event_id"])


# ---------------------------------------------------------------- M2 (log mode binds the decision)

def _log_arc(tmp_path, text):
    e = make_env(tmp_path)
    logf = tmp_path / "outside" / "decisions.txt"
    logf.parent.mkdir()
    logf.write_text(text, encoding="utf-8")
    assert e.run("decisions", "init", logf).code == 0
    arc, mids, pv = setup_preview(e)
    return e, logf, arc, mids, pv


def test_m2_a_log_quote_that_names_nothing_is_refused(tmp_path):
    e, logf, arc, mids, pv = _log_arc(tmp_path, "2026-12-01 10:00 notes about the weather\n")
    n = len(e.lines())
    conf = {"schema": "human-confirmation/1", "mode": "log", "quote": "e", "quote_at": "0"}
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused):
            arc.append("select", select_fields(pv, mids[0], [], conf))
        with pytest.raises(human.ConfirmationRefused, match="decision row"):
            arc.append("select", select_fields(pv, mids[0], [], {**conf, "quote": "weather notes", "quote_at": "0"}))
    assert len(e.lines()) == n


def test_m2_a_quote_must_hold_the_answer_video_and_slot(tmp_path):
    text = "2026-12-01 10:00 I pick candidate 1 for vid slot1 now\n"
    e, logf, arc, mids, pv = _log_arc(tmp_path, text)
    good = human.log_confirmation("I pick candidate 1 for vid slot1 now", "2026-12-01 10:00", logf)
    for q in ("I pick candidate 2 for vid slot1 now", "I pick candidate 1 for other slot1 now",
              "I pick candidate 1 for vid slot9 now"):
        logf.write_text(text + f"2026-12-01 10:01 {q}\n", encoding="utf-8")
        c = {**good, "quote": q, "quote_at": "2026-12-01 10:01"}
        with arc.lock():
            with pytest.raises(human.ConfirmationRefused):
                arc.append("select", select_fields(pv, mids[0], [], c))


def test_m2_one_quote_confirms_one_decision_only(tmp_path):
    e, logf, arc, mids, pv = _log_arc(tmp_path, "notes\n")
    q, at = select_row(pv, 1)
    logf.write_text(q + "\n", encoding="utf-8")
    conf = human.log_confirmation(q, at, logf)
    with arc.lock():
        first = arc.append("select", select_fields(pv, mids[0], [], conf))
        with pytest.raises(human.ConfirmationRefused, match="already confirm"):
            arc.append("select", select_fields(pv, mids[0], [mids[1]], conf))
    # a forged second use is inert and AR33 fails; the earliest keeps the quote
    forge(e, "select", select_fields(pv, mids[0], [mids[2]], conf), created="2099-01-01T00:00:00Z")
    f = arc.fold()
    assert f.entries[mids[0]].selected_in == [first["event_id"]]
    assert gate(verify_doc(e)[1], "AR33")["status"] == "FAIL"


# ---------------------------------------------------------------- M3

def test_m3_commit_refuses_without_the_writer_lock(env):
    arc = open_archive(env)
    with pytest.raises(ArchiveError, match="lock is not held"):
        arc.append("plan", {"doc": "sha256:" + "a" * 64, "totals": {}})
    assert env.lines() == []
    with arc.lock():
        arc.append("plan", {"doc": "sha256:" + "a" * 64, "totals": {}})
    assert len(env.lines()) == 1
    with pytest.raises(ArchiveError):                      # released again
        arc.append("plan", {"doc": "sha256:" + "b" * 64, "totals": {}})


# ---------------------------------------------------------------- M4

def test_m4_a_gate_id_in_two_documents_is_refused_not_overwritten(env):
    d = env.clip_files(1)
    g1 = synth.write_json(env.work / "g1.json", synth.gate_doc([("G01", "FAIL", 1, {})]))
    g2 = synth.write_json(env.work / "g2.json", synth.gate_doc([("G01", "PASS", 0, {})]))
    r = env.run(*env.add_args(d, "--gates", g1, "--gates", g2))
    assert r.code == 2 and "more than once" in r.err
    assert env.lines() == [] and not any((env.base / "archive" / "objects").rglob("*.npz"))


# ---------------------------------------------------------------- M5

def test_m5_an_annotation_cannot_turn_a_failed_entry_final(tmp_path):
    e = make_env(tmp_path)
    p = e.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8").replace("required = []", 'required = ["G01"]'), encoding="utf-8")
    d = e.clip_files(1)
    gp = synth.write_json(e.work / "g.json", synth.gate_doc([("G01", "FAIL", 1, {})]))
    assert e.run(*e.add_args(d, "--gates", gp)).code == 0
    mid = entry_ids(e)[0]
    forge(e, "annotate", {"target": mid, "set": {"gates": {"G01": {
        "status": "PASS", "verdict": "PASS", "value": "0", "threshold": None, "tool": "x", "tool_version": "1",
        "doc": "sha256:" + "a" * 64}}}})                       # a complete-looking summary: only the fold keeps it out
    shown = json.loads(e.run("show", mid).out)
    assert shown["quality"] == "preliminary" and shown["gates"]["G01"]["status"] == "FAIL"
    from motion_archive import quality
    prov = {"repos": {"engine": {"dirty": False}, "producer": {"dirty": False}},
            "tools": {"mujoco": "3", "numpy": "2", "python": "3"}, "backend": {"kind": "cpu"}}
    summary = {"status": "PASS", "verdict": "PASS", "doc": None}
    assert quality.compute_quality(prov, {"G01": summary}, ["G01"]) == "preliminary"       # no document, no measurement


def test_m3b_unknown_verdicts_are_not_neutral():
    from motion_archive import quality
    assert quality.measured_verdict("OK") == "NOTM"
    assert quality.measured_verdict("PASS", "fail") == "FAIL"                              # case-insensitive detail verdict
    assert quality.classify({"G01": {"verdict": "OK"}}, ["G01"])[0] == "excluded"
    assert quality.classify({"G01": {}}, ["G01"])[0] == "excluded"
    both = {"G01": {"verdict": "PASS"}, "G02": {"verdict": "OK"}}                      # an unknown verdict next to a PASS
    assert quality.classify(both, ["G01", "G02"])[0] == "excluded"


# ---------------------------------------------------------------- M6

def test_m6_missing_private_pattern_file_is_an_error_unless_switched_off(tmp_path, monkeypatch):
    monkeypatch.delenv("LEAK_GUARD_PATTERNS", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    e = Env_for(tmp_path)
    d = e.clip_files(1)
    r = e.run(*e.add_args(d))
    assert r.code == 2 and "private pattern file" in r.err
    p = e.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8") + '\n[lint]\nprivate_patterns = "off"\n', encoding="utf-8")
    assert e.run(*e.add_args(d)).code == 0


def Env_for(tmp_path):
    base = tmp_path / "repo"
    base.mkdir()
    e = conftest.Env(base)
    from motion_archive import cli
    import io
    code = cli.main(["--archive", str(base), "init", "--name", "test-archive"], stdin=None, stdout=io.StringIO(),
                    stderr=io.StringIO())
    assert code == 0
    return e


# ---------------------------------------------------------------- M9 (decision core rules)

def _choice_base(pv):
    return {"video": "vid", "slot": "slot1", "basis": {"kind": "preview", "event_id": pv["event_id"]}}


def test_m9_x07_choice_is_not_effective_when_its_basis_is_retracted(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        ch = arc.append("choice", {**_choice_base(pv), "answer": "generate", "n": 3, "confirmation": TERMINAL("3")})
        arc.append("retract", {"target_event": pv["event_id"], "reason": "gone"})
    f = arc.fold()
    assert ch["event_id"] not in f.effective
    assert any("basis event is not effective" in p for p in f.problems[ch["event_id"]])
    assert gate(verify_doc(env)[1], "AR33")["status"] == "FAIL"


def test_m9_x08_select_is_not_effective_when_its_preview_is_retracted(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [], TERMINAL("1")))
        arc.append("retract", {"target_event": pv["event_id"], "reason": "gone"})
    f = arc.fold()
    assert sel["event_id"] not in f.effective and f.entries[mids[0]].selected_in == []
    assert any("preview event is not effective" in p for p in f.problems[sel["event_id"]])
    assert gate(verify_doc(env)[1], "AR33")["status"] == "FAIL"


def test_m9_x09_select_for_another_video_or_slot_than_its_preview_is_invalid(env):
    arc, mids, pv = setup_preview(env)
    for k, v in (("video", "other"), ("slot", "slot9")):
        bad = {**select_fields(pv, mids[0], [], TERMINAL("1")), k: v}
        with arc.lock():
            with pytest.raises(human.ConfirmationRefused, match="another video or slot"):
                arc.append("select", bad)


def test_m9_x10_the_latest_observation_wins(env):
    d = env.clip_files(1)
    os.environ["MOTION_ARCHIVE_TEST_NOW"] = "2026-11-30T10:00:00Z"
    try:
        assert env.run(*env.add_args(d, "--title", "first title")).code == 0
        os.environ["MOTION_ARCHIVE_TEST_NOW"] = "2026-11-30T11:00:00Z"
        assert env.run(*env.add_args(d, "--title", "second title")).code == 0
    finally:
        del os.environ["MOTION_ARCHIVE_TEST_NOW"]
    mid = entry_ids(env)[0]
    assert json.loads(env.run("show", mid).out)["title"] == "second title"


def test_m9_x11_choice_n_must_agree_with_the_answer(env):
    arc, mids, pv = setup_preview(env)
    base = _choice_base(pv)
    for answer, n, typed in (("stop", 1, "0"), ("stop", 2, "0")):                  # typed matches; only n is wrong
        with arc.lock():
            with pytest.raises(human.ConfirmationRefused, match="stop needs n == 0"):
                arc.append("choice", {**base, "answer": answer, "n": n, "confirmation": TERMINAL(typed)})
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused, match="generate needs n >= 1"):
            arc.append("choice", {**base, "answer": "generate", "n": 0, "confirmation": TERMINAL("0")})
    forged = forge(env, "choice", {**base, "answer": "stop", "n": 3,
                                   "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "0"}})
    assert forged["event_id"] not in arc.fold().effective
    assert gate(verify_doc(env)[1], "AR33")["status"] == "FAIL"


def test_m9_x40_a_failing_fold_makes_ar33_fail_and_leaves_no_gate_missing(env, monkeypatch):
    env.add(1)

    def boom(_events):
        raise RuntimeError("fold exploded")

    monkeypatch.setattr(catalog, "fold", boom)
    code, doc = verify_doc(env)
    assert code == 1
    assert gate(doc, "AR33")["status"] == "FAIL"
    for gid in ("AR10", "AR11", "AR14", "AR15", "AR17"):
        assert gate(doc, gid)["status"] == "NOTM" and gate(doc, gid)["value"] is None


# ---------------------------------------------------------------- minors

def test_minor_load_l1_missing_file_is_exit_3(env):
    d = env.clip_files(1)
    (d / "clip.npz").unlink()
    r = env.run(*env.add_args(d))
    assert r.code == 3


def test_minor_test_now_must_be_a_utc_timestamp(env, monkeypatch):
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_NOW", "1999-01-01")
    r = env.add(1)
    assert r.code == 2 and "MOTION_ARCHIVE_TEST_NOW" in r.err


def test_minor_lint_virtual_path_follows_the_configured_root(tmp_path):
    e = make_env(tmp_path)
    assert open_archive(e).rules.archive_root == "archive"
