"""A6 round 2 (audit B1): choose, retract and approve are confirmed by ONE whole decision row, field by field,
exactly like select. A part of a sentence of the decisions file confirms nothing.

Rows (the date and time come first, the text after ';' is free):
    choose generate N video V slot S | choose stop video V slot S
    retract <12 hex of the event id> [video V slot S]
    approve plan <12 hex of the plan id> [code <8 hex>]
"""
from __future__ import annotations

import pytest

from conftest import forge, gate, open_archive, select_row, verify_doc
from motion_archive import catalog, human
from motion_archive.errors import EXIT_FAIL, EXIT_OK
from test_a6_workflow import events, log_setup, row_args


def _ts(pvev):
    return pvev["created_utc"][:10] + " " + pvev["created_utc"][11:16]


def choose_row(pvev, answer="generate", n=2, *, slot="slot1", at=None, tail=""):
    at = at or _ts(pvev)
    return f"{at} " + human.choose_row_template(answer, n, "vid", slot) + tail, at


def choose_args(row, at, answer="generate", n=2, *, basis=None):
    a = ["choose", "vid", "slot1", answer] + ([str(n)] if answer == "generate" else [])
    if basis:
        a += ["--basis", basis]
    return a + ["--quote", row, "--quote-at", at]


def _conf(row, at):
    return {"schema": "human-confirmation/1", "mode": "log", "quote": row, "quote_at": at}


# ---------------------------------------------------------------- choose

def test_choose_a_whole_row_is_accepted_and_ar33_passes(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = choose_row(pvev, tail=" ; the grid shows too little")
    f.write_text("notes\n" + row + "\n", encoding="utf-8")
    r = env.run(*choose_args(row, at, basis=pvev["event_id"]))
    assert r.code == EXIT_OK, r
    ch = events(env, "choice")[0]
    assert ch["answer"] == "generate" and ch["n"] == 2 and ch["confirmation"]["quote"] == row
    assert gate(verify_doc(env)[1], "AR33")["status"] == "PASS"
    row2, at2 = choose_row(pvev, "stop")                                  # the stop row has no count
    assert row2.endswith("choose stop video vid slot slot1")


def _bad_choose_cases(pvev):
    sentence = "owner note: we should generate 2 more candidates for vid slot1 if time allows"
    at = _ts(pvev)
    good, _ = choose_row(pvev)
    return {
        "fragment_of_a_line": (f"{at} {sentence}", f"{at} owner note: we should generate 2 more candidates", "generate", 2),
        "sentence_not_a_row": (f"{at} {sentence}", f"{at} {sentence}", "generate", 2),
        "row_says_stop": (choose_row(pvev, "stop")[0], choose_row(pvev, "stop")[0], "generate", 2),
        "row_says_generate_but_the_call_is_stop": (f"{_ts(pvev)} choose generate video vid slot slot1",
                                                   f"{_ts(pvev)} choose generate video vid slot slot1", "stop", 0),
        "row_says_another_count": (choose_row(pvev, n=3)[0], choose_row(pvev, n=3)[0], "generate", 2),
        "row_for_another_slot": (choose_row(pvev, slot="slot9")[0], choose_row(pvev, slot="slot9")[0], "generate", 2),
        "row_older_than_its_basis": (choose_row(pvev, at="2020-01-01 09:00")[0], choose_row(pvev, at="2020-01-01 09:00")[0],
                                     "generate", 2),
        "row_with_loose_tail": (good + " and then some more words", good + " and then some more words", "generate", 2),
        "row_is_only_a_part": (good + " ; ok", good, "generate", 2),
    }


@pytest.mark.parametrize("case", ["fragment_of_a_line", "sentence_not_a_row", "row_says_stop", "row_says_generate_but_the_call_is_stop", "row_says_another_count",
                                  "row_for_another_slot", "row_older_than_its_basis", "row_with_loose_tail", "row_is_only_a_part"])
def test_choose_attacks_are_refused_with_exit_1_and_write_nothing(tmp_path, case):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    line, quote, answer, n = _bad_choose_cases(pvev)[case]
    f.write_text("notes\n" + line + "\n", encoding="utf-8")
    at = quote[:16]
    r = env.run(*choose_args(quote, at, answer, n, basis=pvev["event_id"]))
    assert r.code == EXIT_FAIL, (case, r)
    assert not events(env, "choice"), case


def test_a_forged_choice_with_a_sentence_fragment_is_inert_and_ar33_fails(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    at = _ts(pvev)
    line = f"{at} the owner said: generate the whole thing for vid slot1 again please"
    f.write_text(line + "\n", encoding="utf-8")
    forged = _conf("the owner said: generate the whole thing", at)                  # a fragment: not even on the file as a line
    forge(env, "choice", {"video": "vid", "slot": "slot1", "basis": {"kind": "preview", "event_id": pvev["event_id"]},
                          "answer": "generate", "n": 2, "confirmation": forged})
    forged2 = _conf(line, at)                                                         # a whole line, but not a decision row
    forge(env, "choice", {"video": "vid", "slot": "slot1", "basis": {"kind": "preview", "event_id": pvev["event_id"]},
                          "answer": "generate", "n": 3, "confirmation": forged2})
    f_ = open_archive(env).fold()
    assert not f_.effective_events("choice")
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"


# ---------------------------------------------------------------- retract

def _select_in_log_mode(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 2)
    f.write_text("notes\n" + row + "\n", encoding="utf-8")
    assert env.run(*row_args(row, at)).code == EXIT_OK
    return env, f, arc, mids, pvev, events(env, "select")[0]


def retract_row(sel, *, at, with_slot=True, target=None, tail=""):
    root = {"video": "vid", "slot": "slot1"} if with_slot else None
    return f"{at} " + human.retract_row_template(target or sel["event_id"], root) + tail, at


def retract_args(sel, row, at):
    return ["retract", "--event", sel["event_id"], "--reason", "changed my mind", "--quote", row, "--quote-at", at]


def test_retract_a_whole_row_retracts_the_human_select(tmp_path):
    env, f, arc, mids, pvev, sel = _select_in_log_mode(tmp_path)
    row, at = retract_row(sel, at=_ts(pvev), tail=" ; wrong cell")
    f.write_text(f.read_text(encoding="utf-8") + row + "\n", encoding="utf-8")
    r = env.run(*retract_args(sel, row, at))
    assert r.code == EXIT_OK, r
    assert sel["event_id"] not in open_archive(env).fold().effective
    assert gate(verify_doc(env)[1], "AR33")["status"] == "PASS"


def test_retract_attacks_are_refused_and_the_select_stays(tmp_path):
    env, f, arc, mids, pvev, sel = _select_in_log_mode(tmp_path)
    at = _ts(pvev)
    sentence = f"{at} the owner thinks we could retract things later maybe"
    good, _ = retract_row(sel, at=at)
    cases = {
        "fragment": (sentence, f"{at} the owner thinks we could retract things"),
        "sentence_not_a_row": (sentence, sentence),
        "another_event": (retract_row(sel, at=at, target="0" * 12)[0], retract_row(sel, at=at, target="0" * 12)[0]),
        "video_and_slot_left_out": (retract_row(sel, at=at, with_slot=False)[0], retract_row(sel, at=at, with_slot=False)[0]),
        "older_than_the_select": (retract_row(sel, at="2020-01-01 09:00")[0], retract_row(sel, at="2020-01-01 09:00")[0]),
        "a_part_of_the_row": (good + " ; x", good),
    }
    f.write_text(f.read_text(encoding="utf-8") + "\n".join(v[0] for v in cases.values()) + "\n", encoding="utf-8")
    for name, (_line, quote) in cases.items():
        r = env.run(*retract_args(sel, quote, quote[:16]))
        assert r.code == EXIT_FAIL, (name, r)
    assert not events(env, "retract")
    assert sel["event_id"] in open_archive(env).fold().effective


def test_a_forged_retract_with_a_fragment_does_not_retract_a_human_select_and_ar33_fails(tmp_path):
    env, f, arc, mids, pvev, sel = _select_in_log_mode(tmp_path)
    at = _ts(pvev)
    line = f"{at} the owner thinks we could retract things later maybe"
    f.write_text(f.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    forge(env, "retract", {"target_event": sel["event_id"], "reason": "x",
                           "confirmation": _conf(f"{at} the owner thinks we could retract things", at)})
    forge(env, "retract", {"target_event": sel["event_id"], "reason": "y", "confirmation": _conf(line, at)})
    fold = open_archive(env).fold()
    assert sel["event_id"] in fold.effective                                       # both retractions are inert
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"


def test_retract_of_a_retract_names_the_video_and_slot_of_the_decision_at_the_end_of_the_chain(tmp_path):
    env, f, arc, mids, pvev, sel = _select_in_log_mode(tmp_path)
    at = _ts(pvev)
    r1, _ = retract_row(sel, at=at)
    f.write_text(f.read_text(encoding="utf-8") + r1 + "\n", encoding="utf-8")
    assert env.run(*retract_args(sel, r1, at)).code == EXIT_OK
    rt = events(env, "retract")[0]
    root = catalog.decision_root(open_archive(env).fold().events, rt["event_id"])
    assert root["event_id"] == sel["event_id"]
    r2 = f"{at} " + human.retract_row_template(rt["event_id"], root)
    assert r2.endswith("video vid slot slot1")
    f.write_text(f.read_text(encoding="utf-8") + r2 + "\n", encoding="utf-8")
    bare = f"{at} retract {rt['event_id'][:12]}"                                    # without video and slot: refused
    f.write_text(f.read_text(encoding="utf-8") + bare + "\n", encoding="utf-8")
    assert env.run("retract", "--event", rt["event_id"], "--reason", "z", "--quote", bare, "--quote-at", at).code == EXIT_FAIL
    assert env.run("retract", "--event", rt["event_id"], "--reason", "z", "--quote", r2, "--quote-at", at).code == EXIT_OK


# ---------------------------------------------------------------- approve and the row grammar

PLAN = "ab" * 32


def test_approve_row_rules_without_lists():
    ev = {"event": "plan-approve", "plan_sha256": PLAN, "weak_ok": [], "drop": []}
    at = "2026-12-01 10:00"
    ok = f"{at} approve plan {PLAN[:12]} ; looks right"
    assert human.log_binding_problems(ev, _conf(ok, at), None) == []
    for bad in (f"{at} approve plan {PLAN[:12]} code 12345678",              # a code that is not needed
                f"{at} approve plan {'cd' * 6}",                              # another plan
                f"{at} I approve the import plan {PLAN[:12]} today",          # a sentence
                f"approve plan {PLAN[:12]}",                                  # no time
                f"{at} approve plan {PLAN[:8]}"):                             # a prefix that is too short
        assert human.log_binding_problems(ev, _conf(bad, at), None), bad


def test_approve_row_rules_with_weak_ok_and_drop_ids():
    ev = {"event": "plan-approve", "plan_sha256": PLAN, "weak_ok": ["w1.npz"], "drop": ["d1.npz"]}
    at = "2026-12-01 10:00"
    code = human._lists_digest(["w1.npz"], ["d1.npz"])
    tmpl = human.approve_row_template(PLAN, ["w1.npz"], ["d1.npz"])
    assert tmpl == f"approve plan {PLAN[:12]} code {code}"
    assert human.log_binding_problems(ev, _conf(f"{at} {tmpl}", at), None) == []
    assert human.log_binding_problems(ev, _conf(f"{at} approve plan {PLAN[:12]}", at), None)            # the code is missing
    other = human._lists_digest(["w1.npz"], [])
    assert human.log_binding_problems(ev, _conf(f"{at} approve plan {PLAN[:12]} code {other}", at), None)


def test_each_verb_has_its_own_row_and_a_row_of_another_verb_confirms_nothing():
    at = "2026-12-01 10:00"
    sel = {"event": "retract", "target_event": "e" * 64}
    assert human.log_binding_problems(sel, _conf(f"{at} choose stop video vid slot slot1", at), None)
    ch = {"event": "choice", "video": "vid", "slot": "slot1", "answer": "stop", "n": 0}
    assert human.log_binding_problems(ch, _conf(f"{at} approve plan {PLAN[:12]}", at), None)
    assert human.log_binding_problems(ch, _conf(f"{at} choose stop video vid slot slot1", at), None) == []
    assert human.parse_decision_row("choose maybe video vid slot slot1") is None
    gen = {"event": "choice", "video": "vid", "slot": "slot1", "answer": "generate", "n": 2}
    assert human.log_binding_problems(gen, _conf(f"{at} choose generate video vid slot slot1", at), None)   # the count is missing


def test_every_decision_check_uses_whole_lines_even_for_old_quotes():
    text = "2026-12-01 10:00 choose stop video vid slot slot1 ; fine\n"
    assert human.verify_log_confirmation(text, {"event": "choice"}, _conf("2026-12-01 10:00 choose stop video vid slot slot1", "2026-12-01 10:00"))[0] is False
    assert human.verify_log_confirmation(text, {"event": "choice"}, _conf(text.strip(), "2026-12-01 10:00"))[0] is True
    assert human.verify_log_confirmation(text.replace("\n", "\r"), {"event": "retract"}, _conf(text.strip(), "2026-12-01 10:00"))[0]   # CR only
    assert human.verify_log_confirmation(text.replace("\n", "\r\n") + "junk", {"event": "plan-approve"}, _conf(text.strip(), "2026-12-01 10:00"))[0]


def test_ids_in_rows_are_twelve_hex_characters_and_a_longer_prefix_is_read():
    t = human.select_row_template(1, "a" * 64, "b" * 64, "vid", "slot1")
    assert t == f"select 1 preview {'a' * 12} grid {'b' * 12} video vid slot slot1"
    assert human.parse_select_row("2026-12-01 10:00 " + t) is not None
    short = f"2026-12-01 10:00 select 1 preview {'a' * 8} grid {'b' * 8} video vid slot slot1"
    assert human.parse_select_row(short) is None                                    # 8 hex (32 bits) is no longer enough
    full = f"2026-12-01 10:00 select 1 preview {'a' * 64} grid {'b' * 64} video vid slot slot1"
    assert human.parse_select_row(full)["pv"] == "a" * 64
