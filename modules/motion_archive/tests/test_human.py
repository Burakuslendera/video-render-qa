"""A1.23-A1.25, A1.27-A1.29: human confirmation (terminal and log mode), the mark, no auto-selection, no signing."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

import conftest
from conftest import (TERMINAL, FakeTTY, entry_ids, forge, gate, make_env, open_archive, select_fields, select_row,
                      setup_preview, verify_doc)
from motion_archive import catalog, human, ids

SRC = Path(conftest.SRC) / "motion_archive"


def log_env(tmp_path, text: str, name="r"):
    e = make_env(tmp_path, name=name)
    logf = tmp_path / "outside" / "decisions.txt"
    logf.parent.mkdir()
    logf.write_text(text, encoding="utf-8")
    assert e.run("decisions", "init", logf).code == 0
    return e, logf


# ---------------------------------------------------------------- A1.23 terminal mode

def test_a1_23_terminal_select_consistent_typed_number_is_accepted(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[1], [mids[0], mids[2]], TERMINAL("2")))
    f = arc.fold()
    assert sel["event_id"] in f.effective and f.entries[mids[1]].selected_in == [sel["event_id"]]
    code, doc = verify_doc(env)
    g = gate(doc, "AR33")
    assert code == 0 and g["status"] == "WARN" and g["detail"]["terminal"] == 1       # issuance is not verifiable on disk
    assert sel["confirmation"]["mode"] == "terminal"                          # the mode is recorded in the event


@pytest.mark.parametrize("why,fields_fn", [
    ("wrong typed number", lambda pv, m: select_fields(pv, m[1], [m[0]], TERMINAL("3"))),
    ("missing confirmation", lambda pv, m: {k: v for k, v in select_fields(pv, m[1], [], None).items() if k != "confirmation"}),
    ("null confirmation", lambda pv, m: select_fields(pv, m[1], [], None)),
    ("unknown mode", lambda pv, m: select_fields(pv, m[1], [], {"schema": "human-confirmation/1", "mode": "auto", "typed": "2"})),
    ("terminal with a quote", lambda pv, m: select_fields(pv, m[1], [], {"schema": "human-confirmation/1", "mode": "terminal", "typed": "2", "quote": "x"})),
    ("wrong schema", lambda pv, m: select_fields(pv, m[1], [], {"schema": "x/1", "mode": "terminal", "typed": "2"})),
    ("confirmation not an object", lambda pv, m: select_fields(pv, m[1], [], "yes")),
    ("chosen not in preview", lambda pv, m: select_fields(pv, "m_" + "7" * 24, [], TERMINAL("1"))),
    ("rejected not in preview", lambda pv, m: select_fields(pv, m[1], ["m_" + "7" * 24], TERMINAL("2"))),
    ("chosen is also rejected", lambda pv, m: select_fields(pv, m[1], [m[1]], TERMINAL("2"))),
])
def test_a1_23_invalid_decisions_are_refused_by_the_writer_and_inert_when_forged(env, why, fields_fn):
    arc, mids, pv = setup_preview(env)
    fields = fields_fn(pv, mids)
    before = env.lines()
    with arc.lock():
        with pytest.raises((human.ConfirmationRefused, Exception)) as ei:
            arc.append("select", fields)
    assert ei.value.__class__.__name__ in ("ConfirmationRefused", "UsageError"), why
    assert env.lines() == before, "the writer must not have written anything"
    # the same line arriving from outside (a merge) is inert in the fold and AR33 FAILs
    ev = forge(env, "select", fields, created="2026-11-30T12:00:01Z")
    f = arc.fold()
    assert ev["event_id"] not in f.effective, why
    assert f.entries[mids[1]].selected_in == []
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL", why


def test_a1_23_terminal_helper_refuses_non_interactive_calls():
    with pytest.raises(human.ConfirmationRefused):
        human.terminal_confirmation("1", stdin=io.StringIO(), stdout=io.StringIO())     # not a TTY
    with pytest.raises(human.ConfirmationRefused):
        human.terminal_confirmation("1", stdin=FakeTTY(), stdout=io.StringIO())         # stdout not a TTY
    ok = human.terminal_confirmation(" 2 ", stdin=FakeTTY(), stdout=FakeTTY())
    assert ok == {"schema": "human-confirmation/1", "mode": "terminal", "typed": "2"}
    with pytest.raises(human.ConfirmationRefused):
        human.prompt_terminal("n? ", stdin=io.StringIO("2\n"), stdout=io.StringIO())
    assert human.prompt_terminal("n? ", stdin=FakeTTY("2\n"), stdout=FakeTTY())["typed"] == "2"


def test_a1_23_mode_must_match_configured_mode(env):
    arc, mids, pv = setup_preview(env)
    row, at = select_row(pv, 1)
    conf = {"schema": "human-confirmation/1", "mode": "log", "quote": row, "quote_at": at}
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused, match="mode differs"):
            arc.append("select", select_fields(pv, mids[0], [], conf))


def test_a1_23_choice_and_plan_approve_expectations(env):
    arc, mids, pv = setup_preview(env)
    h = "b" * 64
    base = {"video": "vid", "slot": "slot1", "basis": {"kind": "preview", "event_id": pv["event_id"]}}
    with arc.lock():
        ch = arc.append("choice", {**base, "answer": "generate", "n": 3, "confirmation": TERMINAL("3")})
        st = arc.append("choice", {**base, "answer": "stop", "n": 0, "confirmation": TERMINAL("0")})
        pa = arc.append("plan-approve", {"plan_sha256": h, "weak_ok": [], "drop": [], "confirmation": TERMINAL(h[:8])})
        for bad in ({**base, "answer": "generate", "n": 3, "confirmation": TERMINAL("2")},
                    {**base, "answer": "stop", "n": 1, "confirmation": TERMINAL("1")},
                    {**base, "answer": "generate", "n": 0, "confirmation": TERMINAL("0")},
                    {**base, "basis": {"kind": "candidates", "event_id": pv["event_id"]}, "answer": "stop", "n": 0,
                     "confirmation": TERMINAL("0")}):
            with pytest.raises(human.ConfirmationRefused):
                arc.append("choice", bad)
        with pytest.raises(human.ConfirmationRefused):
            arc.append("plan-approve", {"plan_sha256": h, "weak_ok": [], "drop": [], "confirmation": TERMINAL("zzzz")})
    f = arc.fold()
    assert {ch["event_id"], st["event_id"], pa["event_id"]} <= f.effective
    assert verify_doc(env)[0] == 0


# ---------------------------------------------------------------- A1.25 log mode

LOG_TEXT = ("Notes\n\n- 29.11.2026 23.07: topic one\n  - the owner said: \"pick number 1 for vid slot1, not the first\"\n"
            "  - more text\n  - \"pick number 3 for vid slot1, not the first\"\n- 30.11.2026 10.00: other thing\n")
QUOTE = "pick number 1 for vid slot1, not the first"
QUOTE3 = "pick number 3 for vid slot1, not the first"
AT = "29.11.2026 23.07"


def test_a1_25_log_file_unset_is_an_explicit_error_naming_both_ways(env):
    r = env.run("config", "get", "human-choice.log-file")
    assert r.code == 2 and "decisions init" in r.err and "config set human-choice.log-file" in r.err
    with pytest.raises(human.ConfirmationRefused) as ei:
        human.log_confirmation(QUOTE, AT, None)
    assert "decisions init" in str(ei.value)
    r = env.run("config", "set", "human-choice.mode", "log")                  # log mode without a file
    assert r.code == 2
    assert open_archive(env).cfg.log_file is None                               # there is no default file name
    assert env.run("config", "get", "human-choice.mode").out.strip() == "terminal"    # default mode


def test_a1_25_decisions_init_stores_path_only_in_the_local_file(tmp_path):
    e, logf = log_env(tmp_path, LOG_TEXT)
    local = e.base / "archive" / ".local.toml"
    assert str(logf) in local.read_text(encoding="utf-8")
    assert 'mode = "log"' in local.read_text(encoding="utf-8")
    assert str(logf) not in (e.base / "motion-archive.toml").read_text(encoding="utf-8")
    assert e.run("config", "get", "human-choice.log-file").out.strip() == str(logf)
    assert e.run("config", "get", "human-choice.mode").out.strip() == "log"
    # config set is the second way and gives the same state
    e2 = make_env(tmp_path, name="second")
    assert e2.run("config", "set", "human-choice.log-file", logf).code == 0
    assert str(logf) in (e2.base / "archive" / ".local.toml").read_text(encoding="utf-8")
    assert e2.run("config", "set", "human-choice.mode", "log").code == 0
    assert e2.run("config", "set", "human-choice.mode", "terminal").code == 0
    assert e2.run("config", "set", "human-choice.mode", "nonsense").code == 2


def test_a1_25_a_file_inside_the_work_tree_is_refused(tmp_path):
    import subprocess
    e = make_env(tmp_path)
    subprocess.run(["git", "-C", str(e.base), "init", "-q"], check=True)
    inside = e.base / "notes.txt"
    inside.write_text("x", encoding="utf-8")
    assert e.run("decisions", "init", inside).code == 2
    assert not (e.base / "archive" / ".local.toml").exists()
    # git-ignored inside the tree is fine (the local file itself is ignored by archive/.gitignore)
    ok = e.base / "archive" / "decisions.local.txt"
    ok.write_text("x", encoding="utf-8")
    (e.base / "archive" / ".gitignore").write_text(
        (e.base / "archive" / ".gitignore").read_text() + "decisions.local.txt\n", encoding="utf-8")
    assert e.run("decisions", "init", ok).code == 0
    # missing file: error unless --create
    assert e.run("decisions", "init", tmp_path / "nope.txt").code == 2
    assert e.run("decisions", "init", tmp_path / "made.txt", "--create").code == 0 and (tmp_path / "made.txt").is_file()
    # a git work tree ignores .local.toml
    assert subprocess.run(["git", "-C", str(e.base), "check-ignore", "-q", "archive/.local.toml"]).returncode == 0


def test_verify_quote_rules():
    assert human.verify_quote(LOG_TEXT, QUOTE, AT) == (True, "found")
    assert human.verify_quote(LOG_TEXT.replace("\n", "\r\n"), QUOTE, AT)[0]            # CRLF file
    assert not human.verify_quote(LOG_TEXT, QUOTE.upper(), AT)[0]                       # verbatim: case matters
    assert not human.verify_quote(LOG_TEXT, QUOTE + " extra", AT)[0]
    assert not human.verify_quote(LOG_TEXT, QUOTE, "01.01.2020 00.00")[0]               # timestamp not in the file
    assert not human.verify_quote(LOG_TEXT, QUOTE, "30.11.2026 10.00")[0]               # timestamp AFTER the quote
    far = "- " + AT + ": head\n" + "filler\n" * 80 + "  said: " + QUOTE + "\n"
    ok, why = human.verify_quote(far, QUOTE, AT)
    assert not ok and "timestamp" in why                                                 # more than 40 lines away
    assert human.verify_quote("- " + AT + ": head\n" + "filler\n" * 10 + QUOTE + "\n", QUOTE, AT)[0]
    assert not human.verify_quote(LOG_TEXT, "", AT)[0] and not human.verify_quote(LOG_TEXT, QUOTE, "")[0]


def test_a1_25_log_mode_end_to_end_and_edited_file_is_ar33_fail(tmp_path):
    e, logf = log_env(tmp_path, LOG_TEXT)
    arc, mids, pv = setup_preview(e)
    row, at = select_row(pv, 3)
    text = LOG_TEXT + row + "\n"
    logf.write_text(text, encoding="utf-8")
    conf = human.log_confirmation(row, at, arc.cfg.log_file)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[2], [mids[0]], conf))
    assert sel["confirmation"]["mode"] == "log" and sel["confirmation"]["quote"] == row
    assert sel["confirmation"]["quote_at"] == at                               # the whole row and its timestamp
    assert verify_doc(e)[0] == 0 and gate(verify_doc(e)[1], "AR33")["detail"]["log"] == 1
    logf.write_text(text.replace("select 3", "select 2"), encoding="utf-8")        # the file no longer holds the row
    code, doc = verify_doc(e)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"
    logf.write_text(text, encoding="utf-8")
    assert verify_doc(e)[0] == 0
    (e.base / "archive" / ".local.toml").unlink()                              # the file is no longer configured
    code, doc = verify_doc(e)
    assert code == 1 and gate(doc, "AR33")["status"] == "NOTM"                  # cannot be re-verified: never a pass


def test_a1_25_log_writer_refuses_a_quote_that_is_not_in_the_file(tmp_path):
    e, logf = log_env(tmp_path, LOG_TEXT)
    with pytest.raises(human.ConfirmationRefused):
        human.log_confirmation("something nobody wrote", AT, open_archive(e).cfg.log_file)
    arc, mids, pv = setup_preview(e)
    forged = {"schema": "human-confirmation/1", "mode": "log", "quote": "something nobody wrote", "quote_at": AT}
    before = e.lines()
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused):
            arc.append("select", select_fields(pv, mids[0], [], forged))
    assert e.lines() == before


def test_a1_25_non_ascii_quote_is_refused_everywhere_and_never_escaped_into_the_catalog(tmp_path):
    tr = "Se\u00e7im \u015fu 1 vid slot1: \"bunu se\u00e7\""
    text = f"- {AT}: head\n  {tr}\n"
    e, logf = log_env(tmp_path, text)
    arc, mids, pv = setup_preview(e)
    before = e.lines()
    # 1) the helper that builds a log confirmation refuses it, even though the file holds the text
    with pytest.raises(human.ConfirmationRefused, match="English, printable ASCII"):
        human.log_confirmation(tr, AT, arc.cfg.log_file)
    # 2) the library writer refuses a hand-built confirmation with the same quote
    forged = {"schema": "human-confirmation/1", "mode": "log", "quote": tr, "quote_at": AT}
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused, match="English, printable ASCII"):
            arc.append("select", select_fields(pv, mids[0], [], forged))
    # 3) the CLI refuses it for a retract of a decision
    row, row_at = select_row(pv, 1)
    logf.write_text(text + LOG_TEXT + row + "\n", encoding="utf-8")
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [], human.log_confirmation(row, row_at, arc.cfg.log_file)))
    r = e.run("retract", "--event", sel["event_id"], "--reason", "r", "--quote", tr, "--quote-at", AT)
    assert r.code == 2 and "English, printable ASCII" in r.err
    # nothing was escaped into the catalog: the only new line is the first, valid select
    raw = b"".join(p.read_bytes() for p in e.parts())
    assert len(e.lines()) == len(before) + 1 and b"\\u" not in raw and all(b < 128 for b in raw)
    # 4) a forged line that arrives through a merge is a problem, so AR33 fails
    forge(e, "select", {**select_fields(pv, mids[1], [], {"schema": "human-confirmation/1", "mode": "log",
                                                          "quote": tr, "quote_at": AT}), "chosen": mids[1]})
    code, doc = verify_doc(e)
    assert gate(doc, "AR33")["status"] == "FAIL"


def test_a1_25_an_email_inside_an_ascii_quote_is_still_linted(tmp_path):
    e, logf = log_env(tmp_path, "x\n")
    arc, mids, pv = setup_preview(e)
    addr, at = select_row(pv, 2, tail=" ; write to a@b.co please")
    logf.write_text(addr + "\n", encoding="utf-8")
    with arc.lock():
        conf = human.log_confirmation(addr, at, arc.cfg.log_file)
        with pytest.raises(Exception) as ei:
            arc.append("select", select_fields(pv, mids[1], [], conf))
    assert ei.value.__class__.__name__ == "LintFailure"


# ---------------------------------------------------------------- A1.26 (decision retract)

def _decision_env(env):
    arc, mids, pv = setup_preview(env)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [mids[1]], TERMINAL("1")))
    return arc, mids, pv, sel


def test_a1_26_retracting_a_decision_needs_a_confirmation(env):
    arc, mids, pv, sel = _decision_env(env)
    sid = sel["event_id"]
    n = len(env.lines())
    # no TTY: refused, nothing written
    r = env.run("retract", "--event", sid, "--reason", "changed my mind", stdin=io.StringIO("y\n"))
    assert r.code == 2 and len(env.lines()) == n
    # TTY but the wrong text typed: refused
    tty_out = FakeTTY()
    r = env.run("retract", "--event", sid, "--reason", "r", stdin=FakeTTY("nope\n"), stdout=tty_out)
    assert r.code == 2 and len(env.lines()) == n and sid in arc.fold().effective
    # the right text on a terminal: written; the selection stops being effective
    r = env.run("retract", "--event", sid, "--reason", "r", stdin=FakeTTY(sid[:8] + "\n"), stdout=FakeTTY())
    assert r.code == 0, r
    f = arc.fold()
    assert sid not in f.effective and f.entries[mids[0]].selected_in == []
    assert len(env.lines()) == n + 1
    conf = env.events()[-1]["confirmation"]
    assert {k: conf[k] for k in ("schema", "mode", "typed")} == {"schema": "human-confirmation/1", "mode": "terminal", "typed": sid[:8]}
    assert conf["quote"] == human.english_statement(env.events()[-1], sid[:8])
    assert verify_doc(env)[0] == 0


def test_a1_26_a_forged_retract_of_a_decision_is_inert_and_ar33_fails(env):
    arc, mids, pv, sel = _decision_env(env)
    sid = sel["event_id"]
    forge(env, "retract", {"target_event": sid, "reason": "sneaky"}, created="2026-11-30T12:00:05Z")
    forge(env, "retract", {"target_event": sid, "reason": "sneaky", "confirmation": TERMINAL("wrong")},
          created="2026-11-30T12:00:06Z")
    f = arc.fold()
    assert sid in f.effective, "an unconfirmed retract must not undo a confirmed decision"
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL" and gate(doc, "AR33")["value"] == 2


def test_a1_26_a_plain_retract_needs_no_confirmation(env):
    env.add(1)
    mid = entry_ids(env)[0]
    env.run("annotate", "--target", mid, "--tag", "t")
    ann = [e for e in env.events() if e["event"] == "annotate"][0]
    assert env.run("retract", "--event", ann["event_id"], "--reason", "r").code == 0


def test_a1_26_log_mode_retract_of_a_decision(tmp_path):
    e, logf = log_env(tmp_path, LOG_TEXT)
    arc, mids, pv = setup_preview(e)
    row, row_at = select_row(pv, 1)
    logf.write_text(LOG_TEXT + row + "\n", encoding="utf-8")
    conf = human.log_confirmation(row, row_at, arc.cfg.log_file)
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[0], [], conf))
    r = e.run("retract", "--event", sel["event_id"], "--reason", "r")
    assert r.code == 2 and "--quote" in r.err
    at2 = row_at
    rq = f"{at2} retract {sel['event_id'][:12]} video vid slot slot1 ; as discussed"
    logf.write_text(LOG_TEXT + row + "\n" + rq + "\n", encoding="utf-8")
    r = e.run("retract", "--event", sel["event_id"], "--reason", "r", "--quote", rq, "--quote-at", at2)
    assert r.code == 0, r
    assert sel["event_id"] not in arc.fold().effective


# ---------------------------------------------------------------- A1.27 the human-choice/1 mark

def test_a1_27_mark_schema_stability_and_removal(env):
    arc, mids, pv, sel = _decision_env(env)
    mark = human.build_mark(sel, pv, total=7)
    assert set(mark) == {"schema", "chosen", "mode", "decision_id", "at", "candidate", "motion"}
    assert mark["schema"] == "human-choice/1" and mark["chosen"] is True and mark["mode"] == "terminal"
    assert mark["decision_id"] == sel["event_id"] and mark["motion"] == mids[0] and mark["at"] == sel["created_utc"]
    assert mark["candidate"] == {"number": 1, "shown": 3, "total": 7}
    assert human.validate_mark(mark) == []
    blob = json.dumps(mark).lower()
    for personal in ("name", "path", "quote", "user", "mail"):
        assert personal not in blob                                              # no personal data by default
    # the id is stable: more events later do not change it, and the same mark is rebuilt
    for i in range(10, 14):
        env.add(i)
    f = arc.fold()
    sel2 = f.events[sel["event_id"]]
    assert human.build_mark(sel2, f.events[pv["event_id"]], total=7) == mark
    # optional and removable
    assert human.build_mark(sel, pv, enabled=False) is None
    meta = {"title": "x", "human-choice": mark}
    assert human.strip_mark(meta) == {"title": "x"} and "human-choice" in meta
    assert env.run("config", "get", "human-choice.mark").out.strip() == "true"
    assert env.run("config", "set", "human-choice.mark", "false").code == 0
    assert open_archive(env).cfg.mark_enabled is False
    # the schema rejects tampered marks
    for k, v in (("chosen", False), ("mode", "auto"), ("decision_id", "x"), ("at", "yesterday"), ("motion", "z"),
                 ("candidate", {"number": 9, "shown": 3, "total": None}), ("extra", 1)):
        bad = dict(mark)
        bad[k] = v
        assert human.validate_mark(bad), k
    with pytest.raises(Exception):
        human.build_mark({**sel, "chosen": "m_" + "9" * 24}, pv)


# ---------------------------------------------------------------- A1.28 never auto-selected

def test_a1_28_no_command_or_code_path_selects_for_you(env):
    for word in ("select", "choose", "plan-approve", "auto-select", "pick"):
        assert env.run(word).code == 2
    # nothing in the package writes a decision event except through the confirmation-checked writer
    writers = []
    for p in sorted(SRC.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"""(?:append|prepare)\(\s*["'](select|choice|plan-approve)["']""", text):
            writers.append((p.name, m.group(1)))
    # A3 owns exactly one decision writer: `import-legacy approve` (importer.approve_plan), which goes through the same
    # confirmation-checked Archive.append. No other module may write a decision (A6 adds select and choose).
    # A6 owns the other two: `select` and `choose` (workflow.record_select / record_choice), both behind the same writer.
    assert sorted(writers) == [("importer.py", "plan-approve"), ("workflow.py", "choice"), ("workflow.py", "select")], writers
    # read-only commands never write a line
    arc, mids, pv, sel = _decision_env(env)
    n = len(env.lines())
    for cmd in (("ls",), ("show", mids[0]), ("search", "m"), ("verify",), ("doctor",)):
        env.run(*cmd)
    assert len(env.lines()) == n
    # the library refuses a decision without a confirmation, in both shapes
    with arc.lock():
        for conf in (None, "yes", {}, {"mode": "terminal"}):
            with pytest.raises(Exception):
                arc.append("select", select_fields(pv, mids[2], [], conf))
    assert len(env.lines()) == n
    # an entry that was never selected is never reported as selected
    assert catalog.fold(env.events()).entries[mids[2]].selected_in == []


# ---------------------------------------------------------------- A1.29 no signing anywhere

def test_a1_29_no_signing_code_or_fields(env):
    banned = [r"ssh-keygen", r"allowed_signers", r"sshsig", r"""["']sig["']""", r"armored", r"\bsign(ed|ing)?\b",
              r"principal", r"valid-before", r"valid-after"]
    hits = []
    for p in sorted(SRC.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        text = re.sub(r'""".*?"""', "", text, flags=re.S)                      # docstrings explain what is NOT there
        for pat in banned:
            if re.search(pat, text, re.I):
                hits.append((p.name, pat))
    assert hits == [], hits
    assert not (SRC / "sig.py").exists()
    env.add(1)
    mid = entry_ids(env)[0]
    # the old signing configuration keys are unknown keys now
    for key in ('confirm = "sig"', 'deciders = ["owner"]'):
        p = env.base / "motion-archive.toml"
        orig = p.read_text(encoding="utf-8")
        p.write_text(orig + "\n[workflow]\n" + key + "\n", encoding="utf-8")
        assert env.run("ls").code == 2
        p.write_text(orig, encoding="utf-8")
    assert env.run("ls").code == 0
    # an event carrying a sig key is rejected by the schema and by verify
    from motion_archive import schema
    ev = {"schema": "archive-event/1", "event": "status", "event_id": "0" * 64, "nonce": "0" * 16,
          "created_utc": "2026-11-30T12:00:00Z", "writer": {"tool": "t", "version": "0", "writer_id": "0" * 16},
          "target": mid, "status": "active", "reason": "r", "sig": None}
    ev["event_id"] = ids.event_id(ev)
    assert any(p.startswith("sig") for p in schema.validate_event(ev))
    with open(env.parts()[0], "ab") as f:
        f.write(ids.canonical_line(ev))
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR01")["status"] == "FAIL"


def test_a1_25_terminal_input_in_another_script_is_recorded_as_an_english_ascii_statement(env):
    arc, mids, pv = setup_preview(env)
    arabic_indic_two = chr(0x662)                 # the person types the candidate number in their own digits
    with arc.lock():
        sel = arc.append("select", select_fields(pv, mids[1], [mids[0]], TERMINAL(arabic_indic_two)))
    conf = sel["confirmation"]
    assert conf["typed"] == "2"                                                    # tool-normalised, never stored as typed
    assert conf["quote"] == human.english_statement(sel, "2")
    assert "video vid" in conf["quote"] and "slot slot1" in conf["quote"] and mids[1] in conf["quote"]
    raw = b"".join(p.read_bytes() for p in env.parts())
    assert all(32 <= b < 127 or b == 10 for b in raw)                              # catalog is printable ASCII only
    assert verify_doc(env)[0] == 0
    # a forged line carrying a quote that is not the generated statement is a problem (AR33 FAIL)
    forged = {**select_fields(pv, mids[2], [], {"schema": "human-confirmation/1", "mode": "terminal", "typed": "3",
                                                 "quote": "approved by the owner, honest"})}
    forge(env, "select", forged)
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "FAIL"
