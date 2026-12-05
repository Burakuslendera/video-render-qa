"""A6 acceptance tests that need no Blender: candidates, the choice point, suitability, the refusal of every
non-human path. (The grid itself is rendered by ``test_a6_preview_blender.py``.)

Owner decisions under test: the choice is always made locally (terminal: a real console, the number typed by
hand; decisions file: a quote found verbatim); nothing auto-selects; no signing; too few candidates are never padded."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import conftest
from conftest import FakeTTY, TERMINAL, entry_ids, forge, gate, make_env, open_archive, select_row, setup_preview, verify_doc
from motion_archive import catalog, human, preview as pvm, workflow as wf
from motion_archive.errors import EXIT_FAIL, EXIT_IO, EXIT_OK, EXIT_USAGE

SRC = Path(conftest.SRC) / "motion_archive"
CTX = '\n[context]\nsport = ["tennis", "golf"]\nscene = ["court"]\n'


def tty(env, *argv, typed: str):
    """Run the CLI the way a person at a console does (test-hook streams)."""
    out = FakeTTY()
    r = env.run(*argv, stdin=FakeTTY(typed + "\n"), stdout=out)
    r.out = out.getvalue()
    return r


def select_args(*extra, why="best arm swing for this scene"):
    return ["select", "vid", "slot1", "--why", why, *extra]


def events(env, kind):
    return [e for e in env.events() if e["event"] == kind]


@pytest.fixture
def pv(env):
    arc, mids, pvev = setup_preview(env, 3)
    return env, mids, pvev


# ---------------------------------------------------------------- A6.1 / A6.2 no automatic path

@pytest.mark.parametrize("cmd", [["select", "vid", "slot1", "--why", "x"], ["choose", "vid", "slot1", "stop"],
                                 ["slot", "vid", "slot1"]])
@pytest.mark.parametrize("flag", ["--auto", "--yes", "--auto-select", "--no-confirm", "-y"])
def test_a6_02_no_auto_flag_exists(env, cmd, flag):
    r = env.run(*cmd, flag)
    assert r.code == EXIT_USAGE
    assert not events(env, "select") and not events(env, "choice")


def test_a6_02_auto_setting_is_an_unknown_key(env):
    for key in ("human-choice.auto", "workflow.auto_select", "human-choice.confirm"):
        assert env.run("config", "set", key, "true").code == EXIT_USAGE
    p = env.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8") + "\n[workflow]\nauto_select = true\n", encoding="utf-8")
    assert env.run("ls").code == EXIT_USAGE


def test_a6_no_option_or_environment_variable_in_the_source_skips_the_confirmation():
    """The decision writers have exactly one gate; nothing in the new modules reads an environment variable."""
    for name in ("workflow.py", "workflow_cli.py"):
        text = (SRC / name).read_text(encoding="utf-8")
        assert "os.environ" not in text and "getenv" not in text, name


# ---------------------------------------------------------------- terminal mode: a real console only

def test_a6_09_terminal_select_with_a_console_writes_the_event(pv):
    env, mids, pvev = pv
    r = tty(env, *select_args("--reject-reason", "camera", "--note", "wrong angle"), typed="2")
    assert r.code == EXIT_OK, r
    sel = events(env, "select")
    assert len(sel) == 1 and sel[0]["chosen"] == mids[1] and sel[0]["confirmation"]["mode"] == "terminal"
    assert sel[0]["confirmation"]["typed"] == "2"
    assert [x["id"] for x in sel[0]["rejected"]] == [mids[0], mids[2]]
    code, doc = verify_doc(env)
    # issuance of a terminal decision cannot be checked on disk: WARN (visible, exit 0), never PASS
    assert gate(doc, "AR33")["status"] == "WARN" and code == 0


def test_a6_09_non_tty_is_refused_in_process_and_writes_nothing(pv):
    env, mids, _ = pv
    from io import StringIO
    for stdin in (StringIO("2\n"), None):
        r = env.run(*select_args(), stdin=stdin if stdin else StringIO(""), stdout=StringIO())
        assert r.code == EXIT_USAGE, r
    assert not events(env, "select")
    r = env.run("choose", "vid", "slot1", "stop", stdin=StringIO("0\n"), stdout=StringIO())
    assert r.code == EXIT_USAGE and not events(env, "choice")


def test_a6_09_non_tty_is_refused_in_a_real_subprocess_even_with_the_test_hook(pv):
    """A separate process with piped stdin: refused (exit 2), nothing written. The test hook is ignored outside pytest."""
    env, mids, _ = pv
    e = dict(os.environ, MOTION_ARCHIVE_TEST_HOOKS="1")
    # The child starts at normal priority with the original 120 s timeout: it needs 1-2 s (measured), but a fresh Python at the parent's
    # BelowNormal priority was starved for 130 s on the shared machine (the test then measured the scheduler, not the
    # refusal). The refusal-comes-first order is asserted separately and deterministically below.
    flags = 0x00000020 if os.name == "nt" else 0                   # NORMAL_PRIORITY_CLASS
    for argv in (select_args("--number", "2"), ["choose", "vid", "slot1", "stop"]):
        p = subprocess.run([sys.executable, "-m", "motion_archive", "--archive", str(env.base), *argv], input="2\n0\n",
                           capture_output=True, text=True, env=e, timeout=120, creationflags=flags)
        assert p.returncode == EXIT_USAGE, (p.stdout, p.stderr)
    assert not events(env, "select") and not events(env, "choice")


def test_a6_09_a_typed_number_that_is_not_a_candidate_is_refused(pv):
    env, mids, _ = pv
    for typed in ("0", "4", "x", "2.0", ""):
        r = tty(env, *select_args(), typed=typed)
        assert r.code == EXIT_USAGE, (typed, r)
    assert not events(env, "select")


def test_a6_09_number_flag_must_match_what_is_typed(pv):
    env, mids, _ = pv
    assert tty(env, *select_args("--number", "3"), typed="2").code == EXIT_USAGE
    assert not events(env, "select")
    assert tty(env, *select_args("--number", "2"), typed="2").code == EXIT_OK


def test_a6_09_digits_typed_in_another_script_are_stored_as_ascii(pv):
    env, mids, _ = pv
    assert tty(env, *select_args(), typed=chr(0x662)).code == EXIT_OK                   # Arabic-Indic two
    assert events(env, "select")[0]["confirmation"]["typed"] == "2" and events(env, "select")[0]["chosen"] == mids[1]


# ---------------------------------------------------------------- decisions-file mode

def log_env(tmp_path, text):
    env = make_env(tmp_path, "logrepo")
    f = tmp_path / "outside" / "decisions.txt"
    f.parent.mkdir()
    f.write_text(text, encoding="utf-8")
    assert env.run("decisions", "init", f).code == 0
    return env, f


def log_setup(tmp_path, n=3, text="notes\n"):
    """A decisions-file repo with ``n`` entries and one effective preview of all of them."""
    env, f = log_env(tmp_path, text)
    for i in range(n):
        assert env.add(i).code == 0
    arc = open_archive(env)
    mids = entry_ids(env)
    h = "a" * 64
    with arc.lock():
        pvev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": mids, "grid_sha256": h,
                                      "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                      "render_receipt_sha256": h})
    return env, f, arc, mids, pvev


def add_preview(arc, mids, grid_char="b"):
    h = grid_char * 64
    with arc.lock():
        return arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": mids, "grid_sha256": h,
                                      "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                      "render_receipt_sha256": h})


def row_args(row, at, *extra):
    return select_args(*extra, "--quote", row, "--quote-at", at)


def test_a6_log_mode_a_whole_decision_row_is_accepted_and_the_mode_is_recorded(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 2, tail=" ; it fits the scene")
    f.write_text("notes\n" + row + "\n", encoding="utf-8")
    r = env.run(*row_args(row, at))
    assert r.code == EXIT_OK, r
    sel = events(env, "select")[0]
    assert sel["confirmation"]["mode"] == "log" and sel["chosen"] == mids[1]          # the number came from the row
    assert sel["confirmation"]["quote"] == row and sel["preview"] == pvev["event_id"]
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "PASS" and code == 0
    assert len(events(env, "suitability")) == 3                                          # the note and two rejections


def test_a6_log_mode_number_flag_may_only_repeat_the_row(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 3)
    f.write_text(row + "\n", encoding="utf-8")
    assert env.run(*row_args(row, at, "--number", "1")).code == EXIT_FAIL
    assert not events(env, "select")
    assert env.run(*row_args(row, at, "--number", "3")).code == EXIT_OK
    assert events(env, "select")[0]["chosen"] == mids[2]


# the four ways an agent could bend a quote (audit round 1): each one must fail with exit 1 and write nothing

def test_a6_log_attack_1_a_fragment_of_the_owners_sentence_confirms_nothing(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 3, tail=" ; do not use 2, use 3")
    f.write_text(row + "\n", encoding="utf-8")
    fragments = [row[len(at) + 1:],                                       # no timestamp
                 "select 2 preview " + row.split(" preview ")[1],         # the start cut off and a number swapped in
                 row.split(" ; ")[1]]                                     # only the free text
    for q in fragments:
        r = env.run(*row_args(q, at, "--number", "2"))
        assert r.code == EXIT_FAIL, (q, r)
    # the row without its tail is a valid row but only a PART of the line in the file: not a whole line, refused
    r = env.run(*row_args(row[: row.index(" ; ")], at))
    assert r.code == EXIT_FAIL and "whole line" in r.err, r
    assert not events(env, "select")


def test_a6_log_attack_2_a_row_that_names_another_number_cannot_select_this_one(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 3, tail=" ; do not use 2, use 3")
    f.write_text(row + "\n", encoding="utf-8")
    assert env.run(*row_args(row, at, "--number", "2")).code == EXIT_FAIL                  # --number against the row
    edited = row.replace("select 3", "select 2", 1)                                          # the row edited, not in the file
    assert env.run(*row_args(edited, at)).code == EXIT_FAIL
    assert env.run(*row_args(row + " ", at, "--number", "2")).code == EXIT_FAIL
    assert not events(env, "select")
    # the same attack made through the library (as if a foreign line arrived in a merge): inert, AR33 FAILs
    forged = {"schema": "human-confirmation/1", "mode": "log", "quote": row, "quote_at": at}
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[1],
                          "rejected": [], "confirmation": forged})
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"


def test_a6_log_attack_3_a_row_older_than_the_preview_is_refused(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 2, at="2020-01-01 09:00")
    f.write_text(row + "\n", encoding="utf-8")
    r = env.run(*row_args(row, at))
    assert r.code == EXIT_FAIL and "older" in r.err, r
    assert not events(env, "select")
    forged = {"schema": "human-confirmation/1", "mode": "log", "quote": row, "quote_at": at}
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[1],
                          "rejected": [], "confirmation": forged})
    assert gate(verify_doc(env)[1], "AR33")["status"] == "FAIL"


def test_a6_log_attack_4_a_row_for_the_watched_preview_cannot_pick_from_a_reordered_one(tmp_path):
    env, f, arc, mids, p1 = log_setup(tmp_path)
    row, at = select_row(p1, 2)                                        # the person watched P1 and chose its cell 2
    f.write_text(row + "\n", encoding="utf-8")
    p2 = add_preview(arc, [mids[2], mids[0], mids[1]], "c")           # written later, the cells are reordered
    r = env.run(*row_args(row, at, "--preview", p2["event_id"]))
    assert r.code == EXIT_FAIL and "another preview" in r.err, r
    assert not events(env, "select")
    # without --preview the row decides which preview is meant: P1, never "the newest"
    assert env.run(*row_args(row, at)).code == EXIT_OK
    sel = events(env, "select")[0]
    assert sel["preview"] == p1["event_id"] and sel["chosen"] == mids[1]
    # the same attack made through the library: a select on P2 under P1's row is inert and AR33 FAILs
    (tmp_path / "second").mkdir()
    env2, f2, arc2, mids2, q1 = log_setup(tmp_path / "second")
    row2, at2 = select_row(q1, 2)
    f2.write_text(row2 + "\n", encoding="utf-8")
    q2 = add_preview(arc2, [mids2[2], mids2[0], mids2[1]], "a")      # the same grid hash: only the preview id tells them apart
    conf = {"schema": "human-confirmation/1", "mode": "log", "quote": row2, "quote_at": at2}
    forge(env2, "select", {"video": "vid", "slot": "slot1", "preview": q2["event_id"], "chosen": q2["candidates"][1],
                           "rejected": [], "confirmation": conf})
    assert gate(verify_doc(env2)[1], "AR33")["status"] == "FAIL"


def test_a6_log_mode_quote_not_in_the_file_is_refused(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path, n=2)
    row, at = select_row(pvev, 1)                                      # a valid row, but the file does not hold it
    for extra in (["--quote", row, "--quote-at", at], ["--quote", row], []):
        r = env.run(*select_args("--number", "1", *extra))
        assert r.code in (EXIT_FAIL, EXIT_USAGE), (extra, r)
    assert env.run(*row_args(row, at)).code == EXIT_FAIL
    assert not events(env, "select")


def test_a6_log_mode_missing_file_is_an_explicit_error(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path, n=2)
    row, at = select_row(pvev, 1)
    f.write_text(row + "\n", encoding="utf-8")
    f.unlink()
    r = env.run(*row_args(row, at))
    assert r.code in (EXIT_FAIL, EXIT_USAGE) and "cannot be read" in r.err
    assert not events(env, "select")


# ---------------------------------------------------------------- A6.6 preview is required, the list is the list

def test_a6_06_select_without_a_preview_is_refused(env):
    for i in range(2):
        assert env.add(i).code == 0
    r = tty(env, *select_args(), typed="1")
    assert r.code == EXIT_USAGE and "preview" in r.err
    assert not events(env, "select")


def test_a6_06_a_forged_select_for_an_id_outside_the_preview_is_inert(pv):
    env, mids, pvev = pv
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": "m_" + "7" * 24,
                          "rejected": [], "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "1"}})
    f = open_archive(env).fold()
    assert not f.effective_events("select")
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "FAIL" and code == 1


def test_a6_06_a_preview_of_another_video_does_not_serve(pv):
    env, mids, pvev = pv
    r = tty(env, "select", "other", "slot1", "--why", "x", typed="1")
    assert r.code == EXIT_USAGE and not events(env, "select")


# ---------------------------------------------------------------- A6.7 / A6.11 rejection and suitability

def test_a6_11_select_writes_one_suitability_note_per_rejected_and_one_for_the_reason(pv):
    env, mids, _ = pv
    assert tty(env, *select_args("--reject-reason", "context_mismatch", "--note", "other scene"), typed="1").code == 0
    suit = events(env, "suitability")
    assert len(suit) == 3
    bad = {s["target"]: s for s in suit if s["verdict"] == "unsuitable"}
    assert set(bad) == {mids[1], mids[2]} and all(s["reason"] == "context_mismatch" and s["note"] == "other scene" for s in bad.values())
    good = [s for s in suit if s["verdict"] == "suitable"]
    assert len(good) == 1 and good[0]["target"] == mids[0] and good[0]["note"] == "best arm swing for this scene"
    for m in mids:                                                   # nothing was deleted: every entry still resolves
        assert env.run("show", m).code == 0
    v = json.loads(env.run("show", mids[1]).out)
    assert v["suitability"][0]["verdict"] == "unsuitable" and v["rejected_in"]


def test_a6_why_is_required_and_english_ascii(pv):
    env, mids, _ = pv
    assert env.run("select", "vid", "slot1").code == EXIT_USAGE
    assert tty(env, "select", "vid", "slot1", "--why", "   ", typed="1").code == EXIT_USAGE
    assert tty(env, "select", "vid", "slot1", "--why", "g" + chr(0xfc) + "zel", typed="1").code == EXIT_USAGE
    assert tty(env, *select_args("--reject-reason", "weird"), typed="1").code == EXIT_USAGE
    assert not events(env, "select")


def test_a6_07_rejected_candidate_is_not_listed_again_unless_asked(pv):
    env, mids, _ = pv
    assert tty(env, *select_args(), typed="1").code == 0
    r = env.run("candidates", "vid", "slot1")
    ids_ = [ln.split("\t")[1] for ln in r.out.splitlines() if ln.startswith(("1\t", "2\t", "3\t"))]
    assert ids_ == [mids[0]] and "hidden: 2" in r.out
    r = env.run("candidates", "vid", "slot1", "--include-rejected")
    lines = [ln for ln in r.out.splitlines() if ln[:2] in ("1\t", "2\t", "3\t")]
    assert len(lines) == 3 and sum("rejected here before" in ln for ln in lines) == 2
    r = env.run("candidates", "other-video", "slot1")                 # elsewhere: listed, with the note as information
    lines = [ln for ln in r.out.splitlines() if ln[:2] in ("1\t", "2\t", "3\t")]
    assert len(lines) == 3 and not any("rejected here before" in ln for ln in lines)
    assert any("elsewhere: 1" in ln for ln in lines)


def test_a6_retracting_a_select_needs_a_human_and_frees_the_rejected(pv):
    env, mids, _ = pv
    assert tty(env, *select_args(), typed="2").code == 0
    sel = events(env, "select")[0]
    r = env.run("retract", "--event", sel["event_id"][:12], "--reason", "changed my mind")           # no console: refused
    assert r.code == EXIT_USAGE
    assert tty(env, "retract", "--event", sel["event_id"][:12], "--reason", "changed my mind", typed=sel["event_id"][:8]).code == 0
    assert wf.rejected_ids(open_archive(env).fold(), "vid", "slot1") == set()


def test_a6_11_suitability_command_marks_and_ranking_follows_but_removes_nothing(pv):
    env, mids, _ = pv
    assert env.run("suitability", mids[0], "vid", "slot1", "--verdict", "unsuitable", "--reason", "camera", "--note", "front view").code == 0
    assert env.run("suitability", mids[2], "vid", "slot1", "--verdict", "suitable", "--reason", "other").code == 0
    r = env.run("candidates", "vid", "slot1")
    rows = [ln.split("\t")[1] for ln in r.out.splitlines() if ln[:2] in ("1\t", "2\t", "3\t")]
    assert rows == [mids[2], mids[1], mids[0]]                       # suitable first, unsuitable last, all three present
    assert env.run("suitability", mids[1], "vid", "slot1", "--verdict", "maybe", "--reason", "camera").code == EXIT_USAGE


# ---------------------------------------------------------------- candidates: ranking, context, no padding

def test_a6_candidates_never_pad_and_record_what_was_listed(tmp_path):
    env = make_env(tmp_path, config_extra=CTX)
    for i in range(2):
        assert env.add(i).code == 0
    r = env.run("candidates", "vid", "slot1")
    assert r.code == 0 and sum(1 for ln in r.out.splitlines() if ln[:2] in ("1\t", "2\t", "3\t")) == 2
    ev = events(env, "candidates")[0]
    assert len(ev["listed"]) == 2 and ev["ranking_rule"].startswith("ar-rank/1")


def test_a6_candidates_limit_above_the_round_maximum_is_refused(env):
    assert env.add(0).code == 0
    assert env.run("candidates", "vid", "slot1", "--limit", "6").code == EXIT_USAGE
    assert env.run("candidates", "vid", "slot1", "--limit", "0").code == EXIT_USAGE
    assert env.run("candidates", "vid", "slot1", "--limit", "1").code == EXIT_OK


def test_a6_candidates_context_is_a_closed_vocabulary_and_narrows(tmp_path):
    env = make_env(tmp_path, config_extra=CTX)
    mids = []
    for i in range(3):
        assert env.add(i).code == 0
    mids = entry_ids(env)
    arc = open_archive(env)
    with arc.lock():
        arc.append("context", {"target": mids[0], "context": {"sport": "tennis"}})
        arc.append("context", {"target": mids[1], "context": {"sport": "golf"}})
    assert env.run("candidates", "vid", "slot1", "--context", "sport=cricket").code == EXIT_USAGE
    assert env.run("candidates", "vid", "slot1", "--context", "colour=red").code == EXIT_USAGE
    r = env.run("candidates", "vid", "slot1", "--context", "sport=tennis")
    assert [ln.split("\t")[1] for ln in r.out.splitlines() if ln[:2] in ("1\t", "2\t")] == [mids[0]]


def test_a6_16_empty_archive_none_found_then_choose_generate_on_the_empty_listing(env):
    r = env.run("slot", "vid", "slot1")
    assert r.code == EXIT_FAIL and "none found" in r.out and "owner decides" in r.out
    cand = events(env, "candidates")
    assert len(cand) == 1 and cand[0]["listed"] == []
    assert not events(env, "preview")                                   # nothing to render, no Blender needed
    r = tty(env, "choose", "vid", "slot1", "generate", "2", "--basis", cand[0]["event_id"], typed="2")
    assert r.code == EXIT_OK, r
    ch = events(env, "choice")[0]
    assert ch["answer"] == "generate" and ch["n"] == 2 and ch["basis"] == {"kind": "candidates", "event_id": cand[0]["event_id"]}
    assert ch["confirmation"]["mode"] == "terminal"
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "WARN"


def test_a6_16_a_full_candidates_listing_cannot_be_a_basis(env):
    assert env.add(0).code == 0
    env.run("candidates", "vid", "slot1")
    full = events(env, "candidates")[0]
    r = tty(env, "choose", "vid", "slot1", "generate", "2", "--basis", full["event_id"], typed="2")
    assert r.code == EXIT_USAGE and not events(env, "choice")
    # a forged choice with that basis is inert and AR33 fails
    forge(env, "choice", {"video": "vid", "slot": "slot1", "basis": {"kind": "candidates", "event_id": full["event_id"]},
                          "answer": "generate", "n": 2,
                          "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "2"}})
    assert not open_archive(env).fold().effective_events("choice")


def test_a6_16_preview_is_still_required_for_select_on_an_empty_archive(env):
    env.run("slot", "vid", "slot1")
    assert tty(env, *select_args(), typed="1").code == EXIT_USAGE


def test_a6_choose_validates_counts_and_the_typed_text(env):
    env.run("slot", "vid", "slot1")
    cand = events(env, "candidates")[0]["event_id"]
    assert tty(env, "choose", "vid", "slot1", "generate", "6", typed="6").code == EXIT_USAGE
    assert tty(env, "choose", "vid", "slot1", "generate", typed="1").code == EXIT_USAGE
    assert tty(env, "choose", "vid", "slot1", "stop", "3", typed="3").code == EXIT_USAGE
    assert tty(env, "choose", "vid", "slot1", "generate", "2", typed="3").code == EXIT_USAGE      # typed differs
    assert not events(env, "choice")
    assert tty(env, "choose", "vid", "slot1", "stop", typed="0").code == EXIT_OK
    assert events(env, "choice")[0]["answer"] == "stop" and events(env, "choice")[0]["n"] == 0


# ---------------------------------------------------------------- A6.8 / A6.12 / A6.13 unconfirmed decisions are inert

def test_a6_08_unconfirmed_select_is_inert_ar33_fails_and_export_for_video_refuses(pv):
    env, mids, pvev = pv
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[0], "rejected": []})
    f = open_archive(env).fold()
    assert not f.effective_events("select") and f.entries[mids[0]].selected_in == []
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"
    r = env.run("export", mids[0], "--blender", "--for-video", "vid", "--slot", "slot1", "--out", env.work / "x.blend")
    assert r.code == EXIT_FAIL and "AR39" in r.out and "FAIL" in r.out


def test_a6_12_unconfirmed_generate_request_is_no_request(env):
    env.run("slot", "vid", "slot1")
    cand = events(env, "candidates")[0]["event_id"]
    ev = forge(env, "choice", {"video": "vid", "slot": "slot1", "basis": {"kind": "candidates", "event_id": cand},
                               "answer": "generate", "n": 2})
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "FAIL"
    r = env.run("generate", "--choice", ev["event_id"])
    assert r.code == EXIT_FAIL and "no recorded human request" in r.err


def test_a6_13_confirmed_request_without_a_generator_exits_3(env):
    env.run("slot", "vid", "slot1")
    cand = events(env, "candidates")[0]["event_id"]
    assert tty(env, "choose", "vid", "slot1", "generate", "2", "--basis", cand, typed="2").code == 0
    ch = events(env, "choice")[0]
    r = env.run("generate", "--choice", ch["event_id"])
    assert r.code == EXIT_IO and "no generator configured" in r.err


def test_a6_17_unconfirmed_retract_of_a_select_changes_nothing_and_ar33_fails(pv):
    env, mids, pvev = pv
    assert tty(env, *select_args(), typed="1").code == 0
    sel = events(env, "select")[0]
    forge(env, "retract", {"target_event": sel["event_id"], "reason": "sneaky"}, created="2026-12-02T12:00:00Z")
    f = open_archive(env).fold()
    assert f.entries[mids[0]].selected_in == [sel["event_id"]]            # the select stays valid
    code, doc = verify_doc(env)
    assert gate(doc, "AR33")["status"] == "FAIL"


def test_a6_17_manual_delivery_without_a_confirmed_plan_changes_nothing(env):
    """An unconfirmed manual ``delivery`` line is not counted (A3 rule, re-checked here for the workflow)."""
    from motion_archive import delivery as dlv
    forge(env, "delivery", {"doc": "sha256:" + "b" * 64, "name": "vid", "output_sha256": "c" * 64, "origin": "manual"})
    arc = open_archive(env)
    docs, _ = dlv.effective_deliveries(arc, arc.fold())
    assert docs == []


# ---------------------------------------------------------------- A6.10 one candidate is a valid choice

def test_a6_10_a_single_candidate_can_be_selected(env):
    assert env.add(0).code == 0
    arc, mids = open_archive(env), entry_ids(env)
    h = "a" * 64
    with arc.lock():
        arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot1", "candidates": mids, "grid_sha256": h, "camera_sha256": h,
                               "display_offsets": {}, "export_receipts": [h], "render_receipt_sha256": h})
    r = tty(env, *select_args(), typed="1")
    assert r.code == 0 and events(env, "select")[0]["rejected"] == []
    assert open_archive(env).fold().entries[mids[0]].selected_in


# ---------------------------------------------------------------- A6.3 counts (before any tool is needed)

def test_a6_03_preview_count_limits_are_usage_errors_before_any_tool_runs(tmp_path):
    env = make_env(tmp_path)
    for i in range(6):
        assert env.add(i).code == 0
    mids = entry_ids(env)
    r = env.run("preview", "vid", "slot1", "--ids", *mids)                  # 6
    assert r.code == EXIT_USAGE and "at most 5" in r.err
    r = env.run("preview", "vid", "slot1", "--ids", mids[0], mids[0])        # a duplicate
    assert r.code == EXIT_USAGE
    r = env.run("preview", "vid", "slot1")                                   # no candidates event
    assert r.code == EXIT_USAGE
    env.run("candidates", "vid", "slot1", "--limit", "1")
    arc = open_archive(env)
    with arc.lock():
        arc.append("candidates", {"video": "v2", "slot": "s", "context": {}, "listed": [], "ranking_rule": "x"})
    r = env.run("preview", "v2", "s")                                        # 0
    assert r.code == EXIT_USAGE and "0 candidates" in r.err
    assert not events(env, "preview")


def test_a6_preview_geometry_pure_functions():
    assert pvm.layout_for(1) == (1, 1) and pvm.layout_for(3) == (3, 1) and pvm.layout_for(4) == (3, 2) and pvm.layout_for(5) == (3, 2)
    assert pvm.xstack_layout(5) == "0_0|w0_0|w0+w1_0|0_h0|w0_h0"
    assert pvm.xstack_layout(2) == "0_0|w0_0"
    with pytest.raises(Exception):
        pvm.layout_for(6)
    with pytest.raises(Exception):
        pvm.layout_for(0)


def test_a6_camera_hash_is_stable_has_no_floats_and_changes_with_the_profile(env):
    n1, p1 = pvm.camera_profile(open_archive(env), None)
    h1 = pvm.camera_sha256(n1, p1)
    assert h1 == pvm.camera_sha256(n1, dict(p1))
    p2 = {**p1, "lens": 50.0}
    assert pvm.camera_sha256(n1, p2) != h1
    p = env.base / "motion-archive.toml"
    p.write_text(p.read_text(encoding="utf-8") + '\n[preview]\ndefault_camera = "side"\n[preview.cameras.side]\n'
                 'location = [6.0, 0.0, 1.4]\nrotation_euler = [1.55, 0.0, 1.57]\nlens = 35\n', encoding="utf-8")
    n3, p3 = pvm.camera_profile(open_archive(env), None)
    assert n3 == "side" and pvm.camera_sha256(n3, p3) != h1
    with pytest.raises(Exception):
        pvm.camera_profile(open_archive(env), "missing")


def test_a6_preview_recheck_is_notm_when_the_grid_is_not_on_this_machine(pv):
    env, mids, pvev = pv
    r = env.run("preview", "vid", "slot1", "--recheck", pvev["event_id"], "--json", env.work / "r.json")
    assert r.code == EXIT_FAIL and "NOTM" in r.out                      # unmeasured is never a pass


# ---------------------------------------------------------------- the human-choice mark stays local

def test_a6_mark_has_no_personal_data_and_can_be_stripped(pv):
    env, mids, pvev = pv
    assert tty(env, *select_args(), typed="1").code == 0
    sel = events(env, "select")[0]
    mark = human.build_mark(sel, pvev, total=3)
    assert human.validate_mark(mark) == [] and "quote" not in json.dumps(mark) and "typed" not in json.dumps(mark)
    meta = {"human-choice": mark, "other": 1}
    assert human.strip_mark(meta) == {"other": 1}
    assert human.build_mark(sel, pvev, enabled=False) is None


# ---------------------------------------------------------------- A6.15 documentation

RULE = ("Never auto-select. A human picks from a numbered same-camera grid. Generation runs only on request, as one batched "
        "sweep. Choices, rejections and suitability notes are append-only. Only used and stable motions are archived.")


def test_a6_15_readme_and_workflow_doc_carry_the_rule_paragraph_and_the_honest_limits():
    repo = Path(__file__).resolve().parents[3]
    doc = (repo / "docs" / "MOTION_WORKFLOW.md").read_text(encoding="utf-8")
    readme = (repo / "modules" / "motion_archive" / "README.md").read_text(encoding="utf-8")
    assert RULE in doc and RULE in readme
    limits = doc.split("## Honest limits", 1)[1].split("\n## ", 1)[0]
    bullets = [ln for ln in limits.splitlines() if ln.startswith("- ")]
    assert len(bullets) == 8 and any("AR36" in b for b in bullets)             # the five of A6 plus the audit rounds 1 and 2 limits
    assert any("cannot be verified" in b for b in bullets) and any("One effective" in b for b in bullets)
    assert all(ord(ch) < 128 for ch in doc + readme)
    for word in ("sign", "signature"):                      # no signing anywhere in the workflow text
        for ln in doc.splitlines():
            assert not (word in ln.lower() and "no sign" not in ln.lower() and "signing" not in ln.lower()), ln


def test_a6_example_config_loads_and_declares_the_preview_camera():
    from motion_archive import config as cfgmod
    p = Path(__file__).resolve().parents[1] / "examples" / "motion-archive.toml"
    cfg = cfgmod.load(p)
    assert cfg.section("workflow")["max_per_round"] == 5 and cfg.section("preview")["cell"] == [480, 270]


# ---------------------------------------------------------------- AR36 / AR34 as pure functions

@pytest.mark.parametrize("runs,locks,builds,want", [(1, 1, 1, "PASS"), (1, 0, 1, "PASS"), (5, 1, 1, "FAIL"), (1, 2, 1, "FAIL"),
                                                    (1, 1, 2, "FAIL"), (0, 0, 0, "NOTM"), (1, 0, 0, "NOTM")])
def test_a6_04_ar36_status_table(runs, locks, builds, want):
    assert pvm.ar36_status(runs, locks, builds) == want


def _synthetic_grid(path: Path, *, n_cells=5, frames=5, cell=(480, 270), flat_cell=None, lit_empty=False, size=None,
                    perm=None, step=40):
    """A grid whose cell k shows its own grey level plus a ramp (``perm[k]`` names the content shown instead)."""
    import numpy as np
    cols, rows = pvm.layout_for(n_cells)
    w, h = cell
    W, H = size or (cols * w, rows * h)
    data = bytearray()
    for _ in range(frames):
        img = np.zeros((H, W, 3), np.uint8)
        for pos in range(n_cells):
            r, c = divmod(pos, cols)
            k = pos if perm is None else perm[pos]
            ramp = np.linspace(0, 60, w, dtype=np.float64)[None, :, None] * np.ones((h, 1, 3))
            blk = np.clip(20 + step * k + ramp, 0, 255).astype(np.uint8)
            if flat_cell == pos:
                blk[:] = 120
            img[r * h:(r + 1) * h, c * w:(c + 1) * w] = blk
        if lit_empty and n_cells < cols * rows:
            r, c = divmod(n_cells, cols)
            img[r * h:(r + 1) * h, c * w:(c + 1) * w] = 200
        data += img.tobytes()
    import shutil
    p = subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", str(path)],
                       input=bytes(data), capture_output=True)
    assert p.returncode == 0, p.stderr
    return path


def _cells(n, frames=5):
    return [pvm.Cell(f"m_{i:024x}", i + 1, f"c{i + 1}", frames, "PASS") for i in range(n)]


def _grid_fps(grid, n, cells=None, cell=(480, 270), frames=5):
    """Fingerprints taken from a good grid (what the preview writes into its receipt)."""
    from render_qa import common
    cols, _r = pvm.layout_for(n)
    w, h = cell
    mids = pvm.fp_frames(frames)
    info = common.video_info(grid)
    gw, gh = int(info["width"]), int(info["height"])
    fr = common.read_video_frames(grid, sorted(set(mids)), None, pix="gray")
    return [b"".join(pvm.fingerprint(fr[k].reshape(gh, gw)[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w])
                     for k in mids) for i in range(n)]


def test_a6_05_ar34_check_grid_passes_a_good_grid_and_fails_each_kind_of_mismatch(tmp_path):
    fps = pvm.Fps.parse("30/1")
    good = _synthetic_grid(tmp_path / "g.mp4")
    h = "a" * 64
    good_fp = _grid_fps(good, 5)
    r = pvm.check_grid(good, _cells(5), fps, (480, 270), h, h, [], fingerprints=good_fp)
    assert r["status"] == "PASS" and r["cells"] == 5 and r["order"]["status"] == "PASS"
    r = pvm.check_grid(good, _cells(5), fps, (480, 270), h, h, [])                                           # no fingerprints
    assert r["status"] == "NOTM" and r["order"]["status"] == "WARN"                                        # order not measured: never PASS
    assert pvm.check_grid(good, _cells(5), fps, (480, 270), h, "b" * 64, [])["status"] == "FAIL"            # camera hash
    assert pvm.check_grid(good, _cells(5, frames=7), fps, (480, 270), h, h, [])["status"] == "FAIL"        # frame count
    assert pvm.check_grid(good, _cells(4), fps, (480, 270), h, h, [])["status"] == "FAIL"                  # 4 cells: cell 5 should be black
    assert pvm.check_grid(good, _cells(5), fps, (240, 270), h, h, [])["status"] in ("FAIL", "NOTM")        # wrong cell size
    flat = _synthetic_grid(tmp_path / "f.mp4", flat_cell=2)
    assert pvm.check_grid(flat, _cells(5), fps, (480, 270), h, h, [])["status"] == "FAIL"                  # a filled cell is flat
    lit = _synthetic_grid(tmp_path / "l.mp4", lit_empty=True)
    assert pvm.check_grid(lit, _cells(5), fps, (480, 270), h, h, [])["status"] == "FAIL"                   # the empty cell is lit
    r = pvm.check_grid(tmp_path / "missing.mp4", _cells(5), fps, (480, 270), h, h, [])
    assert r["status"] == "NOTM"                                                                             # unmeasured is never a pass


def test_a6_05_ar34_measures_the_cell_order(tmp_path):
    fps = pvm.Fps.parse("30/1")
    h = "a" * 64
    good = _synthetic_grid(tmp_path / "g.mp4")
    good_fp = _grid_fps(good, 5)
    swapped = _synthetic_grid(tmp_path / "s.mp4", perm=[1, 0, 2, 3, 4])                  # cells 1 and 2 exchanged
    r = pvm.check_grid(swapped, _cells(5), fps, (480, 270), h, h, [], fingerprints=good_fp)
    assert r["status"] == "FAIL" and any(b["problem"].startswith("cell content") for b in r["bad"])
    reverse = _synthetic_grid(tmp_path / "r.mp4", perm=[4, 3, 2, 1, 0])                  # the whole grid reversed
    r = pvm.check_grid(reverse, _cells(5), fps, (480, 270), h, h, [], fingerprints=good_fp)
    assert r["status"] == "FAIL" and len([b for b in r["bad"] if b["problem"].startswith("cell content")]) >= 4
    # candidates that look the same cannot be ordered by picture: reported as not measured (WARN), never PASS
    twin = _synthetic_grid(tmp_path / "t.mp4", perm=[0, 0, 2, 3, 4])
    r = pvm.check_grid(twin, _cells(5), fps, (480, 270), h, h, [], fingerprints=_grid_fps(twin, 5))
    assert r["status"] == "NOTM" and [c["status"] for c in r["order"]["cells"]][:2] == ["NOTM", "NOTM"]      # numbers not checked here


def _png_bytes(img) -> bytes:
    """A truecolour PNG of an (h, w, 3) uint8 array, written without any external tool."""
    import struct
    import zlib
    h, w, _c = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _real_grid(tmp_path, name, n, *, content=None, numbers=None, levels=None, cids=None):
    """A grid built by ``build_grid`` (numbers and captions included) from synthetic frames. ``content[p]`` is the
    candidate whose frames sit at position p, ``numbers[p]`` the number drawn there. Returns (grid, cells, fingerprints)."""
    import shutil
    import numpy as np
    w, h = 480, 270
    work = tmp_path / name
    ff = shutil.which("ffmpeg")
    fps_ = pvm.Fps.parse("30/1")
    fps_list = []
    for k in range(n):
        d = work / f"c{k + 1}" / "frames"
        d.mkdir(parents=True)
        ramp = np.linspace(0, 60, w, dtype=np.float64)[None, :, None] * np.ones((h, 1, 3))
        img = np.clip(20 + 45 * (k if levels is None else levels[k]) + ramp, 0, 255).astype(np.uint8)
        png = _png_bytes(img)                                       # no ffmpeg call: the five frames of a cell are identical
        for fr in range(5):
            (d / f"{fr + 1:05d}.png").write_bytes(png)
        fps_list.append(pvm.cell_fingerprint(d, 5, (w, h), ff))
    content = content or list(range(n))
    numbers = numbers or list(range(1, n + 1))
    cells = []
    for pos in range(n):
        c = pvm.Cell((cids[content[pos]] if cids else f"m_{content[pos]:024x}"), numbers[pos], f"c{content[pos] + 1}", 5, "PASS")
        c.caption = ["dur 0.2s", "gates P0 W0 F0", "used: 0 videos"]
        cells.append(c)
    out = work / "grid.mp4"
    pvm.build_grid(work, cells, fps_, (w, h), out, ff)
    return out, cells, fps_list


def _cell_receipts(base, mids):
    """The export receipt of every cell next to the grid (``<grid>.cell<k>.json``); returns their hashes in cell order."""
    from motion_archive import ids
    out = []
    for k, m in enumerate(mids, 1):
        cp = Path(str(base) + f".cell{k}.json")
        cp.write_text(json.dumps({"inputs": {"candidate": m}}), encoding="utf-8")
        out.append(ids.sha256_file(cp))
    return out


def test_a6_05_real_grid_order_and_numbers_are_measured(tmp_path):
    fps = pvm.Fps.parse("30/1")
    h = "a" * 64
    n = 4
    grid, cells, fp = _real_grid(tmp_path, "good", n)
    r = pvm.check_grid(grid, cells, fps, (480, 270), h, h, [], fingerprints=fp, digits=True)
    assert r["status"] == "PASS" and r["order"]["status"] == "PASS" and r["digits"]["status"] == "PASS", r
    # the candidates in reversed order but the numbers 1..4 in place: the content is not the candidate of that position
    rev, rcells, _ = _real_grid(tmp_path, "rev", n, content=[3, 2, 1, 0])
    r = pvm.check_grid(rev, rcells, fps, (480, 270), h, h, [], fingerprints=fp, digits=True)
    assert r["status"] == "FAIL" and any(b["problem"].startswith("cell content") for b in r["bad"]), r
    # the contents in place but the numbers drawn in reverse: the person would pick the wrong cell
    num, ncells, _ = _real_grid(tmp_path, "num", n, numbers=[4, 3, 2, 1])
    r = pvm.check_grid(num, ncells, fps, (480, 270), h, h, [], fingerprints=fp, digits=True)
    assert r["status"] == "FAIL" and any("number drawn" in b["problem"] for b in r["bad"]), r


def test_a6_05_a_close_cell_that_belongs_to_another_candidate_fails_even_when_it_is_near(tmp_path):
    """Grey levels only 2 apart: the own distance is small, but the content is nearer to another candidate."""
    fps = pvm.Fps.parse("30/1")
    h = "a" * 64
    good = _synthetic_grid(tmp_path / "g2.mp4", step=2)
    fp = _grid_fps(good, 5)
    r = pvm.check_grid(good, _cells(5), fps, (480, 270), h, h, [], fingerprints=fp)
    assert r["status"] == "PASS", r["order"]
    swapped = _synthetic_grid(tmp_path / "s2.mp4", step=2, perm=[1, 0, 2, 3, 4])
    r = pvm.check_grid(swapped, _cells(5), fps, (480, 270), h, h, [], fingerprints=fp)
    assert r["status"] == "FAIL" and [c["status"] for c in r["order"]["cells"]][:2] == ["FAIL", "FAIL"], r["order"]


def test_a6_05_combine_order_table():
    c = pvm.combine_order
    assert c(True, "PASS", "PASS")[0] == "FAIL"
    assert c(False, "PASS", "PASS")[0] == "PASS" and c(False, "PASS", None)[0] == "PASS"
    assert c(False, "PASS", "WARN")[0] == "WARN"                              # numbers asked for and not measurable
    st, why = c(False, "WARN", "PASS")
    assert st == "WARN" and "drawn labels only" in why                       # fingerprints inconclusive, numbers verified
    assert c(False, "WARN", None)[0] == "NOTM" and c(False, "WARN", "WARN")[0] == "NOTM"      # nobody verified the order


def test_a6_05_alike_candidates_are_warn_when_the_drawn_numbers_verify_and_notm_when_they_do_not(tmp_path, monkeypatch):
    fps = pvm.Fps.parse("30/1")
    h = "a" * 64
    grid, cells, fp = _real_grid(tmp_path, "twin", 3, levels=[0, 0, 2])      # candidates 1 and 2 look the same
    r = pvm.check_grid(grid, cells, fps, (480, 270), h, h, [], fingerprints=fp, digits=True)
    assert r["status"] == "WARN" and r["order"]["status"] == "WARN" and r["digits"]["status"] == "PASS", r
    assert "drawn labels only" in r["message"]
    r = pvm.check_grid(grid, cells, fps, (480, 270), h, h, [], fingerprints=fp, digits=False)           # numbers not asked for
    assert r["status"] == "NOTM", r
    monkeypatch.setattr(pvm, "digit_template", lambda *a, **k: None)                                    # templates unavailable
    r = pvm.check_grid(grid, cells, fps, (480, 270), h, h, [], fingerprints=fp, digits=True)
    assert r["status"] == "NOTM" and r["digits"]["status"] == "WARN", r


def test_a6_05_a_preview_without_a_verified_order_cannot_be_selected(pv, tmp_path):
    env, mids, _p = pv
    arc = open_archive(env)
    h = "c" * 64
    with arc.lock():
        bad_pv = arc.append("preview", {"video": "vid", "slot": "slot3", "candidates": mids, "grid_sha256": h,
                                        "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                        "render_receipt_sha256": h, "order_verified": False})
        ok_pv = arc.append("preview", {"video": "vid", "slot": "slot4", "candidates": mids, "grid_sha256": h,
                                       "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                       "render_receipt_sha256": h, "order_verified": True})
    r = tty(env, "select", "vid", "slot3", "--why", "x", typed="1")                    # terminal mode: refused, exit 1
    assert r.code == EXIT_FAIL and "verified cell order" in r.err and not events(env, "select"), r
    assert tty(env, "select", "vid", "slot4", "--why", "x", typed="1").code == EXIT_OK        # a verified preview is fine
    # log mode: the same refusal
    env2, f2, arc2, mids2, _p2 = log_setup(tmp_path)
    with arc2.lock():
        bp = arc2.append("preview", {"video": "vid", "slot": "slot3", "candidates": mids2, "grid_sha256": h,
                                     "camera_sha256": h, "display_offsets": {}, "export_receipts": [h],
                                     "render_receipt_sha256": h, "order_verified": False})
    row, at = select_row(bp, 1, slot="slot3")
    f2.write_text(row + "\n", encoding="utf-8")
    r = env2.run("select", "vid", "slot3", "--why", "x", "--quote", row, "--quote-at", at)
    assert r.code == EXIT_FAIL and "verified cell order" in r.err and not events(env2, "select"), r
    # a select on it that arrives some other way is inert and AR33 FAILs
    forge(env2, "select", {"video": "vid", "slot": "slot3", "preview": bp["event_id"], "chosen": mids2[0], "rejected": [],
                           "confirmation": {"schema": "human-confirmation/1", "mode": "log", "quote": row, "quote_at": at}})
    assert gate(verify_doc(env2)[1], "AR33")["status"] == "FAIL"


def test_a6_05_recheck_compares_the_grid_hash_and_the_order(pv, tmp_path):
    env, mids, _pvev = pv
    arc = open_archive(env)
    grid, _cells, fp = _real_grid(tmp_path, "rc", 3, cids=mids)
    from render_qa import gates as rq_gates
    from motion_archive import ids
    detail = {"font": pvm.receipt_font(), "candidates": mids, "order_fingerprints": [b.hex() for b in fp], "order_frames": [pvm.fp_frames(5)] * 3}
    other, _oc, _of = _real_grid(tmp_path, "rc2", 3, content=[2, 1, 0], cids=mids)
    rp = Path(str(grid) + ".receipt.json")
    rq_gates.write(rp, rq_gates.make_result("t", "1", [rq_gates.make_gate("AR34", "x", "PASS", 3, None, None, detail)], {}))
    h = "a" * 64
    cr = _cell_receipts(grid, mids)
    with arc.lock():
        ev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot2", "candidates": mids, "grid_sha256": ids.sha256_file(grid),
                                    "camera_sha256": h, "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                    "export_receipts": cr, "render_receipt_sha256": ids.sha256_file(rp)})
    g = pvm.recheck(arc, ev["event_id"], grid)
    assert g["status"] == "PASS" and g["detail"]["order"]["status"] == "PASS"
    shutil.copyfile(rp, str(other) + ".receipt.json")                                         # the receipt travels with a copy
    g = pvm.recheck(arc, ev["event_id"], other)
    assert g["status"] == "FAIL" and any("sha256" in b for b in g["detail"]["bad"]), g         # a changed file: the hash
    assert any("does not show" in b for b in g["detail"]["bad"]), g                            # and the order, measured too
    # audit M1: a preview event that lists the same candidates in ANOTHER order reuses the real grid and receipt; the
    # receipt is consistent with itself, so only the comparison with the event can tell
    with arc.lock():
        perm = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot3", "candidates": [mids[1], mids[0], mids[2]],
                                      "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                      "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                      "export_receipts": [h, h, h], "render_receipt_sha256": ids.sha256_file(rp)})
    g = pvm.recheck(arc, perm["event_id"], grid)
    assert g["status"] == "FAIL" and any("another order" in b for b in g["detail"]["bad"]), g
    home = arc.cfg.archive_dir / ".pending" / "previews"                                       # where verify looks for the grid
    home.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(grid, home / f"preview_{ids.sha256_file(grid)[:16]}.mp4")
    shutil.copyfile(rp, str(home / f"preview_{ids.sha256_file(grid)[:16]}.mp4") + ".receipt.json")
    for k in (1, 2, 3):                                                                        # the cell receipts travel too
        shutil.copyfile(str(grid) + f".cell{k}.json", str(home / f"preview_{ids.sha256_file(grid)[:16]}.mp4") + f".cell{k}.json")
    code, doc = verify_doc(env)
    ar34 = gate(doc, "AR34")
    assert ar34["status"] == "FAIL" and ar34["detail"]["previews"][perm["event_id"][:12]] == "FAIL"
    assert ar34["detail"]["previews"][ev["event_id"][:12]] == "PASS"
    # another candidate instead of a permutation: also a FAIL
    with arc.lock():
        other_c = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot4", "candidates": [mids[0], mids[1], "m_" + "0" * 24],
                                         "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                         "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in [mids[0], mids[1], "m_" + "0" * 24]},
                                         "export_receipts": [h, h, h], "render_receipt_sha256": ids.sha256_file(rp)})
    assert pvm.recheck(arc, other_c["event_id"], grid)["status"] == "FAIL"
    # the export receipt of a cell must be the one of its candidate (the cell files travel next to the grid)
    (tmp_path / "cells").mkdir()
    cell_files = []
    for k, m in enumerate(mids, 1):
        cf = Path(str(grid) + f".cell{k}.json")
        cf.write_text(json.dumps({"inputs": {"candidate": m}}), encoding="utf-8")
        cell_files.append(cf)
    with arc.lock():
        ok_ev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot5", "candidates": mids,
                                       "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                       "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                       "export_receipts": [ids.sha256_file(c) for c in cell_files],
                                       "render_receipt_sha256": ids.sha256_file(rp)})
    assert pvm.recheck(arc, ok_ev["event_id"], grid)["status"] == "PASS"
    cell_files[0].write_text(json.dumps({"inputs": {"candidate": mids[1]}}), encoding="utf-8")            # cell 1 now claims candidate 2
    g = pvm.recheck(arc, ok_ev["event_id"], grid)
    assert g["status"] == "FAIL" and any("export receipt of cell 1" in b for b in g["detail"]["bad"]), g
    with arc.lock():                                       # the event hashed a cell receipt that names ANOTHER candidate
        swapped_ev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot6", "candidates": mids,
                                            "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                            "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                            "export_receipts": [ids.sha256_file(c) for c in cell_files],
                                            "render_receipt_sha256": ids.sha256_file(rp)})
    g = pvm.recheck(arc, swapped_ev["event_id"], grid)
    assert g["status"] == "FAIL" and any("belongs to another candidate" in b for b in g["detail"]["bad"]), g
    rp.unlink()
    g = pvm.recheck(arc, ok_ev["event_id"], grid)
    assert g["status"] in ("WARN", "FAIL")                                                    # no receipt: order not measured
    assert g["status"] != "PASS"


# ---------------------------------------------------------------- the choice point names what is chosen (audit round 1)

def test_a6_09_terminal_prompt_names_the_preview_and_the_grid_file(pv):
    env, mids, pvev = pv
    r = tty(env, *select_args(), typed="1")
    assert r.code == EXIT_OK, r
    assert pvev["event_id"][:8] in r.out and "preview_" + "a" * 16 + ".mp4" in r.out
    assert all(m in r.out for m in mids)                                       # the numbered list is shown before the prompt
    prompt = [ln for ln in r.out.splitlines() if "Type the number" in ln][0]
    assert pvev["event_id"][:8] in prompt and "preview_" + "a" * 16 + ".mp4" in prompt


def test_a6_09_several_effective_previews_need_an_explicit_choice_in_terminal_mode(pv):
    env, mids, p1 = pv
    arc = open_archive(env)
    p2 = add_preview(arc, [mids[2], mids[0], mids[1]], "b")
    r = tty(env, *select_args(), typed="1")
    assert r.code == EXIT_USAGE and "--preview" in r.err and p1["event_id"][:8] in r.err and p2["event_id"][:8] in r.err
    assert not events(env, "select")
    r = tty(env, *select_args("--preview", p2["event_id"]), typed="1")
    assert r.code == EXIT_OK and events(env, "select")[0]["preview"] == p2["event_id"]
    assert events(env, "select")[0]["chosen"] == mids[2]


def test_a6_09_a_second_select_for_the_same_slot_is_refused_and_a_forged_one_fails_ar33(pv):
    env, mids, pvev = pv
    assert tty(env, *select_args(), typed="1").code == EXIT_OK
    r = tty(env, *select_args(), typed="2")
    assert r.code == EXIT_USAGE and "already has an effective select" in r.err
    assert len(events(env, "select")) == 1
    # a second select that arrives some other way (a merge): the binding is refused and AR33 FAILs
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[1], "rejected": [],
                          "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "2"}})
    from motion_archive import exportcmd
    f = open_archive(env).fold()
    assert exportcmd._check_binding(f, f.entries[mids[0]], "vid", "slot1") is None
    code, doc = verify_doc(env)
    assert code == 1 and gate(doc, "AR33")["status"] == "FAIL"


def test_a6_ar33_a_hand_written_terminal_decision_is_a_warning_never_a_pass(pv):
    env, mids, pvev = pv
    forge(env, "select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[2], "rejected": [],
                          "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "3"}})
    code, doc = verify_doc(env)
    g = gate(doc, "AR33")
    assert g["status"] == "WARN" and g["detail"]["terminal_issuance_not_verifiable"] == 1 and code == 0


class _Say:
    def say(self, *_a, **_k):
        pass


def test_a6_select_and_its_notes_are_one_file_replace(pv, monkeypatch):
    env, mids, pvev = pv
    from motion_archive import archive as am
    seen = []
    real = am.crash_point
    monkeypatch.setattr(am, "crash_point", lambda name: (seen.append(name), real(name))[1])
    arc = open_archive(env)
    wf.record_select(arc, "vid", "slot1", preview_ref=None, number=None, why="best", reject_reason="other", note=None,
                     quote=None, quote_at=None, stdin=FakeTTY("2\n"), stdout=FakeTTY(), out=_Say())
    assert seen.count("before_replace") == 1 and seen.count("after_replace") == 1          # one replace for 4 events
    assert len(events(env, "select")) == 1 and len(events(env, "suitability")) == 3


def test_a6_select_crash_before_the_replace_leaves_neither_the_select_nor_its_notes(pv, monkeypatch):
    env, mids, pvev = pv
    from motion_archive import archive as am
    real = am.crash_point

    def boom(name):
        if name == "before_replace":
            raise RuntimeError("simulated crash")
        real(name)
    monkeypatch.setattr(am, "crash_point", boom)
    arc = open_archive(env)
    with pytest.raises(RuntimeError):
        wf.record_select(arc, "vid", "slot1", preview_ref=None, number=None, why="best", reject_reason="other", note=None,
                         quote=None, quote_at=None, stdin=FakeTTY("2\n"), stdout=FakeTTY(), out=_Say())
    assert not events(env, "select") and not events(env, "suitability")


def test_a6_log_row_naming_a_candidate_outside_the_list_is_refused(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path, n=3)
    row, at = select_row(pvev, 9)
    f.write_text(row + "\n", encoding="utf-8")
    assert env.run(*row_args(row, at)).code == EXIT_FAIL
    row0, at0 = select_row(pvev, 0)
    f.write_text(row0 + "\n", encoding="utf-8")
    assert env.run(*row_args(row0, at0)).code == EXIT_FAIL
    assert not events(env, "select")


# ---------------------------------------------------------------- the cloud and other markers cannot confirm

@pytest.mark.parametrize("var", ["CI", "CLAUDE_CODE_REMOTE", "GITHUB_ACTIONS", "CLOUD", "MOTION_ARCHIVE_CONFIRM", "TERM_PROGRAM"])
def test_a6_no_environment_marker_turns_a_call_into_a_confirmation(pv, monkeypatch, var):
    from io import StringIO
    env, mids, _ = pv
    monkeypatch.setenv(var, "1")
    monkeypatch.setenv("MOTION_ARCHIVE_TEST_HOOKS", "0")                 # the hook is off: a StringIO is no terminal
    assert env.run(*select_args(), stdin=StringIO("1\n"), stdout=StringIO()).code == EXIT_USAGE
    assert env.run("choose", "vid", "slot1", "stop", stdin=StringIO("0\n"), stdout=StringIO()).code == EXIT_USAGE
    assert not events(env, "select") and not events(env, "choice")


def test_a6_test_hook_is_ignored_outside_pytest():
    code = ("import sys, io\nfrom motion_archive import human\n"
            "class T(io.StringIO):\n    def isatty(self): return True\n"
            "try:\n    human.terminal_confirmation('1', stdin=T(), stdout=T())\n    print('ACCEPTED')\n"
            "except human.ConfirmationRefused:\n    print('REFUSED')\n")
    e = dict(os.environ, MOTION_ARCHIVE_TEST_HOOKS="1")
    pre = "import sys; sys.path[:0] = [" + repr(str(SRC.parent)) + "]" + chr(10)
    p = subprocess.run([sys.executable, "-I", "-c", pre + code], capture_output=True, text=True, env=e, timeout=60)
    assert p.stdout.strip() == "REFUSED", p


def test_a6_candidates_command_writes_only_a_candidates_event(pv):
    env, mids, _ = pv
    before = {k: len(events(env, k)) for k in ("select", "choice", "preview", "suitability", "generate")}
    assert env.run("candidates", "vid", "slot1").code == 0
    after = {k: len(events(env, k)) for k in before}
    assert after == before and len(events(env, "candidates")) == 1


def test_a6_writer_refuses_a_terminal_confirmation_nobody_issued(pv):
    """Code that builds the confirmation dict by hand (no terminal involved) cannot make the writer accept it."""
    env, mids, pvev = pv
    arc = open_archive(env)
    hand_made = {"schema": human.CONF_SCHEMA, "mode": "terminal", "typed": "1"}
    with arc.lock():
        with pytest.raises(human.ConfirmationRefused):
            arc.append("select", {"video": "vid", "slot": "slot1", "preview": pvev["event_id"], "chosen": mids[0],
                                  "rejected": [], "confirmation": hand_made})
    assert not events(env, "select")


def test_a6_log_row_naming_another_grid_than_the_preview_is_refused(tmp_path):
    env, f, arc, mids, pvev = log_setup(tmp_path)
    row, at = select_row(pvev, 2)
    bad_row = row.replace("grid " + pvev["grid_sha256"][:8], "grid 00000000")
    f.write_text(bad_row + chr(10), encoding="utf-8")
    r = env.run(*row_args(bad_row, at))
    assert r.code == EXIT_FAIL and "grid" in r.err, r
    assert not events(env, "select")


def test_a6_verify_lists_ar34_warn_when_the_grid_is_not_here_and_pass_or_fail_when_it_is(pv, tmp_path):
    from render_qa import gates as rq_gates
    from motion_archive import ids
    env, mids, _pvev = pv
    code, doc = verify_doc(env)
    g = gate(doc, "AR34")                                                  # the fixture's grid never existed on disk
    assert g["status"] == "WARN" and code == 0 and "ABSENT" in json.dumps(g["detail"]["previews"])
    arc = open_archive(env)
    grid, _c, fp = _real_grid(tmp_path, "vg", 3, cids=mids)
    detail = {"font": pvm.receipt_font(), "candidates": mids, "order_fingerprints": [b.hex() for b in fp], "order_frames": [pvm.fp_frames(5)] * 3}
    out_dir = arc.cfg.archive_dir / ".pending" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    placed = out_dir / ("preview_" + ids.sha256_file(grid)[:16] + ".mp4")
    shutil.copyfile(grid, placed)
    rp = Path(str(placed) + ".receipt.json")
    rq_gates.write(rp, rq_gates.make_result("t", "1", [rq_gates.make_gate("AR34", "x", "PASS", 3, None, None, detail)], {}))
    h = "a" * 64
    with arc.lock():
        arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot9", "candidates": mids, "grid_sha256": ids.sha256_file(grid),
                               "camera_sha256": h, "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                               "export_receipts": _cell_receipts(placed, mids), "render_receipt_sha256": ids.sha256_file(rp)})
    code, doc = verify_doc(env)
    stat = gate(doc, "AR34")["detail"]["previews"]
    assert sorted(stat.values()) == ["ABSENT", "PASS"], stat                # the old fixture preview is still not here
    other, _oc, _of = _real_grid(tmp_path, "vg2", 3, content=[2, 1, 0], cids=mids)
    shutil.copyfile(other, placed)                                          # the grid file is replaced by a reordered one
    code, doc = verify_doc(env)
    assert gate(doc, "AR34")["status"] == "FAIL" and code == 1


# ---------------------------------------------------------------- round 2: the order checks and the output line

def _installed_preview(env, mids, tmp_path, name, slot, *, verified):
    """A preview event whose real grid and receipt sit where ``verify`` looks for them."""
    from render_qa import gates as rq_gates
    from motion_archive import ids
    arc = open_archive(env)
    grid, _cells, fp = _real_grid(tmp_path, name, 3, cids=mids)
    detail = {"font": pvm.receipt_font(), "candidates": mids, "order_fingerprints": [b.hex() for b in fp], "order_frames": [pvm.fp_frames(5)] * 3}
    rp = Path(str(grid) + ".receipt.json")
    rq_gates.write(rp, rq_gates.make_result("t", "1", [rq_gates.make_gate("AR34", "x", "PASS", 3, None, None, detail)], {}))
    h = "a" * 64
    fields = {"video": "vid", "slot": slot, "candidates": mids, "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
              "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids}, "export_receipts": _cell_receipts(grid, mids),
              "render_receipt_sha256": ids.sha256_file(rp)}
    if verified is not None:
        fields["order_verified"] = verified
    with arc.lock():
        ev = arc.append("preview", fields)
    home = arc.cfg.archive_dir / ".pending" / "previews"
    home.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(grid, home / f"preview_{ids.sha256_file(grid)[:16]}.mp4")
    shutil.copyfile(rp, str(home / f"preview_{ids.sha256_file(grid)[:16]}.mp4") + ".receipt.json")
    for k in (1, 2, 3):                                                              # the cell receipts sit next to the grid
        shutil.copyfile(str(grid) + f".cell{k}.json", str(home / f"preview_{ids.sha256_file(grid)[:16]}.mp4") + f".cell{k}.json")
    return ev


def test_a6_verify_marks_a_preview_recorded_without_a_verified_order_as_notm(pv, tmp_path):
    """Audit C14: a grid that measures PASS today still does not make a preview selectable that was recorded as unverified."""
    env, mids, _p = pv
    good = _installed_preview(env, mids, tmp_path, "c14a", "slot2", verified=True)
    code, doc = verify_doc(env)
    assert gate(doc, "AR34")["detail"]["previews"][good["event_id"][:12]] == "PASS"
    bad = _installed_preview(env, mids, tmp_path, "c14b", "slot3", verified=False)
    code, doc = verify_doc(env)
    g = gate(doc, "AR34")
    assert g["detail"]["previews"][bad["event_id"][:12]] == "NOTM" and g["status"] == "NOTM", g


def test_a_preview_without_the_order_verified_key_counts_as_unverified(pv, tmp_path):
    env, mids, _p = pv
    old = _installed_preview(env, mids, tmp_path, "nokey", "slot2", verified=None)
    assert "order_verified" not in old
    r = tty(env, "select", "vid", "slot2", "--why", "x", typed="1")
    assert r.code == EXIT_FAIL and "verified cell order" in r.err and not events(env, "select"), r
    forge(env, "select", {"video": "vid", "slot": "slot2", "preview": old["event_id"], "chosen": mids[0], "rejected": [],
                          "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "1"}})
    f = open_archive(env).fold()
    assert not f.effective_events("select")
    assert gate(verify_doc(env)[1], "AR33")["status"] == "FAIL"
    code, doc = verify_doc(env)
    assert gate(doc, "AR34")["detail"]["previews"][old["event_id"][:12]] == "NOTM"


def test_a6_order_ratio_candidates_only_a_little_nearer_than_the_next_one_are_not_measured():
    """Audit C10: an own distance of 2 against a nearest other of 3 is NOT an order that was measured."""
    import numpy as np
    cols, rows = pvm.layout_for(2)
    w, h = 96, 100
    img = np.zeros((rows * h, cols * w), np.uint8)
    img[0:h, 0:w] = 102                                    # cell 1 shows 102: 2 from its own 100, 3 from the other 105
    r_, c_ = divmod(1, cols)
    img[r_ * h:(r_ + 1) * h, c_ * w:(c_ + 1) * w] = 105     # cell 2 shows its own picture exactly
    fps = [pvm.fingerprint(np.full((h, w), v, np.uint8)) * pvm.FP_SAMPLES for v in (100, 105)]
    res = pvm.measure_order({k: img for k in range(pvm.FP_SAMPLES)}, 2, (w, h), fps, [list(range(pvm.FP_SAMPLES))] * 2)
    assert [c["status"] for c in res["cells"]] == ["NOTM", "PASS"], res
    assert res["status"] == "WARN"


def test_a6_few_candidates_line_is_printed_and_nothing_is_generated(env, monkeypatch):
    """Audit A13 (without Blender): the preview step is stubbed; the line that tells the person is checked."""
    from motion_archive import workflow_cli as wcli
    assert env.add(0).code == 0
    monkeypatch.setattr(wcli, "_run_preview", lambda *a, **k: 0)
    r = env.run("slot", "vid", "slot1")
    assert "few candidates (1 of 3)" in r.out and "generate N" in r.out, r
    assert not events(env, "generate")


# ---------------------------------------------------------------- the drawn labels name their font

def test_a6_font_every_drawtext_names_a_font_file(tmp_path, monkeypatch):
    """drawtext without fontfile= scans every system font in each ffmpeg process (seconds per call): never allowed."""
    seen = []
    real = subprocess.run

    def spy(args, *a, **k):
        seen.append(list(args) if isinstance(args, (list, tuple)) else [str(args)])
        return real(args, *a, **k)

    monkeypatch.setattr(pvm.subprocess, "run", spy)
    pvm._TEMPLATES.clear()
    _real_grid(tmp_path, "fontarg", 2)
    pvm.digit_template(1, (480, 270), shutil.which("ffmpeg"))
    pvm.id_template("m_0123456789a", (480, 270), shutil.which("ffmpeg"))
    flt = [a for argv in seen for a in argv if "drawtext=" in a]
    assert len(flt) >= 3 and all(a.count("drawtext=") == a.count("drawtext=fontfile='") for a in flt), flt
    assert all("\\:" in a.split("fontfile='")[1].split("'")[0] for a in flt if os.name == "nt")     # the drive colon is escaped


def test_a6_font_missing_is_a_clear_error_never_a_fontconfig_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv(pvm.FONT_ENV, str(tmp_path / "nope.ttf"))
    with pytest.raises(pvm.IOFailure) as e:
        pvm.font_info()
    assert "no font file" in str(e.value) and pvm.FONT_ENV in str(e.value)
    with pytest.raises(pvm.IOFailure):
        pvm.build_grid(tmp_path, [pvm.Cell("m_" + "0" * 24, 1, "c1", 5, "PASS")], pvm.Fps.parse("30/1"), (480, 270), tmp_path / "g.mp4", "ffmpeg")
    with pytest.raises(pvm.IOFailure):
        pvm.digit_template(1, (480, 270), "ffmpeg")


def test_a6_font_info_records_the_sha256_of_the_chosen_file(tmp_path, monkeypatch):
    f = tmp_path / "x.ttf"
    f.write_bytes(b"not a real font, only bytes")
    monkeypatch.setenv(pvm.FONT_ENV, str(f))
    info = pvm.font_info()
    from motion_archive import ids
    assert info["sha256"] == ids.sha256_file(f) and info["file"] == "x.ttf"


def test_a6_font_a_changed_font_makes_recheck_say_so(pv, tmp_path, monkeypatch):
    env, mids, _pvev = pv
    arc = open_archive(env)
    grid, _cells, fp = _real_grid(tmp_path, "fc", 3, cids=mids)
    from render_qa import gates as rq_gates
    from motion_archive import ids
    detail = {"font": {"file": "other.ttf", "sha256": "0" * 64}, "candidates": mids,
              "order_fingerprints": [b.hex() for b in fp], "order_frames": [pvm.fp_frames(5)] * 3}
    rp = Path(str(grid) + ".receipt.json")
    rq_gates.write(rp, rq_gates.make_result("t", "1", [rq_gates.make_gate("AR34", "x", "PASS", 3, None, None, detail)], {}))
    cr = _cell_receipts(grid, mids)
    h = "a" * 64
    with arc.lock():
        ev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot2", "candidates": mids,
                                    "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                    "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                    "export_receipts": cr, "render_receipt_sha256": ids.sha256_file(rp)})
    g = pvm.recheck(arc, ev["event_id"], grid)
    assert g["status"] == "WARN" and "another font" in g["detail"]["font"], g


def test_a6_fingerprint_a_cell_too_small_is_not_measured_and_never_divides_by_zero():
    """A cell with fewer pixels than fingerprint blocks used to divide by a zero block size (numpy warned and went on):
    that is now a refusal to fingerprint, and the order is reported as not measured (WARN here, NOTM in AR34), never PASS."""
    import warnings
    import numpy as np
    cols, rows = pvm.layout_for(2)
    w, h = 48, 30                                                  # 9 rows in the fingerprint band, 12 are needed
    assert not pvm.fingerprintable((w, h)) and pvm.fingerprintable((96, 100))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                             # a RuntimeWarning (divide by zero) would fail the test
        with pytest.raises(ValueError):
            pvm.fingerprint(np.zeros((h, w), np.uint8))
        img = np.zeros((rows * h, cols * w), np.uint8)
        res = pvm.measure_order({0: img}, 2, (w, h), [b"x", b"y"], [[0], [0]])
    assert res["status"] == "WARN" and res["cells"] == [] and "too small" in res["message"], res
    st, _why = pvm.combine_order(False, res["status"], None)
    assert st == "NOTM"                                            # nobody verified the order: never a pass


def test_a6_09_non_tty_select_is_refused_before_any_preview_or_grid_work(pv, monkeypatch):
    """The refusal of a non-interactive select is the first thing that runs: nothing is looked up, measured or rendered."""
    env, mids, _ = pv
    from io import StringIO
    from motion_archive import workflow as wf

    def boom(*a, **k):
        raise AssertionError("work was done before the non-interactive refusal")

    for name in ("_pick_preview_terminal", "_require_verified", "_require_grid_matches"):
        monkeypatch.setattr(wf, name, boom)
    monkeypatch.setattr(pvm, "grid_status_for_choice", boom)
    r = env.run(*select_args(), stdin=StringIO("2\n"), stdout=StringIO())
    assert r.code == EXIT_USAGE, r
    assert not events(env, "select")


# ---------------------------------------------------------------- round 4 (Opus R1, 4 Dec): font receipts, unmeasurable grids

def _recheck_receipt_env(pv, tmp_path, name, *, detail_extra, receipt_candidates=None):
    """A real grid with a hand-made receipt: ``(arc, event, grid)``. ``detail_extra`` is merged into the receipt detail."""
    env, mids, _pvev = pv
    arc = open_archive(env)
    grid, _cells, fp = _real_grid(tmp_path, name, 3, cids=mids)
    from render_qa import gates as rq_gates
    from motion_archive import ids
    detail = {"candidates": receipt_candidates or mids, "order_fingerprints": [b.hex() for b in fp],
              "order_frames": [pvm.fp_frames(5)] * 3, **detail_extra}
    rp = Path(str(grid) + ".receipt.json")
    rq_gates.write(rp, rq_gates.make_result("t", "1", [rq_gates.make_gate("AR34", "x", "PASS", 3, None, None, detail)], {}))
    cr = _cell_receipts(grid, mids)
    h = "a" * 64
    with arc.lock():
        ev = arc.append("preview", {"order_verified": True, "video": "vid", "slot": "slot2", "candidates": mids,
                                    "grid_sha256": ids.sha256_file(grid), "camera_sha256": h,
                                    "display_offsets": {m: {"x": "0.0", "y": "0.0"} for m in mids},
                                    "export_receipts": cr, "render_receipt_sha256": ids.sha256_file(rp)})
    return arc, ev, grid


def test_a6_font_an_old_receipt_without_a_font_entry_rechecks_as_warn(pv, tmp_path):
    arc, ev, grid = _recheck_receipt_env(pv, tmp_path, "oldrc", detail_extra={})         # no "font" key: a receipt of an older build
    g = pvm.recheck(arc, ev["event_id"], grid)
    assert g["status"] == "WARN" and "does not name the font" in g["detail"]["font"], g
    assert g["detail"]["bad"] == []                                                      # a warning, not a failure


def test_a6_font_a_missing_font_does_not_hide_a_real_fail(pv, tmp_path, monkeypatch):
    """With no font on this machine the receipt checks that do not need a font must still run: a receipt that lists
    other candidates stays a FAIL (it used to be reported as NOTM because the font lookup raised first)."""
    env, mids, _pvev = pv
    arc, ev, grid = _recheck_receipt_env(pv, tmp_path, "nofont", detail_extra={"font": {"file": "x.ttf", "sha256": "0" * 64}},
                                         receipt_candidates=[mids[1], mids[0], mids[2]])
    monkeypatch.setenv(pvm.FONT_ENV, str(tmp_path / "no-such-font.ttf"))
    g = pvm.recheck(arc, ev["event_id"], grid)
    assert g["status"] == "FAIL" and any("another order" in b for b in g["detail"]["bad"]), g
    assert "no font file" in g["detail"].get("font", ""), g


def test_a6_grid_status_for_choice_is_notm_when_the_measurement_raises(pv, monkeypatch, real_grid_checks):
    """A measurement that cannot run is never a pass: select refuses (exit 1, nothing written)."""
    env, mids, pvev = pv

    def boom(*a, **k):
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(pvm, "recheck", boom)
    st, why = pvm.grid_status_for_choice(open_archive(env), pvev["event_id"])
    assert st == "NOTM" and "RuntimeError" in why, (st, why)
    before = len(env.lines())
    r = tty(env, *select_args(), typed="1")
    assert r.code == EXIT_FAIL and "NOTM" in r.err and len(env.lines()) == before, r


def test_a6_r2_n_b_a_failed_copy_into_the_pending_folder_leaves_no_partial_file(pv, tmp_path, monkeypatch):
    """Audit R2 n-B: ``--out`` copies the grid into ``.pending/previews``; a copy that fails must clean up its own partial."""
    env, _mids, _pvev = pv
    arc = open_archive(env)
    src = tmp_path / "elsewhere" / "preview_0123456789abcdef.mp4"
    src.parent.mkdir()
    src.write_bytes(b"x" * 100)
    Path(str(src) + ".receipt.json").write_text("{}", encoding="utf-8")
    real = shutil.copyfile
    calls = []

    def half(a, b, **k):
        calls.append(b)
        Path(b).write_bytes(b"x" * 10)                              # a partial file is on disk when the copy dies
        raise OSError("disk full")

    def partials():
        return [p for p in pvm.pending_home(arc).glob("*") if p.name.endswith(".partial")]

    monkeypatch.setattr(pvm.shutil, "copyfile", half)
    with pytest.raises(OSError):
        pvm._keep_where_it_is_looked_for(arc, src)
    monkeypatch.setattr(pvm.shutil, "copyfile", real)
    assert calls and not partials()

    def locked(a, b, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(pvm, "replace_with_retry", locked)
    with pytest.raises(PermissionError):
        pvm._keep_where_it_is_looked_for(arc, src)
    assert not partials()
