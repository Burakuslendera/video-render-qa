"""Hand-written mutants for the A6 code (not collected by pytest).

Usage: ``python -I tests/mutants_a6.py [id ...]``. Each mutant edits the source text, runs the named tests (stopping at
the first failure) and restores the file. KILLED = the tests failed (pytest exit 1), SURVIVED = they passed, ERROR = the
pattern was not found or pytest could not run (never counted as a kill). A baseline run of every test set comes first:
a mutant is only judged against tests that pass without it. Blender, ``RENDER_QA_BLENDER`` and ``MJBX_BLENDER_BIN`` are
needed for the slow ones (marked). Run it only when nothing else uses the working tree."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "motion_archive"
BL = ROOT.parents[1] / "modules" / "mjbx" / "blender" / "mjbx_blender"

W = "tests/test_a6_workflow.py"
B = "tests/test_a6_preview_blender.py"
A4 = "tests/test_a4_export_blender.py"
H = "tests/test_human.py"
R = "tests/test_a6_rows.py"


def w(*names):
    return [f"{W}::{n}" for n in names]


def b(*names):
    return [f"{B}::{n}" for n in names]


def r(*names):
    return [f"{R}::{n}" for n in names]


AUTO = '''    _print_candidates(res, out)
    class _T(__import__("io").StringIO):                      # MUTANT: the command picks candidate 1 on its own
        def isatty(self):
            return True
    from . import human as _h
    with arc.lock():
        _pv = arc.append("preview", {"video": args.video, "slot": args.slot, "candidates": res.ids, "grid_sha256": "a" * 64,
                                     "camera_sha256": "a" * 64, "display_offsets": {}, "export_receipts": ["a" * 64],
                                     "render_receipt_sha256": "a" * 64})
        arc.append("select", {"video": args.video, "slot": args.slot, "preview": _pv["event_id"], "chosen": res.ids[0],
                              "rejected": [], "confirmation": _h.terminal_confirmation("1", stdin=_T(), stdout=_T())})
    out.say(wf.CHOICE_POINT)
    return EXIT_OK


def _run_preview'''

PAD = '''    rows = [r for _k, r in pool[:n]]
    if len(rows) < n:                                            # MUTANT: pad the list with what was hidden
        for _id in excluded[: n - len(rows)]:
            rows.append(Row(0, _id, "-", "-", "P0 W0 F0", 0, [], False, False, 0, True, False))'''

MUTANTS = [
    # id, file, old, new, tests, what it breaks, slow?
    ("B01", "workflow_cli.py", "    _print_candidates(res, out)\n    out.say(wf.CHOICE_POINT)\n    return EXIT_OK\n\n\ndef _run_preview", AUTO,
     w("test_a6_candidates_command_writes_only_a_candidates_event"), "auto-select: a listing command also writes a select", False),
    ("B02", "workflow.py", "    rows = [r for _k, r in pool[:n]]", PAD,
     w("test_a6_07_rejected_candidate_is_not_listed_again_unless_asked"), "padding: the list is filled with hidden candidates", False),
    ("B03", "human.py", "def _interactive(stdin, stdout) -> bool:\n", "def _interactive(stdin, stdout) -> bool:\n    return True\n",
     w("test_a6_09_non_tty_is_refused_in_process_and_writes_nothing",
       "test_a6_09_non_tty_is_refused_in_a_real_subprocess_even_with_the_test_hook"), "non-TTY accepted as a terminal", False),
    ("B04", "human.py", '    text = log_text.replace("\\r\\n", "\\n").replace("\\r", "\\n")\n    if not quote or not quote_at:',
     '    return True, "found"\n    text = log_text.replace("\\r\\n", "\\n").replace("\\r", "\\n")\n    if not quote or not quote_at:',
     [f"{H}::test_a1_25_log_writer_refuses_a_quote_that_is_not_in_the_file", f"{H}::test_verify_quote_rules"],
     "quote not verified against the decisions file (older rule: choose, retract)", False),
    ("B05", "preview.py", 'return _g("AR34", "NOTM", None, None, {"message": "the grid file is not on this machine"})',
     'return _g("AR34", "PASS", None, None, {"message": "the grid file is not on this machine"})',
     w("test_a6_preview_recheck_is_notm_when_the_grid_is_not_on_this_machine"), "NOTM becomes PASS (recheck without the grid)", False),
    ("B06", "preview.py", 'gates.append(_g("AR34", "NOTM", None, None, {"message": "no cell was rendered"}))',
     'gates.append(_g("AR34", "PASS", None, None, {"message": "no cell was rendered"}))',
     b("test_a6_nothing_shown_is_not_a_pass"), "NOTM becomes PASS (nothing was rendered)", False),
    ("B07", "preview.py", "if inherited or lock_dir is None\n", "if inherited\n",
     b("test_a6_03_one_candidate_is_a_valid_grid_and_no_lock_is_taken_unless_configured"), "the GPU lock is always taken (opt-in broken)", True),
    ("B08", "human.py", "def _interactive(stdin, stdout) -> bool:\n",
     'def _interactive(stdin, stdout) -> bool:\n    if os.environ.get("CLAUDE_CODE_REMOTE") or os.environ.get("CI"):\n        return True\n',
     w("test_a6_no_environment_marker_turns_a_call_into_a_confirmation"), "a cloud / CI environment can confirm", False),
    ("B09", "exportcmd.py", '"foot_flags_assigned": {p["label"]: p["foot_flags_named"] for p in preps}}',
     '"foot_flags_assigned": {p["label"]: p["foot_flags_named"] for p in preps},\n                       "human-choice": {"schema": "human-choice/1", "chosen": True}}',
     b("test_a6_choice_after_the_grid_binds_the_export_and_the_mark_never_enters_the_output"), "the mark is left in the delivered receipt", True),
    ("B10", "human.py", '            "motion": chosen}', '            "motion": chosen, "quote": conf.get("quote")}',
     w("test_a6_mark_has_no_personal_data_and_can_be_stripped"), "the mark carries the person's quote", False),
    ("B11", "catalog.py", "    def _conf_problems(e: dict, expected: str | None, preview: dict | None = None, root: dict | None = None) -> list[str]:\n",
     "    def _conf_problems(e: dict, expected: str | None, preview: dict | None = None, root: dict | None = None) -> list[str]:\n        return []\n",
     w("test_a6_08_unconfirmed_select_is_inert_ar33_fails_and_export_for_video_refuses",
       "test_a6_12_unconfirmed_generate_request_is_no_request"), "an unconfirmed decision is effective", False),
    ("B12", "workflow.py", 'if not re.fullmatch(r"[0-9]{1,3}", t) or not 1 <= int(t) <= n:', 'if not re.fullmatch(r"[0-9]{1,3}", t):',
     w("test_a6_09_a_typed_number_that_is_not_a_candidate_is_refused"), "a typed number outside the list is accepted", False),
    ("B13", "workflow.py", "if not isinstance(n, int) or n < 1 or n > top:", "if not isinstance(n, int) or n < 1 or n > top + 5:",
     w("test_a6_candidates_limit_above_the_round_maximum_is_refused"), "limit above max_per_round accepted", False),
    ("B14", "workflow.py",
     '    if base["event"] == "candidates" and base["listed"] != []:\n        raise UsageError("a candidates listing that is not empty cannot be a basis; preview it first")\n',
     "", w("test_a6_16_a_full_candidates_listing_cannot_be_a_basis"),
     "full candidates listing accepted as a basis by the command (the fold still refuses it: expected survivor)", False),
    ("B15", "workflow.py", "        for r in rejected:\n            fields = {", "        for r in []:\n            fields = {",
     w("test_a6_11_select_writes_one_suitability_note_per_rejected_and_one_for_the_reason"), "no suitability note for rejected candidates", False),
    ("B16", "workflow.py", "        if st.id in rej and not include_rejected:", "        if False:",
     w("test_a6_07_rejected_candidate_is_not_listed_again_unless_asked"), "a rejected candidate is listed again", False),
    ("B17", "workflow.py", "    if not why.strip():", "    if False:",
     w("test_a6_why_is_required_and_english_ascii"), "the reason for the choice is optional", False),
    ("B18", "human.py", "    n = _ISSUED.get(k, 0)\n    if n <= 0:\n        return False\n", "    return True\n",
     [f"{H}::test_a1_23_invalid_decisions_are_refused_by_the_writer_and_inert_when_forged",
      f"{H}::test_a1_23_terminal_helper_refuses_non_interactive_calls", f"{H}::test_a1_28_no_command_or_code_path_selects_for_you",
      f"{W}::test_a6_writer_refuses_a_terminal_confirmation_nobody_issued"],
     "the writer accepts a terminal confirmation nobody produced", False),
    ("B19", "preview.py", '    if blender_runs == 0 or ffmpeg_builds == 0:\n        return "NOTM"\n',
     '    return "PASS"\n', w("test_a6_04_ar36_status_table"), "AR36 always PASS", False),
    ("B20", "preview.py", "    if camera_hash != profile_hash:\n        bad.append({\"problem\": \"camera hash differs from the profile\"})\n", "",
     w("test_a6_05_ar34_check_grid_passes_a_good_grid_and_fails_each_kind_of_mismatch"), "AR34 does not compare the camera hash", False),
    ("B21", "preview.py", 'return {"status": "NOTM", "bad": [], "message": f"the grid cannot be probed', 'return {"status": "PASS", "bad": [], "message": f"the grid cannot be probed',
     w("test_a6_05_ar34_check_grid_passes_a_good_grid_and_fails_each_kind_of_mismatch"), "AR34 passes a grid that cannot be probed", False),
    ("B22", "preview.py", "            elif reg.max() > 12:", "            elif False:",
     w("test_a6_05_ar34_check_grid_passes_a_good_grid_and_fails_each_kind_of_mismatch"), "AR34 does not look at the empty cell", False),
    ("B23", "workflow.py", "if n is None or not 1 <= n <= top:", "if n is None or n < 1:",
     w("test_a6_choose_validates_counts_and_the_typed_text"), "choose generate accepts more than max_per_round", False),
    ("B24", "human.py", 'if os.environ.get(HOOK_ENV) == "1" and "pytest" in sys.modules and _isatty(stdin)',
     'if os.environ.get(HOOK_ENV) == "1" and _isatty(stdin)',
     w("test_a6_test_hook_is_ignored_outside_pytest", "test_a6_09_non_tty_is_refused_in_a_real_subprocess_even_with_the_test_hook"),
     "the test hook works outside pytest (an agent could set it)", False),
    ("B25", "preview.py", "                    res.blender_runs += 1\n",
     '                    res.blender_runs += 1\n                    blender_run.run_blender(["--version"], blender=exe, timeout=60, lock=lk, check_version=False)\n',
     b("test_a6_04_one_blender_process_one_lock_one_ffmpeg_build_ar36_pass"),
     "a second Blender process per preview that AR36 itself does not see (only the independent counter does)", True),
    ("B26", "preview.py", "            c.number = k                                               # the number drawn is the position in the list\n",
     "            c.number = 1\n", b("test_a6_04_five_cells_sit_in_a_3x2_grid_with_the_empty_cell_black"),
     "numbers drawn into every cell forced to 1 (the digit measurement of AR34 must see it)", True),
    # ---- round 1 (audit): decisions-file rows, honest AR33/AR34, one select per slot, atomic write
    ("B27", "human.py", '    elif str(row["n"]) != expected:', "    elif False:",
     w("test_a6_log_attack_2_a_row_that_names_another_number_cannot_select_this_one"), "the number of the row is not compared (equivalent since round 3: the motion named in the row is checked against the candidate at that number, and the expected number is derived from the chosen candidate)", False),
    ("B28", "human.py", '    if not str(event.get("preview", "")).startswith(row["pv"]):', "    if False:",
     w("test_a6_log_attack_4_a_row_for_the_watched_preview_cannot_pick_from_a_reordered_one") + r("test_a_row_for_one_preview_cannot_select_on_another_preview_of_the_same_grid"), "the preview of the row is not compared", False),
    ("B29", "human.py", '        if not str(preview.get("grid_sha256", "")).startswith(row["grid"]):', "        if False:",
     w("test_a6_log_row_naming_another_grid_than_the_preview_is_refused"), "the grid hash of the row is not compared", False),
    ("B30", "human.py", "            if at < pt - _dt.timedelta(hours=_AT_SLACK_HOURS):", "            if False:",
     w("test_a6_log_attack_3_a_row_older_than_the_preview_is_refused"), "a row older than the preview is accepted", False),
    ("B31", "human.py", "    if q in (ln.strip() for ln in text.split(LF)):", "    if q in text:",
     w("test_a6_log_attack_1_a_fragment_of_the_owners_sentence_confirms_nothing"), "a part of a line is accepted as the row", False),
    ("B32", "verify.py", '"WARN", terminal, "== 0 terminal decisions", detail)', '"PASS", terminal, "== 0 terminal decisions", detail)',
     w("test_a6_ar33_a_hand_written_terminal_decision_is_a_warning_never_a_pass"), "AR33 passes a terminal decision it cannot verify", False),
    ("B33", "workflow.py", '    _select_conflict(f, video, slot)\n    if arc.cfg.human_mode == "terminal":', '    if arc.cfg.human_mode == "terminal":',
     w("test_a6_09_a_second_select_for_the_same_slot_is_refused_and_a_forged_one_fails_ar33"), "a second select for the slot is written", False),
    ("B34", "verify.py", "        if len(evs) > 1:", "        if False:",
     w("test_a6_09_a_second_select_for_the_same_slot_is_refused_and_a_forged_one_fails_ar33"), "AR33 does not see two selects for one slot", False),
    ("B35", "exportcmd.py", '(e["video"], e["slot"]) == (video, slot)) > 1:', '(e["video"], e["slot"]) == (video, slot)) > 99:',
     w("test_a6_09_a_second_select_for_the_same_slot_is_refused_and_a_forged_one_fails_ar33"), "the AR39 binding ignores a conflict", False),
    ("B36", "preview.py", '        elif near <= own:\n            st = "FAIL"', '        elif False:\n            st = "FAIL"',
     w("test_a6_05_ar34_measures_the_cell_order", "test_a6_05_real_grid_order_and_numbers_are_measured",
       "test_a6_05_a_close_cell_that_belongs_to_another_candidate_fails_even_when_it_is_near"), "a cell nearer to another candidate is accepted", False),
    ("B37", "archive.py", "        if len(parts) != 1:\n            return [self.commit(e) for e in evs]", "        if True:\n            return [self.commit(e) for e in evs]",
     w("test_a6_select_and_its_notes_are_one_file_replace"), "the select and its notes are written one by one", False),
    ("B38", "workflow.py", "f\"{pv['event_id'][:8]} (grid {_grid_name(pv)}) (1-{n}): \"", "f\"(grid {_grid_name(pv)}) (1-{n}): \"",
     w("test_a6_09_terminal_prompt_names_the_preview_and_the_grid_file"), "the prompt does not name the preview", False),
    ("B39", "workflow.py", "        if len(eff) > 1:\n            names", "        if False:\n            names",
     w("test_a6_09_several_effective_previews_need_an_explicit_choice_in_terminal_mode"), "the newest preview is taken silently", False),
    ("B40", "verify.py", "        g34 = _preview.ar34_for_verify(arc, f, quick)", "        g34 = None",
     w("test_a6_verify_lists_ar34_warn_when_the_grid_is_not_here_and_pass_or_fail_when_it_is"), "verify does not list AR34", False),
    ("B41", "preview.py", "    if digits:\n        digit = measure_digits", "    if False:\n        digit = measure_digits",
     w("test_a6_05_real_grid_order_and_numbers_are_measured"), "the drawn numbers are not measured", False),
    ("B42", "preview.py", "        if res.dropped:\n            res.exit_code = EXIT_FAIL", "        if False:\n            res.exit_code = EXIT_FAIL",
     b("test_a6_failed_candidates_are_reported_never_padded_and_marked_red_on_request"), "candidates dropped but exit 0 (equivalent: a dropped candidate always leaves a non-PASS gate in the document, so the exit code is 1 anyway)", True),
    ("B43", "workflow_cli.py", '        out.say(f"few candidates ({len(res.rows)} of {low}); you may generate more', '        pass; out.say(f"({len(res.rows)} of {low}); you may generate more',
     b("test_a6_03_one_candidate_is_a_valid_grid_and_no_lock_is_taken_unless_configured"), "the few-candidates line is missing", True),
    ("B44", "preview.py", '    if ids.sha256_file(path) != ev["grid_sha256"]:\n        bad.append("grid sha256 differs from the event")',
     '    if False:\n        bad.append("grid sha256 differs from the event")', w("test_a6_05_recheck_compares_the_grid_hash_and_the_order"),
     "recheck ignores the grid hash", False),
    ("B45", "workflow.py", "        if number is not None and number != picked:\n            raise human.QuoteRefused", "        if False:\n            raise human.QuoteRefused",
     w("test_a6_log_mode_number_flag_may_only_repeat_the_row"), "--number may differ from the row", False),
    ("B46", "workflow.py", "        if not 1 <= picked <= n", "        if False and not 1 <= picked <= n",
     w("test_a6_log_row_naming_a_candidate_outside_the_list_is_refused"), "a row may name a candidate outside the list", False),
    ("B47", "workflow.py", "        show_list(f, pv, out)\n        _c, typed", "        _c, typed",
     w("test_a6_09_terminal_prompt_names_the_preview_and_the_grid_file"), "the numbered list is not shown before the prompt", False),
    # ---- round 2 (rows for choose / retract / approve, recheck binding, unverified previews)
    ("D01", "human.py", '        if not str(event.get("target_event", "")).startswith(row["id"]):', '        if False and not str(event.get("target_event", "")).startswith(row["id"]):',
     r("test_retract_attacks_are_refused_and_the_select_stays"), "a retract row may name another event", False),
    ("D02", "human.py", '        if row["answer"] != event.get("answer"):', '        if False and row["answer"] != event.get("answer"):',
     r("test_choose_attacks_are_refused_with_exit_1_and_write_nothing"), "a choose row may name another answer", False),
    ("D03", "human.py", '    return verify_decision_line(log_text, conf["quote"], conf["quote_at"])\n\n\ndef _row_at_utc',
     '    return verify_quote(log_text, conf["quote"], conf["quote_at"])\n\n\ndef _row_at_utc',
     r("test_every_decision_check_uses_whole_lines_even_for_old_quotes", "test_retract_attacks_are_refused_and_the_select_stays"),
     "choose, retract and approve accept a part of a line again (the audit blocker B1)", False),
    ("D04", "human.py", '        out.extend(decision_row_problems(event, conf, preview, root))',
     '        pass',
     r("test_a_forged_choice_with_a_sentence_fragment_is_inert_and_ar33_fails",
       "test_a_forged_retract_with_a_fragment_does_not_retract_a_human_select_and_ar33_fails"),
     "the fold does not bind a choice or a retract to its row (A02)", False),
    ("D05", "human.py", '        if (row["video"], row["slot"]) != want_vs:', '        if False and (row["video"], row["slot"]) != want_vs:',
     r("test_retract_attacks_are_refused_and_the_select_stays"), "a retract row may leave out or change video and slot", False),
    ("D06", "human.py", '        if row["code"] != want_code:', '        if False and row["code"] != want_code:',
     r("test_approve_row_rules_with_weak_ok_and_drop_ids"), "an approve row may carry another decision code", False),
    ("D07", "human.py", '        if row["n"] != want_n:', '        if False and row["n"] != want_n:',
     r("test_choose_attacks_are_refused_with_exit_1_and_write_nothing"), "a choose row may name another count", False),
    ("D08", "human.py", '        elif old:\n            out.append("the row is older than the event it rests on")', '        elif False:\n            out.append("the row is older than the event it rests on")',
     r("test_choose_attacks_are_refused_with_exit_1_and_write_nothing", "test_retract_attacks_are_refused_and_the_select_stays"),
     "an old row confirms a newer decision", False),
    ("D09", "preview.py", '            if det.get("candidates") != ev["candidates"]:', '            if False and det.get("candidates") != ev["candidates"]:',
     w("test_a6_05_recheck_compares_the_grid_hash_and_the_order"), "recheck does not compare the receipt candidates with the event (M1)", False),
    ("D10", "preview.py", '                if eid != ev["candidates"][k - 1]:', '                if False and eid != ev["candidates"][k - 1]:',
     w("test_a6_05_recheck_compares_the_grid_hash_and_the_order"), "recheck does not compare the export receipt entry ids (M1)", False),
    ("D11", "workflow.py", '    if pv.get("order_verified") is not True:', '    if pv.get("order_verified") is False:',
     w("test_a_preview_without_the_order_verified_key_counts_as_unverified"), "select accepts a preview without the key", False),
    ("D12", "catalog.py", '                if pv.get("order_verified") is not True:', '                if pv.get("order_verified") is False:',
     w("test_a_preview_without_the_order_verified_key_counts_as_unverified"), "the fold accepts a select on a preview without the key", False),
    ("D13", "preview.py", '"order_verified": ar34["status"] in ("PASS", "WARN")', '"order_verified": True',
     b("test_a6_writer_records_an_order_that_nobody_verified_as_unverified_and_select_is_refused"), "NOTM preview is recorded as verified (C07)", True),
    ("D14", "preview.py", 'g["id"] == "AR34" and g["status"] in ("WARN", "NOTM")', 'g["id"] == "AR34" and g["status"] in ("WARN", "NOTM", "FAIL")',
     b("test_a6_a_grid_that_fails_ar34_does_not_become_a_preview_event"), "a FAIL of AR34 still writes the preview (C08)", True),
    ("D15", "preview.py", "ORDER_RATIO = 2.0 ", "ORDER_RATIO = 1.0 ",
     w("test_a6_order_ratio_candidates_only_a_little_nearer_than_the_next_one_are_not_measured"), "ORDER_RATIO 1.0 (C10)", False),
    ("D16", "preview.py", '        if e.get("order_verified") is not True:              # the preview', '        if e.get("order_verified") is False:              # the preview',
     w("test_a6_verify_marks_a_preview_recorded_without_a_verified_order_as_notm",
       "test_a_preview_without_the_order_verified_key_counts_as_unverified"), "verify ignores an unverified preview (C14)", False),
    ("D17", "workflow_cli.py", '        out.say(f"few candidates ({len(res.rows)} of {low}); you may generate more', '        pass; out.say(f"({len(res.rows)} of {low}); you may generate more',
     w("test_a6_few_candidates_line_is_printed_and_nothing_is_generated"), "the few-candidates line is missing (A13)", False),
    ("D18", "workflow.py", '    if conf["mode"] == "log":\n        human.precheck_row(', '    if False:\n        human.precheck_row(',
     r("test_choose_attacks_are_refused_with_exit_1_and_write_nothing"), "choose does not check its row before writing", False),
    ("D19", "human.py", '(?P<pv>[0-9a-f]{12,64}) grid (?P<grid>[0-9a-f]{12,64})', '(?P<pv>[0-9a-f]{8,64}) grid (?P<grid>[0-9a-f]{8,64})',
     r("test_ids_in_rows_are_twelve_hex_characters_and_a_longer_prefix_is_read"), "a row may name only 8 hex characters", False),
    ("D20", "cli.py", '            human.precheck_row({"event": "retract", "target_event": target}', '            (lambda *a, **k: None)({"event": "retract", "target_event": target}',
     r("test_retract_attacks_are_refused_and_the_select_stays"), "retract does not check its row before writing", False),
    ("N01", "human.py", '        if not rec_hex.startswith(row["motion"]):', '        if False:',
     r("test_a_select_row_must_name_the_motion_the_person_saw_drawn_in_the_cell"), "the motion field of a select row is not checked", False),
    ("N02", "human.py", '        if not rec_hex.startswith(row["motion"]):', '        if not rec_hex[:8].startswith(row["motion"][:8]):',
     r("test_a_select_row_must_name_the_motion_the_person_saw_drawn_in_the_cell"), "only the first 8 characters of the drawn motion id are compared", False),
    ("N03", "human.py", '(?P<motion>[0-9a-f]{12,64})', '(?P<motion>[0-9a-f]{8,64})',
     r("test_a_select_row_must_name_the_motion_the_person_saw_drawn_in_the_cell"), "a select row may name a motion prefix shorter than 12", False),
    ("N04", "preview.py", '                    missing.append(k) ', '                    pass ',
     b("test_a6_n1_v4_without_any_receipt_a_permuted_preview_fails_and_an_honest_one_is_not_a_pass"), "a missing cell receipt is skipped silently", True),
    ("N05", "preview.py", '    if missing and status == "PASS":', '    if False:',
     b("test_a6_n1_v4_without_any_receipt_a_permuted_preview_fails_and_an_honest_one_is_not_a_pass"), "a missing cell receipt may stay PASS", True),
    ("E01", "workflow.py", '    if status == "FAIL":', '    if False:',
     b("test_a6_m_a_terminal_select_on_a_permuted_preview_is_refused_and_nothing_is_written"), "select does not refuse a grid that fails AR34 (M-a)", True),
    ("E02", "workflow.py", '    if status == "NOTM":', '    if False:',
     b("test_a6_m_a_a_grid_that_is_not_here_cannot_be_selected_on"), "select does not refuse a grid that cannot be measured (M-a)", True),
    ("E03", "binding.py", '    if grid_bad:', '    if False:',
     b("test_a6_m_a_bind_and_export_refuse_a_select_whose_preview_fails_ar34"), "stage bind ignores AR34 of the preview behind a choice (M-a)", True),
    ("E04", "exportcmd.py", '        if gb:', '        if False:',
     b("test_a6_m_a_bind_and_export_refuse_a_select_whose_preview_fails_ar34"), "export --for-video ignores AR34 of the preview behind a choice (M-a)", True),
    ("E05", "binding.py", '        if status in ("FAIL", "NOTM") or (with_warn and status == "WARN"):', '        if status == "FAIL" or (with_warn and status == "WARN"):',
     b("test_a6_m_a_bind_and_export_refuse_a_select_whose_preview_fails_ar34"), "AR39 passes when AR34 is NOTM (M-a)", True),
    ("E06", "archive.py", '                if other["event_id"] in before:', '                if other["event_id"] in f.problems:',
     r("test_a_row_cannot_be_reused_by_an_event_that_sorts_before_the_first_use"), "a later event that sorts first takes over a used row (m-b)", False),
    ("E07", "catalog.py", '        if keeper is not None:', '        if True:',
     r("test_an_invalid_event_does_not_get_the_misleading_already_confirm_message"), "the misleading already-confirm message returns (m-c)", False),
    ("E08", "preview.py", 'f"drawtext={fo}:textfile=cap_id_', 'f"drawtext=textfile=cap_id_',
     w("test_a6_font_every_drawtext_names_a_font_file"), "one drawtext of the grid has no fontfile (fontconfig scan, 8-10 s)", False),
    ("E09", "preview.py", '            if was != here:', '            if False:',
     w("test_a6_font_a_changed_font_makes_recheck_say_so"), "recheck does not compare the font sha256", False),
    ("E10", "preview.py", '    if not fingerprintable(cell):', '    if False:',
     w("test_a6_fingerprint_a_cell_too_small_is_not_measured_and_never_divides_by_zero"), "a too-small cell is fingerprinted by dividing by a zero block (silent nan/inf)", False),
    ("E11", "workflow.py", '        if not human._interactive(', '        if False and not human._interactive(',
     w("test_a6_09_non_tty_select_is_refused_before_any_preview_or_grid_work"), "a non-interactive select does preview or grid work before it is refused", False),
    ("R01", "workflow.py", '''        _require_grid_matches(arc, pv)
        cands = list(pv["candidates"])
        n = len(cands)
        picked = row["n"]''',
     '''        cands = list(pv["candidates"])
        n = len(cands)
        picked = row["n"]''',
     b("test_a6_m_a_log_mode_select_on_a_permuted_preview_is_refused_and_nothing_is_written"), "log-mode select does not measure the grid (Opus O08)", True),
    ("R02", "exportcmd.py", 'worst = "FAIL" if gb[0]["status"] == "FAIL" else "NOTM"', 'worst = "FAIL" if gb[0]["status"] == "FAIL" else "PASS"',
     b("test_a6_m_a_export_for_video_gives_notm_not_pass_when_the_grid_is_not_here"), "export --for-video writes AR39 PASS for an unmeasurable grid (Opus O09)", True),
    ("R03", "preview.py", '            if was != here:', '            if was and was != here:',
     w("test_a6_font_an_old_receipt_without_a_font_entry_rechecks_as_warn"), "an old receipt without a font entry stays PASS (Opus O02)", False),
    ("R04", "exportcmd.py", 'max_s=lock_max_wait, lock=lock_dir', 'max_s=lock_max_wait * 5, lock=lock_dir',
     [f"{A4}::test_a4_09_nested_lock_and_busy_lock"], "the busy lock waits 5 times the configured maximum (Opus X01)", True),
    ("R05", "exportcmd.py", 'max_s=lock_max_wait, lock=lock_dir', 'max_s=lock_max_wait + 20, lock=lock_dir',
     [f"{A4}::test_a4_09_nested_lock_and_busy_lock"], "the busy lock waits 20 s more than configured (Opus X02)", True),
    ("R06", "preview.py", 'return "NOTM", f"the grid could not be measured', 'return "PASS", f"the grid could not be measured',
     w("test_a6_grid_status_for_choice_is_notm_when_the_measurement_raises"), "a measurement that raises is a PASS (Opus O10)", False),
    ("R07", "preview.py", '''            _keep_where_it_is_looked_for(arc, grid_path)
''', '',
     b("test_a6_a_preview_made_with_out_can_be_selected_bound_and_exported"), "a grid made with --out is not kept where select/bind/export look (Opus M1)", True),
    ("R08", "binding.py", '"WARN" if grid_warn else "PASS"', '"PASS"',
     b("test_a6_ar39_carries_a_warning_of_the_grid_measurement_it_is_not_a_bare_pass"), "AR39 drops the warning of a partly measured grid (Opus m6)", True),
    ("R09", "preview.py", 'if g["status"] in ("PASS", "WARN") and (det.get("ids") or {}).get("status") != "PASS":', 'if False:',
     b("test_a6_r2_n1_a_missing_font_never_lets_a_forged_permuted_preview_through"), "a choice is accepted although the drawn motion ids were not measured (Opus R2 N1)", True),
    ("R10", "preview.py", 'for src in [grid_path, *sorted(grid_path.parent.glob(grid_path.name + ".*.json")), Path(str(grid_path) + ".receipt.json")]:',
     'for src in [grid_path, Path(str(grid_path) + ".receipt.json")]:',
     b("test_a6_a_preview_made_with_out_can_be_selected_bound_and_exported"), "the --out copy drops the cell receipts (Opus O21, m-B)", True),
    ("R11", "preview.py", "                tmp.unlink(missing_ok=True)" + chr(10), "                pass" + chr(10),
     w("test_a6_r2_n_b_a_failed_copy_into_the_pending_folder_leaves_no_partial_file"), "a failed --out copy leaves a .partial file in the pending folder (Opus n-B)", False),
]


def _pytest(tests):
    return subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
                          cwd=ROOT, capture_output=True, text=True, timeout=1800)


def run(m) -> tuple[str, float, str]:
    mid, rel, old, new, tests, _what, _slow = m
    path = (BL / rel) if rel.endswith("render_preview.py") else SRC / rel
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    crlf = "\r\n" in text
    t = text.replace("\r\n", "\n")
    if old not in t:
        return "ERROR", 0.0, "pattern not found"
    mutated = t.replace(old, new, 1)
    if crlf:
        mutated = mutated.replace("\n", "\r\n")
    path.write_bytes(mutated.encode("utf-8"))
    t0 = time.time()
    try:
        p = _pytest(tests)
        status = {0: "SURVIVED", 1: "KILLED"}.get(p.returncode, "ERROR")
        tail = (p.stdout.strip().splitlines() or [""])[-1]
    except subprocess.TimeoutExpired:
        status, tail = "ERROR", "timeout"
    finally:
        path.write_bytes(raw)
    return status, time.time() - t0, tail


def main() -> int:
    want = set(sys.argv[1:])
    sel = [m for m in MUTANTS if not want or m[0] in want]
    seen = set()
    for m in sel:                                                # baseline: the tests of a mutant pass without it
        key = tuple(m[4])
        if key in seen:
            continue
        seen.add(key)
        p = _pytest(m[4])
        if p.returncode != 0:
            lines = p.stdout.strip().splitlines()
            print(f"BASELINE FAILS for {m[0]}: {(lines or [''])[-1]}")
            keep = [ln for ln in lines if ln.startswith(("E ", "FAILED", "ERROR", ">")) or "Error" in ln][:60]
            print(chr(10).join(keep) or chr(10).join(lines[-40:]), flush=True)
            return 2
    rows = []
    for m in sel:
        st, dt, tail = run(m)
        print(f"| {m[0]} | {m[1]} | {m[5]} | {st} | {dt:.0f}s | {tail} |", flush=True)
        rows.append(st)
    print(f"\n{rows.count('KILLED')} killed, {rows.count('SURVIVED')} survived, {rows.count('ERROR')} error")
    return 0 if rows.count("SURVIVED") == 0 and rows.count("ERROR") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
