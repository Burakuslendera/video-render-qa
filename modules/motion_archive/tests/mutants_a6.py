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
H = "tests/test_human.py"


def w(*names):
    return [f"{W}::{n}" for n in names]


def b(*names):
    return [f"{B}::{n}" for n in names]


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
     w("test_a6_log_mode_quote_not_in_the_file_is_refused"), "quote not verified against the decisions file", False),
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
    ("B11", "catalog.py", "    def _conf_problems(e: dict, expected: str | None) -> list[str]:\n",
     "    def _conf_problems(e: dict, expected: str | None) -> list[str]:\n        return []\n",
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
     "numbers drawn into every cell forced to 1 (no OCR in the tests: expected survivor)", True),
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
            print(f"BASELINE FAILS for {m[0]}: {(p.stdout.strip().splitlines() or [''])[-1]}")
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
