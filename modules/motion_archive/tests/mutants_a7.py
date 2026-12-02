"""Hand-written mutants for the A7 code (not collected by pytest).

Usage: ``python -I tests/mutants_a7.py [id ...]``. Each mutant edits the source text, runs the named tests (stopping at
the first failure), and restores the file. KILLED = the tests fail, SURVIVED = they pass. The script prints a markdown
table. Run it only when nothing else uses the working tree. It starts one test process at a time."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "motion_archive"

P = "tests/test_a7_pure.py"
G = "tests/test_a7_generate.py"


def g(*names):
    return [f"{G}::{n}" for n in names]


AUTO_SELECT = '''"shown": shown, "kept": kept})
        if shown:                                                  # MUTANT: pick the first candidate for the person
            from ..ids import canonical_line
            pv = arc.append("preview", {"video": choice["video"], "slot": choice["slot"], "candidates": shown,
                                        "grid_sha256": "a" * 64, "camera_sha256": "a" * 64, "display_offsets": {},
                                        "export_receipts": ["a" * 64], "render_receipt_sha256": "a" * 64})
            sel = arc.prepare("select", {"video": choice["video"], "slot": choice["slot"], "preview": pv["event_id"],
                                         "chosen": shown[0], "rejected": [],
                                         "confirmation": {"schema": "human-confirmation/1", "mode": "terminal", "typed": "1"}})
            with open(arc.part_path(sel["created_utc"]), "ab") as fh:
                fh.write(canonical_line(sel))
    return GenerateResult('''

FILL = '''    for r in rows:                                                  # MUTANT: fill the list up with whatever is left
        if len(shortlist) < n and r.i not in shortlist:
            shortlist.append(r.i)
    shortfall = max(0, n - len(shortlist))'''

MUTANTS = [
    # id, file, old, new, tests, what it breaks
    ("A01", "generate/run.py", '"shown": shown, "kept": kept})\n    return GenerateResult(', AUTO_SELECT,
     g("test_a_run_adds_variants_and_one_generate_event_and_no_decision",
       "test_the_generator_package_writes_no_decision_and_has_no_select_or_choose"),
     "the generator writes a select for the first candidate (auto-selection)"),
    ("A02", "generate/sweep.py", "    shortfall = max(0, n - len(shortlist))", FILL,
     g("test_a7_08_fewer_passing_than_requested_are_reported_not_filled", "test_a7_08_nothing_passing_is_exit_1_and_still_recorded"),
     "too few passing candidates: the list is silently filled up with failed ones"),
    ("A03", "generate/sweep.py", '    keep = [r for r in rows if r.passed]\n    shortlist: list = []',
     '    keep = [r for r in rows if r.gen is not None and r.gen.l1 is not None and r.motion_digest]\n    shortlist: list = []',
     g("test_a7_04_failed_combinations_are_recipe_rows_only"), "no gate filter: failed candidates stay"),
    ("A04", "generate/sweep.py", 'PASSING = ("PASS", "WARN")', 'PASSING = ("PASS", "WARN", "SKIP")',
     g("test_a7_14_all_gates_skipped_never_pass_and_never_show"), "a candidate with nothing measured passes"),
    ("A05", "generate/sweep.py", '    return "SKIP", why                       # nothing measured: "no gates measured" (I1)',
     '    return "PASS", why', g("test_a7_14_all_gates_skipped_never_pass_and_never_show"), "nothing measured counts as PASS"),
    ("A06", "generate/sweep.py", "    expected_batches = math.ceil(k_eff / gen.max_batch)\n    batches = 0",
     "    expected_batches = k_eff\n    batches = 0",
     g("test_a7_02_two_batches_one_lock_thirty_two_rows_two_shown", "test_a7_02_batch_count_follows_max_batch"),
     "per-item run_batch calls (batch size 1)"),
    ("A07", "generate/sweep.py", "    if sorted(got) != sorted(want) or len(set(got)) != len(got):", "    if False:",
     g("test_a7_03_run_batch_coverage_faults_are_exit_4"), "a dropped, repeated or unknown index goes unnoticed"),
    ("A08", "generate/sweep.py", "            res = _expect_batch(gen.run_batch(list(chunk), work_dir / f\"batch-{b}\"), chunk)",
     "            with (lock_factory or default_lock)(\"x\", gen.needs_gpu):\n"
     "                res = _expect_batch(gen.run_batch(list(chunk), work_dir / f\"batch-{b}\"), chunk)",
     g("test_a7_02_two_batches_one_lock_thirty_two_rows_two_shown"), "the lock is taken once per batch"),
    ("A09", "generate/sweep.py", "            if clock() - t0 > gen.budget_s:", "            if False:",
     g("test_a7_10_budget_overrun_makes_the_rest_notm_and_never_shown"), "the budget is ignored"),
    ("A10", "generate/diversity.py", "        nxt = min(rest, key=lambda i: (-near[i], i))", "        nxt = min(rest, key=lambda i: (near[i], i))",
     [P], "nearest point instead of the farthest point"),
    ("A11", "generate/diversity.py", "        nxt = min(rest, key=lambda i: (-near[i], i))", "        nxt = min(rest, key=lambda i: (-near[i], -i))",
     [P], "ties go to the larger index"),
    ("A12", "generate/diversity.py", "        if cur is None or (-score[i], i) < (-score[cur], cur):", "        if cur is None:",
     [P], "the first candidate of a cell stays, not the best"),
    ("A13", "generate/diversity.py", "        if iqr == 0.0:", "        if False:", [P], "a zero-IQR dimension is kept"),
    ("A14", "generate/run.py", '    if ev["event_id"] not in fold.effective:', "    if False:",
     g("test_a7_01_no_effective_human_request_means_zero_generator_calls"), "a choice without a valid confirmation starts a sweep"),
    ("A15", "generate/run.py", '    if ev["answer"] != "generate":', "    if False:",
     g("test_a7_01_no_effective_human_request_means_zero_generator_calls"), "a stop answer starts a sweep"),
    ("A16", "generate/run.py", '        if g["choice"] == ev["event_id"]:', "        if False:",
     g("test_a7_01_request_is_used_once_and_limited_by_max_per_round"), "one request starts many sweeps"),
    ("A17", "generate/run.py", "    for ri in res.shortlist:\n        r = res.rows[ri]\n        g = r.gen",
     "    for ri in range(len(res.rows)):\n        r = res.rows[ri]\n        g = r.gen",
     g("test_a7_05_shown_passing_representatives_enter_as_variants_and_nothing_else"), "every candidate enters the archive"),
    ("A18", "generate/grid.py", "    return sorted(order[:k])", "    return sorted(order[:k + 1])",
     g("test_a7_02_two_batches_one_lock_thirty_two_rows_two_shown") + [f"{P}::test_grid_subsample_is_deterministic_and_seed_dependent"],
     "the sample has k + 1 combinations"),
    ("A19", "generate/diversity.py", "                if c < best_cost:", "                if False:", [P], "PAM never swaps"),
    ("A20", "generate/grid.py", '    return int.from_bytes(d[:4], "big") % SEED_MAX', "    return 0", [P], "every combination gets seed 0"),
    ("A21", "generate/sweep.py", "            rows[ri].rank = rank", "            pass",
     g("test_a7_06_kmedoids_option_gives_a_valid_deterministic_shortlist"), "ranks are not recorded"),
    ("A22", "generate/sweep.py", '        "rows": [r.doc() for r in rows],', '        "rows": [r.doc() for r in rows if r.passed],',
     g("test_a7_04_failed_combinations_are_recipe_rows_only", "test_a7_14_all_gates_skipped_never_pass_and_never_show"),
     "failed combinations are left out of the recipe"),
    ("A23", "generate/run.py", '        arc.store.put(body, "json", label="sweep")', "        pass",
     g("test_a7_13_empty_archive_to_a_shortlist_verifies_clean", "test_a7_09_replay_reproduces_the_digest_and_reports_a_difference"),
     "the sweep recipe is not stored"),
    ("A24", "verify.py", '        refs.add(ids.sha_ref(ev["sweep_sha256"]))', "        pass",
     g("test_a7_13_empty_archive_to_a_shortlist_verifies_clean", "test_a7_13_verify_notices_a_missing_recipe_object"),
     "verify does not follow the recipe reference"),
    ("A25", "generate/sweep.py", "    return [-float(sum(1 for x in r.gates.values() if x == \"WARN\")) for r in keep]",
     "    return [0.0 for r in keep]", g("test_a7_07_default_quality_prefers_fewer_warnings"), "the default quality ignores WARN"),
    ("A26", "generate/sweep.py", "    if all(v is not None for v in vals):", "    if False:",
     g("test_a7_07_generator_quality_decides_the_first_pick"), "the generator quality is ignored"),
    ("A27", "generate/sweep.py", "                r.compute_s = check_compute_s(g.compute_s)", "                r.compute_s = str(g.compute_s)",
     g("test_a_bad_compute_time_is_an_interface_error"), "compute_s is not checked"),
    ("A28", "generate/run.py", "    if d.is_dir() and d.resolve().parent == root:", "    if d.is_dir():",
     g("test_a7_05_pending_candidates_stay_local_until_cleared"), "clear_pending can delete outside .pending"),
    ("A29", "generate/sweep.py", "        r.motion_digest = info.digest\n", "",
     g("test_a7_09_replay_reproduces_the_digest_and_reports_a_difference"), "the motion digest is not recorded for replay"),
    ("A30", "generate/sweep.py", '    if "FAIL" in vs:\n        return "FAIL", why', '    if False:\n        return "FAIL", why',
     g("test_a7_04_failed_combinations_are_recipe_rows_only"), "a FAIL gate is not a FAIL row"),
    ("A31", "generate/sweep.py", "    shortfall = max(0, n - len(shortlist))",
     "    for r in rows:\n        if len(shortlist) < n and r.passed and r.i not in shortlist:\n            shortlist.append(r.i)\n"
     "    shortfall = max(0, n - len(shortlist))",
     g("test_a7_08_few_niche_cells_are_reported_and_not_padded"),
     "too few elites: the list is padded with passing candidates from filled cells (AR37 cannot see this)"),
    ("A32", "generate/sweep.py", "    shortfall = max(0, n - len(shortlist))", "    shortfall = 0",
     g("test_a7_08_fewer_passing_than_requested_are_reported_not_filled"), "the shortfall is not reported"),
]


def run(m) -> tuple[str, float, str]:
    mid, rel, old, new, tests, _what = m
    path = SRC / rel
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
        p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
                           cwd=ROOT, capture_output=True, text=True, timeout=1200)
        status = "SURVIVED" if p.returncode == 0 else "KILLED"
        tail = (p.stdout.strip().splitlines() or [""])[-1]
    except subprocess.TimeoutExpired:
        status, tail = "KILLED", "timeout"
    finally:
        path.write_bytes(raw)
    return status, time.time() - t0, tail


def main() -> int:
    want = set(sys.argv[1:])
    rows = []
    for m in MUTANTS:
        if want and m[0] not in want:
            continue
        st, dt, tail = run(m)
        print(f"| {m[0]} | {m[1]} | {m[5]} | {st} | {dt:.0f}s | {tail} |", flush=True)
        rows.append(st)
    print(f"\n{rows.count('KILLED')} killed, {rows.count('SURVIVED')} survived, {rows.count('ERROR')} error")
    return 0 if rows.count("SURVIVED") == 0 and rows.count("ERROR") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
