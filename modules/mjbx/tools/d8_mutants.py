#!/usr/bin/env python3
"""d8_mutants.py: mutation check of the D8 gate decisions (package D8).

    python -I d8_mutants.py --out <mutants.json>

Each mutant is one exact text change of ``d8_gate_report.py`` that would turn a gate decision the wrong way (NOTM into
PASS, a selfcheck skipped, a test-count floor removed, a threshold loosened, a fuzz crash ignored, ...). The mutant is
applied to a copy of the tools in a temporary tree and ``tests/test_d8_gate_report.py`` is run against the copy. A mutant
is KILLED when the tests fail, SURVIVES when they still pass. A change that does not apply exactly once is an error: the
mutant list must follow the code.

Mutants of the runners and of the product (a sanitizer flag removed, a leak planted in the PyO3 boundary, a fuzz target
that cannot crash) need the real tools and are run by hand; their results are in the package report.

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REPORT = "d8_gate_report.py"

# (id, what it breaks, old text, new text); every `old` occurs exactly once in d8_gate_report.py
MUTANTS: list[tuple[str, str, str, str]] = [
    ("R01", "selfcheck: a class the tool did not report counts as caught",
     'ok = rec["exit"] != 0 and marker in text  # type: ignore[index]', "ok = True"),
    ("R02", "selfcheck: a failed preflight (no runtime, no nightly) is not stopped",
     'if not pre.get("ok"):\n        return _notm(gid, f"preflight:', 'if False:\n        return _notm(gid, f"preflight:'),
    ("R03", "workspace gate no longer depends on the selfcheck being PASS (a NOTM selfcheck lets it through)",
     'if self_gate["status"] != G.PASS:', 'if self_gate["status"] == G.FAIL:'),
    ("R04", "test-count floor of the workspace runs removed", "WORKSPACE_MIN_TESTS = 430", "WORKSPACE_MIN_TESTS = 0"),
    ("R05", "test-count floor of Miri removed (0 tests ran would pass)", "MIRI_MIN_TESTS = 37", "MIRI_MIN_TESTS = 0"),
    ("R06", "RSS threshold loosened from 1 MiB to 100 MiB", "RSS_LIMIT = 1_048_576", "RSS_LIMIT = 104_857_600"),
    ("R07", "refcount drift is not judged", 'if s["refcount_delta"] != 0:', "if False:"),
    ("R08", "fuzz crash, oom and timeout artifacts are ignored",
     'any(r["artifacts"][k] for k in ("crash", "oom", "timeout", "slow", "other"))', "False"),
    ("R09", "fuzz minimum duration removed", 'or r["seconds"] < FUZZ_SECONDS', "or False"),
    ("R10", "QA08 passes when a gate is NOTM", "if missing or any(s != G.PASS for s in states.values()):", "if missing:"),
    ("R11", "PyO3 harness selfcheck (injected leaks) not required", "if rl is None or cl is None:", "if False:"),
    ("R12", "PyO3 findings are computed and then dropped",
     'return G.FAIL, "; ".join(bad[:3]), detail', 'return G.PASS, "", detail'),
    ("R13", "a NOTM gate is written as PASS",
     'return _gate(gid, G.NOTM, None, threshold, {"reason": why, **detail})',
     'return _gate(gid, G.PASS, None, threshold, {"reason": why, **detail})'),
    ("R14", "Valgrind leak selfcheck accepts a leak of 0 bytes",
     "ok = ok and m is not None and _num(m.group(1)) > 0", "ok = ok and m is not None"),
    ("R15", "a changed user profile (Miri cache, Blender prefs) is ignored", "if changed:", "if False:"),
    ("R16", "a sanitizer report in the workspace log is ignored", "if hits:", "if False:"),
    ("R17", "the process exits 0 whatever the verdict", "return G.exit_code(doc)", "return 0"),
    ("R18", "PyO3 second-half growth (the slope) is not judged",
     'elif s["rss_second_half_delta"] > SECOND_HALF_LIMIT or s["private_second_half_delta"] > SECOND_HALF_LIMIT:', "elif False:"),
    ("R19", "fuzz harness selfcheck (planted bug) not required",
     'if sc.get("exit") == 0 or not any(a.startswith("crash-") for a in sc.get("artifacts", [])) or "planted bug" not in sc_text:',
     "if False:"),
    ("R20", "Miri is allowed on a crate that is not shown to be pure Rust",
     'if not pure.get("known") or pure.get("native"):', "if False:"),
    ("R21", "Miri undefined behavior in the run is ignored", 'if "Undefined Behavior" in text:', "if False:"),
    ("R22", "Valgrind process floor removed",
     'if kind == "valgrind" and detail["processes"] < VALGRIND_MIN_PROCESSES:', "if False:"),
    ("R23", "PyO3 minimum call count and warm-up not required",
     'if params.get("calls", 0) < MIN_CALLS or params.get("warmup", 0) < MIN_WARMUP:', "if False:"),
    ("R24", "a missing PyO3 call shape is not noticed",
     'if missing:\n        return G.NOTM, f"call shapes missing: {missing}", detail',
     'if False:\n        return G.NOTM, f"call shapes missing: {missing}", detail'),
    ("R25", "fuzz: a target that did not run to the end counts (coverage, speed, seeds not required)",
     'or not r["exec_per_s"] or not r["coverage"]', "or False"),
    ("R26", "Valgrind errors in the workspace run are ignored", 'if vt["errors"] or vt["definitely_lost"]', "if False and vt['definitely_lost']"),
    ("R27", "Valgrind selfcheck: the exit code 99 is not required (any failing exit with the right text counts)",
     '            ok = rec["exit"] == 99  # type: ignore[index]', "            pass"),
    ("R28", "binding: evidence of another head is accepted", "if head != expect.head:", "if False:"),
    ("R29", "binding: a dirty tree is accepted", 'if prov.get("dirty") is not False:', "if False:"),
    ("R30", "binding: an unverified copy of the sources is accepted", 'if prov.get("verified") is not True:', "if False:"),
    ("R31", "binding: another source tree is accepted", 'if expect.tree and prov.get("tree") != expect.tree:', "if False:"),
    ("R32", "binding: evidence of another check kind is accepted", 'if doc.get("check") != kind:', "if False:"),
    ("R33", "binding: evidence of another platform is accepted", "if kind in SYSTEM_OF and system != SYSTEM_OF[kind]:", "if False:"),
    ("R34", "binding: a workspace command without --workspace is accepted",
     'if ws and kind != "miri" and ("--workspace" not in argv or "test" not in argv):', "if False:"),
    ("R35", "binding: Miri of another crate than the evidence names is accepted",
     'crate != ev.doc.get("extra", {}).get("crate") or ', ""),
    ("R36", "binding: a fuzz run without the dictionary is accepted",
     'if not any(str(a).startswith("-dict=") and len(str(a)) > 6 for a in t.get("argv") or []):', "if False:"),
    ("R37", "binding: -timeout=0 is accepted", "if to is None or to <= 0:", "if False:"),
    ("R38", "binding: a fuzz run shorter than requested is accepted", "if secs is None or secs < want_seconds:", "if False:"),
    ("R39", "binding: a wheel that is not the stamped one is accepted", 'if w["sha256"] != w.get("sidecar_sha256"):', "if False:"),
    ("R40", "binding: a _native that is not the one inside the wheel is accepted", 'if not w.get("native_matches_wheel"):', "if False:"),
    ("R41", "binding: a log that changed after the run is accepted", 'if got != rec["log_sha256"]:', "if False:"),
    ("R42", "binding: a log path outside the evidence directory is read", "return p if base in p.parents else None", "return p"),
    ("R43", "a missing fuzz selfcheck log is not noticed", "if sc_text is None:", "if False:"),
    ("R44", "binding is not applied to the evidence at all", "why[k] = binding_problem(e, k, expect)", "why[k] = None"),
    ("R45", "binding: a sanitizer run without -Zsanitizer=address is accepted",
     'if "-Zsanitizer=address" not in str(env.get("RUSTFLAGS", "")):', "if False:"),
    ("R46", "binding: valgrind without --error-exitcode and --leak-check is accepted",
     'if "--error-exitcode=99" not in flags or "--leak-check=full" not in flags:', "if False:"),
    ("R47", "binding: an unknown expected head is accepted", "if not expect.head or not head:", "if False:"),
    ("R48", "binding: a missing tool version is accepted", 'if not v or v.startswith("unavailable"):', "if False:"),
    ("R49", "binding: LeakSanitizer switched off is accepted",
     'if kind == "asan-linux" and "detect_leaks=1" not in str(env.get("ASAN_OPTIONS", "")):', "if False:"),
    ("R50", "binding: a missing git head is accepted", "if not expect.head or not head:", "if not expect.head:"),
    ("R51", "binding: the harness provenance of the PyO3 run is not checked",
     '    why = prov_problem(doc.get("provenance"), expect)\n    if why:\n        return G.NOTM, f"evidence is not bound to the expected commit: {why}", detail\n    why = _wheel_problem',
     '    why = None\n    if why:\n        return G.NOTM, f"evidence is not bound to the expected commit: {why}", detail\n    why = _wheel_problem'),
    # the first audit's mutants (the audit kept their descriptions, not their text), rebuilt on the report as it is now
    ("A01", "ASan selfcheck: file:line no longer required", "ok = re.search(FILE_LINE[kind], text) is not None", "ok = ok"),
    ("A02", "Miri: ignored tests allowed", 'if totals["ignored"] != 0:', "if False:"),
    ("A03", "Miri: strict provenance not required", 'if "-Zmiri-strict-provenance" not in str(extra.get("miriflags", "")):', "if False:"),
    ("A04", "Miri: crate allow-list dropped", "if crate not in MIRI_CRATES:", "if False:"),
    ("A05", "fuzz: -O (no overflow checks) accepted", 'or not r["seed_files"] or r["optimised_without_overflow_checks"]]', 'or not r["seed_files"]]'),
    ("A06", "fuzz: peak RSS limit dropped", 'or r["peak_rss_mb"] is None or r["peak_rss_mb"] > FUZZ_MAX_RSS_MB', ""),
    ("A07", "fuzz: sanitizer ERROR lines in the log ignored", 'or r["error_lines"]]', "]"),
    ("A08", "fuzz: non-zero exit of a target ignored", 'findings = [r for r in res if r["exit"] != 0 or any(', "findings = [r for r in res if False or any("),
    ("A09", "PyO3: exported function without a shape accepted", "if not exported or not exported <= covered:", "if False:"),
    ("A10", "PyO3: growth of the collector's objects not judged", 's["gc_objects_delta"] > GC_OBJECTS_LIMIT', "False"),
    ("A11", "PyO3: a module that is not the one under test accepted", 'if not doc.get("module", {}).get("from_module_dir"):', "if False:"),
    ("A12", "PyO3: shapes that did not run accepted", 'if doc.get("errors"):', "if False:"),
    ("A13", "PyO3: a shape with fewer than 100000 calls accepted", 'if s["calls"] < MIN_CALLS:', "if False:"),
    ("A14", "profile guard without a verdict accepted", 'if chk["exit"] not in (0, 1) or not re.search(r"^unchanged ", text, re.M):', "if False:"),
    ("A15", "workspace: failed tests or a non-zero exit are PASS",
     'return _gate(gid, G.FAIL, totals["failed"], threshold, {**detail, "reason": "tests failed or the run exited non-zero"})',
     'return _gate(gid, G.PASS, totals["failed"], threshold, {**detail, "reason": "tests failed or the run exited non-zero"})'),
    ("A16", "selfcheck: the clean test may fail", r'if clean["exit"] != 0 or not re.search(r"test result: ok\. 1 passed", clean_text):  # type: ignore[index]', "if False:"),
    ("A17", "a timed-out step counts as run", 'if rec.get("timed_out"):', "if False:"),
    ("A19", "PyO3: a document of another schema or check accepted", 'if doc.get("schema") != "d8-evidence/1" or doc.get("check") != "pyo3_rss":', "if False:"),
    ("A20", "fuzz: minimum number of runs removed", 'or r["runs"] < FUZZ_MIN_RUNS', ""),
    ("A21", "Miri on Windows: profile guard not required", 'if ev.doc.get("host", {}).get("system") == "Windows":  # type: ignore[union-attr]', "if False:"),
    ("A22", "Valgrind: `Invalid read/write` in the workspace log ignored", 'or re.search(r"Invalid (read|write)", text)', ""),
    # QA06 round-2 rules: slope from many points, repetition rule, harness selfchecks that must see a leak and must not false-alarm
    ("R52", "QA06: one run over the limit is enough to FAIL (no repetition rule)",
     '"FAIL" if n == len(meas) else "PASS" if n == 0 else "MIXED"', '"FAIL" if n >= 1 else "PASS" if n == 0 else "MIXED"'),
    ("R53", "QA06: a mixed result of the repetitions counts as PASS",
     '"FAIL" if n == len(meas) else "PASS" if n == 0 else "MIXED"', '"FAIL" if n == len(meas) else "PASS"'),
    ("R54", "QA06: the whole-run slope is taken from two points", "whole = theil_sen(xs, ys)",
     "whole = theil_sen([xs[0], xs[-1]], [ys[0], ys[-1]])"),
    ("R55", "QA06: the second-half slope is taken from two points", "second = theil_sen([x for x, _ in half], [y for _, y in half])",
     "second = theil_sen([half[0][0], half[-1][0]], [half[0][1], half[-1][1]])"),
    ("R56", "QA06: two memory points are enough", "MIN_POINTS = 21", "MIN_POINTS = 2"),
    ("R57", "QA06: no selfcheck for the leak of 12 bytes per call",
     'for n in ("selfcheck.rss_leak", "selfcheck.rss_leak_small"):', 'for n in ("selfcheck.rss_leak",):'),
    ("R58", "QA06: no selfcheck for the leak of 16 bytes per call",
     'for n in ("selfcheck.rss_leak", "selfcheck.rss_leak_small"):', 'for n in ("selfcheck.rss_leak_small",):'),
    ("R59", "QA06: the noise selfcheck is not required to PASS", 'if verdicts["selfcheck.noise_bimodal"][0] != "PASS":', "if False:"),
    ("R60", "QA06: a noise selfcheck that FAILs in all runs is fine but a MIXED one too (only FAIL counts as a false alarm)",
     'if verdicts["selfcheck.noise_bimodal"][0] != "PASS":', 'if verdicts["selfcheck.noise_bimodal"][0] == "FAIL":'),
    ("R61", "QA06: one repetition is enough", "MIN_REPS = 3 ", "MIN_REPS = 1 "),
    ("R62", "QA06: the whole-run slope limit is loosened tenfold", "WHOLE_SLOPE_LIMIT = RSS_LIMIT / 100_000",
     "WHOLE_SLOPE_LIMIT = RSS_LIMIT / 10_000"),
    ("R63", "QA06: the second-half slope limit is loosened tenfold", "HALF_SLOPE_LIMIT = SECOND_HALF_LIMIT / 50_000",
     "HALF_SLOPE_LIMIT = SECOND_HALF_LIMIT / 5_000"),
    ("R64", "QA06: the resident set is judged instead of the private bytes", 'ys = [float(p["private"]) for p in pts]',
     'ys = [float(p["rss"]) for p in pts]'),
    ("R65", "QA06: a run counts as over the limit only when both slopes are over",
     "whole > WHOLE_SLOPE_LIMIT or second > HALF_SLOPE_LIMIT", "whole > WHOLE_SLOPE_LIMIT and second > HALF_SLOPE_LIMIT"),
    ("R66", "QA06: repetition numbers are not checked (three records of one repetition count)",
     'sorted(r.get("rep") for r in recs) != list(range(1, reps + 1))', "len(recs) != reps"),
    ("R67", "QA06: memory points that are out of order are accepted", "or any(b <= a for a, b in zip(xs, xs[1:]))", ""),
    ("R68", "QA06: the number of repetitions the run declares is not checked", "if not isinstance(reps, int) or reps < MIN_REPS:",
     "if False:"),
    ("R69", "QA06: the reference selfcheck must see the leak in only one run",
     'if not all(r["refcount_delta"] > 0 for r in selfc["selfcheck.refcount_leak"]):',
     'if not any(r["refcount_delta"] > 0 for r in selfc["selfcheck.refcount_leak"]):'),
    ("R70", "QA06: the second-half slope is taken over the whole run", "x >= calls / 2", "x >= 0"),
]


def run_one(mid: str, what: str, old: str, new: str, keep: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"d8mut_{mid}_") as tmp:
        root = Path(tmp)
        (root / "modules" / "mjbx").mkdir(parents=True)
        shutil.copytree(HERE, root / "modules" / "mjbx" / "tools", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log"))
        shutil.copytree(REPO / "python" / "src" / "render_qa", root / "python" / "src" / "render_qa",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (root / "docs").mkdir()
        shutil.copy(REPO / "docs" / "GATE_RESULT.md", root / "docs" / "GATE_RESULT.md")
        target = root / "modules" / "mjbx" / "tools" / REPORT
        text = target.read_text(encoding="utf-8")
        n = text.count(old)
        if n != 1:
            return {"id": mid, "what": what, "result": "ERROR", "detail": f"the change applies {n} times, expected 1"}
        target.write_text(text.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            str(root / "modules" / "mjbx" / "tools" / "tests")],
                           capture_output=True, text=True, cwd=str(root))
        tail = [ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))][:2]
        res = "KILLED" if r.returncode != 0 else "SURVIVED"
        return {"id": mid, "what": what, "result": res, "killed_by": tail}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    rows = []
    for mid, what, old, new in MUTANTS:
        if a.only and mid not in a.only.split(","):
            continue
        row = run_one(mid, what, old, new)
        rows.append(row)
        print(f"{row['id']} {row['result']:8} {row['what']}", flush=True)
    killed = sum(r["result"] == "KILLED" for r in rows)
    surv = [r["id"] for r in rows if r["result"] == "SURVIVED"]
    err = [r["id"] for r in rows if r["result"] == "ERROR"]
    print(f"{len(rows)} mutants: {killed} killed, survivors {surv}, errors {err}")
    if a.out:
        Path(a.out).write_text(json.dumps({"mutants": rows, "killed": killed, "survivors": surv, "errors": err}, indent=2) + "\n",
                               encoding="ascii")
    return 0 if not surv and not err else 1


if __name__ == "__main__":
    sys.exit(main())
