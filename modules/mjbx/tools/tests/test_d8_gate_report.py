"""Tests of ``d8_gate_report.py``: every verdict path of QA01-QA08, and above all the NOTM paths.

The evidence directories are written here by hand, so each test states which fact makes the verdict.
A gate that cannot be measured must be NOTM and never PASS; a tool that does not see its selfcheck bug must be FAIL.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import d8_gate_report as R  # noqa: E402
from render_qa import gates as G  # noqa: E402

CLEAN = "running 1 test\ntest tests::clean_passes ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out\n"
ASAN = {"heap_overflow": "==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1\n    #0 0x1 in asan_selfcheck::tests::heap_overflow {}:49\n",
        "stack_overflow": "==1==ERROR: AddressSanitizer: stack-buffer-overflow on address 0x1\n    #0 0x1 in asan_selfcheck::tests::stack_overflow {}:59\n",
        "use_after_free": "==1==ERROR: AddressSanitizer: heap-use-after-free on address 0x1\n    #0 0x1 in asan_selfcheck::tests::use_after_free {}:70\n",
        "memory_leak": "==1==ERROR: LeakSanitizer: detected memory leaks\nDirect leak of 4096 byte(s) in 1 object(s)\n    #1 asan_selfcheck/src/lib.rs:12\n"}
VG_READ = "==1== Invalid read of size 1\n==1==    at 0x1: asan_selfcheck::tests::heap_overflow (lib.rs:49)\n==1== ERROR SUMMARY: 1 errors from 1 contexts\n"
VG_LEAK = "==1== 4,096 bytes in 1 blocks are definitely lost in loss record 1 of 1\n==1==    definitely lost: 4,096 bytes in 1 blocks\n==1== ERROR SUMMARY: 1 errors from 1 contexts\n"
MIRI_UB = "error: Undefined Behavior: attempting a read access using <1> at alloc1[0x8], but that tag does not exist\n"


HEAD, TREE = "a" * 40, "b" * 40
EXPECT = R.Expect(HEAD, TREE)
PROV = {"source": "git", "git_head": HEAD, "tree": TREE, "dirty": False, "verified": True, "problems": []}
WHEEL = {"name": "mjbx.whl", "readable": True, "sha256": "c" * 64, "sidecar_sha256": "c" * 64, "git_head": HEAD, "tree": TREE,
         "dirty": False, "verified": True, "native_in_wheel_sha256": "0" * 64, "native_matches_wheel": True}


def ws_log(passed=431, ignored=3, failed=0, results=36, extra=""):
    lines = [f"test result: ok. {passed // results + (1 if i < passed % results else 0)} passed; 0 failed; {ignored if i == 0 else 0} ignored; 0 measured; 0 filtered out"
             for i in range(results)]
    if failed:
        lines.append(f"test result: FAILED. 0 passed; {failed} failed; 0 ignored; 0 measured; 0 filtered out")
    return "\n".join(lines) + "\n" + extra


def vg_ws_log(processes=36, errors=0, lost=0, extra=""):
    block = f"==1==    definitely lost: {lost} bytes in 0 blocks\n==1==    indirectly lost: 0 bytes in 0 blocks\n==1== ERROR SUMMARY: {errors} errors from 0 contexts\n"
    return ws_log() + block * processes + extra


def write_ev(tmp: Path, check: str, steps: dict, pre=(True, ""), extra=None) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    recs = []
    for name, spec in steps.items():
        if isinstance(spec, str):
            recs.append({"name": name, "skipped": spec})
            continue
        code, text = spec[0], spec[1]
        (tmp / f"{name}.log").write_text(text, encoding="utf-8")
        rec = {"name": name, "argv": ["x"], "exit": code, "log": f"{name}.log", "seconds": 1.0, "timed_out": False}
        if len(spec) > 2:
            rec.update(spec[2])
        recs.append(rec)
    doc = {"schema": "d8-evidence/1", "check": check, "host": {"system": "Windows"}, "preflight": {"ok": pre[0], "reason": pre[1]},
           "versions": {}, "steps": recs, "extra": extra or {}}
    (tmp / "evidence.json").write_text(json.dumps(doc), encoding="utf-8")
    return tmp


def asan_steps(kind="asan-win", ws=None, with_leak=False):
    s = {"selfcheck.clean": (0, CLEAN)}
    suffix = "src\\lib.rs" if kind == "asan-win" else "src/lib.rs"
    for cls in ("heap_overflow", "stack_overflow", "use_after_free"):
        s[f"selfcheck.{cls}"] = (1, ASAN[cls].format("asan_selfcheck\\" + suffix if kind == "asan-win" else "asan_selfcheck/" + suffix))
    if with_leak:
        s["selfcheck.memory_leak"] = (23, ASAN["memory_leak"])
    s["workspace"] = (0, ws if ws is not None else ws_log())
    return s


def win(tmp, **kw):
    steps = asan_steps(**kw.pop("steps_kw", {}))
    steps["profile.save"] = (0, "saved x\n")
    steps["profile.check"] = (0, "unchanged miri-cache\nunchanged blender-prefs\nunchanged dot-cargo\nunchanged dot-rustup\n")
    steps.update(kw.pop("override", {}))
    return write_ev(tmp / "win", "asan-win", steps, **kw)


def status(gate):
    return gate["status"]


# --------------------------------------------------------------------------------------------- parsing

def test_cargo_totals_sums_every_result_line():
    t = R.cargo_totals(ws_log(passed=10, ignored=2, results=3))
    assert (t["passed"], t["ignored"], t["results"], t["failed"], t["not_ok"]) == (10, 2, 3, 0, 0)


def test_cargo_totals_counts_failed_binaries():
    t = R.cargo_totals(ws_log(passed=10, failed=1, results=3))
    assert t["failed"] == 1 and t["not_ok"] == 1


def test_valgrind_totals_reads_thousands_separators():
    t = R.valgrind_totals(VG_LEAK)
    assert t == {"processes": 1, "errors": 1, "definitely_lost": 4096, "indirectly_lost": 0}


# --------------------------------------------------------------------------------------------- QA01

def test_qa01_passes_when_the_three_classes_are_reported(tmp_path):
    g = R.qa01(R.Evidence(win(tmp_path)))
    assert status(g) == G.PASS and g["value"] == 3 and g["detail"]["caught"] == ["heap_overflow", "stack_overflow", "use_after_free"]


def test_qa01_no_evidence_is_notm_not_pass():
    g = R.qa01(R.Evidence(None))
    assert status(g) == G.NOTM and g["value"] is None


def test_qa01_missing_directory_is_notm(tmp_path):
    assert status(R.qa01(R.Evidence(tmp_path / "nowhere"))) == G.NOTM


def test_qa01_garbage_evidence_is_notm(tmp_path):
    (tmp_path / "evidence.json").write_text("{not json", encoding="utf-8")
    assert status(R.qa01(R.Evidence(tmp_path))) == G.NOTM
    (tmp_path / "evidence.json").write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    assert status(R.qa01(R.Evidence(tmp_path))) == G.NOTM


def test_qa01_missing_asan_runtime_is_notm(tmp_path):
    ev = write_ev(tmp_path, "asan-win", {"selfcheck.clean": "preflight failed", "workspace": "preflight failed"},
                  pre=(False, "ASan runtime not usable"))
    g = R.qa01(R.Evidence(ev))
    assert status(g) == G.NOTM and "ASan runtime" in g["detail"]["reason"]


def test_qa01_a_class_the_tool_does_not_report_is_fail(tmp_path):
    ev = win(tmp_path, override={"selfcheck.stack_overflow": (0, "test result: ok. 1 passed\n")})
    g = R.qa01(R.Evidence(ev))
    assert status(g) == G.FAIL and g["detail"]["blind_to"] == ["stack_overflow"]


def test_qa01_report_without_file_and_line_is_fail(tmp_path):
    ev = win(tmp_path, override={"selfcheck.heap_overflow": (1, "==1==ERROR: AddressSanitizer: heap-buffer-overflow on address\n")})
    assert status(R.qa01(R.Evidence(ev))) == G.FAIL


def test_qa01_wrong_report_kind_is_fail(tmp_path):
    ev = win(tmp_path, override={"selfcheck.use_after_free": (1, ASAN["heap_overflow"].format("asan_selfcheck\\src\\lib.rs"))})
    assert status(R.qa01(R.Evidence(ev))) == G.FAIL


def test_qa01_failing_clean_test_is_fail(tmp_path):
    ev = win(tmp_path, override={"selfcheck.clean": (101, "test result: FAILED. 0 passed; 1 failed\n")})
    assert status(R.qa01(R.Evidence(ev))) == G.FAIL


def test_qa01_clean_test_that_ran_zero_tests_is_fail(tmp_path):
    ev = win(tmp_path, override={"selfcheck.clean": (0, "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored\n")})
    assert status(R.qa01(R.Evidence(ev))) == G.FAIL


@pytest.mark.parametrize("step", ["selfcheck.clean", "selfcheck.heap_overflow", "selfcheck.use_after_free"])
def test_qa01_a_skipped_or_missing_step_is_notm(tmp_path, step):
    ev = win(tmp_path, override={step: "skipped by test"})
    assert status(R.qa01(R.Evidence(ev))) == G.NOTM
    doc = json.loads((ev / "evidence.json").read_text())
    doc["steps"] = [s for s in doc["steps"] if s["name"] != step]
    (ev / "evidence.json").write_text(json.dumps(doc))
    assert status(R.qa01(R.Evidence(ev))) == G.NOTM


def test_qa01_a_timed_out_step_is_notm(tmp_path):
    ev = win(tmp_path, override={"selfcheck.heap_overflow": (-9, "", {"timed_out": True})})
    assert status(R.qa01(R.Evidence(ev))) == G.NOTM


# --------------------------------------------------------------------------------------------- QA02

def test_qa02_passes_on_a_clean_workspace(tmp_path):
    ev = R.Evidence(win(tmp_path))
    g = R.qa02(ev, R.qa01(ev))
    assert status(g) == G.PASS and g["value"] == 431


def test_qa02_is_notm_when_the_selfcheck_did_not_pass(tmp_path):
    ev = R.Evidence(win(tmp_path, override={"selfcheck.stack_overflow": (0, "")}))
    g1 = R.qa01(ev)
    g = R.qa02(ev, g1)
    assert status(g1) == G.FAIL and status(g) == G.NOTM


def test_qa02_is_notm_when_the_selfcheck_is_notm(tmp_path):
    ev = R.Evidence(win(tmp_path, pre=(False, "no runtime"), override={"selfcheck.clean": "preflight failed"}))
    g1 = R.qa01(ev)
    assert status(g1) == G.NOTM and status(R.qa02(ev, g1)) == G.NOTM
    # a workspace that looks perfect still does not count when the tool was not shown to see
    assert status(R.qa02(R.Evidence(win(tmp_path / "ok")), {"id": "QA01", "status": G.NOTM})) == G.NOTM
    assert status(R.qa02(R.Evidence(win(tmp_path / "ok2")), {"id": "QA01", "status": G.FAIL})) == G.NOTM


def test_qa02_asan_report_in_the_workspace_is_fail(tmp_path):
    ev = R.Evidence(win(tmp_path, steps_kw={"ws": ws_log(extra="==9==ERROR: AddressSanitizer: heap-use-after-free\n")}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.FAIL


def test_qa02_failed_tests_are_fail(tmp_path):
    ev = R.Evidence(win(tmp_path, steps_kw={"ws": ws_log(failed=2)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.FAIL


def test_qa02_nonzero_exit_is_fail(tmp_path):
    ev = R.Evidence(win(tmp_path, override={"workspace": (101, ws_log())}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.FAIL


def test_qa02_test_floor_zero_tests_is_notm(tmp_path):
    ev = R.Evidence(win(tmp_path, steps_kw={"ws": "running 0 tests\n"}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM


def test_qa02_test_floor_boundary(tmp_path):
    ev = R.Evidence(win(tmp_path / "a", steps_kw={"ws": ws_log(passed=R.WORKSPACE_MIN_TESTS)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.PASS
    ev = R.Evidence(win(tmp_path / "b", steps_kw={"ws": ws_log(passed=R.WORKSPACE_MIN_TESTS - 1)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM


def test_qa02_skipped_workspace_is_notm(tmp_path):
    ev = R.Evidence(win(tmp_path, override={"workspace": "selfcheck did not report"}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM


def test_qa02_profile_change_is_fail_but_dot_cargo_is_not_judged(tmp_path):
    bad = "CHANGED miri-cache: was [a] now [b]\nunchanged blender-prefs\n"
    ev = R.Evidence(win(tmp_path / "a", override={"profile.check": (1, bad)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.FAIL
    ok = "unchanged miri-cache\nunchanged blender-prefs\nCHANGED dot-cargo: was [a] now [b]\n"
    ev = R.Evidence(win(tmp_path / "b", override={"profile.check": (1, ok)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.PASS


def test_qa02_missing_profile_guard_is_notm(tmp_path):
    ev = R.Evidence(win(tmp_path, override={"profile.check": "no guard"}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM
    ev = R.Evidence(win(tmp_path / "c", override={"profile.check": (0, "")}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM


# --------------------------------------------------------------------------------------------- QA03

def linux_asan(tmp, **kw):
    steps = asan_steps("asan-linux", with_leak=True, **kw.pop("steps_kw", {}))
    steps.update(kw.pop("override", {}))
    return write_ev(tmp / "lx", "asan-linux", steps, **kw)


def test_qa03_passes_with_four_classes_including_the_leak(tmp_path):
    g = R.qa03(R.Evidence(linux_asan(tmp_path)))
    assert status(g) == G.PASS and g["detail"]["selfcheck"]["caught"][-1] == "memory_leak"


def test_qa03_leak_check_off_is_fail_not_pass(tmp_path):
    ev = linux_asan(tmp_path, override={"selfcheck.memory_leak": (0, "test result: ok. 1 passed\n")})
    g = R.qa03(R.Evidence(ev))
    assert status(g) == G.FAIL and g["detail"]["blind_to"] == ["memory_leak"]


def test_qa03_lsan_report_in_the_workspace_is_fail(tmp_path):
    ev = linux_asan(tmp_path, steps_kw={"ws": ws_log(extra="ERROR: LeakSanitizer: detected memory leaks\n")})
    assert status(R.qa03(R.Evidence(ev))) == G.FAIL


def test_qa03_not_linux_is_notm(tmp_path):
    ev = write_ev(tmp_path, "asan-linux", {"selfcheck.clean": "preflight failed"}, pre=(False, "not Linux"))
    assert status(R.qa03(R.Evidence(ev))) == G.NOTM


def test_qa03_floor(tmp_path):
    ev = linux_asan(tmp_path, steps_kw={"ws": ws_log(passed=3)})
    assert status(R.qa03(R.Evidence(ev))) == G.NOTM


# --------------------------------------------------------------------------------------------- QA04

def valgrind_ev(tmp, **kw):
    steps = {"selfcheck.clean": (0, CLEAN), "selfcheck.heap_overflow": (99, VG_READ), "selfcheck.use_after_free": (99, VG_READ),
             "selfcheck.memory_leak": (99, VG_LEAK), "workspace": (0, kw.pop("ws", vg_ws_log()))}
    steps.update(kw.pop("override", {}))
    return write_ev(tmp / "vg", "valgrind", steps, **kw)


def test_qa04_passes(tmp_path):
    g = R.qa04(R.Evidence(valgrind_ev(tmp_path)))
    assert status(g) == G.PASS and g["detail"]["processes"] == 36


def test_qa04_valgrind_missing_is_notm(tmp_path):
    ev = write_ev(tmp_path, "valgrind", {"selfcheck.clean": "preflight failed"}, pre=(False, "valgrind not installed"))
    assert status(R.qa04(R.Evidence(ev))) == G.NOTM


def test_qa04_sigill_probe_failure_is_notm(tmp_path):
    ev = write_ev(tmp_path, "valgrind", {}, pre=(False, "valgrind cannot run /bin/true (exit 132; SIGILL needs qemu -cpu host)"))
    g = R.qa04(R.Evidence(ev))
    assert status(g) == G.NOTM and "SIGILL" in g["detail"]["reason"]


def test_qa04_a_leak_of_zero_bytes_is_not_a_detection(tmp_path):
    ev = valgrind_ev(tmp_path, override={"selfcheck.memory_leak": (99, VG_LEAK.replace("4,096", "0"))})
    assert status(R.qa04(R.Evidence(ev))) == G.FAIL


def test_qa04_exit_code_without_the_error_exitcode_flag_is_fail(tmp_path):
    ev = valgrind_ev(tmp_path, override={"selfcheck.heap_overflow": (0, VG_READ)})
    assert status(R.qa04(R.Evidence(ev))) == G.FAIL


def test_qa04_errors_or_lost_bytes_in_the_workspace_are_fail(tmp_path):
    assert status(R.qa04(R.Evidence(valgrind_ev(tmp_path / "a", ws=vg_ws_log(errors=1))))) == G.FAIL
    assert status(R.qa04(R.Evidence(valgrind_ev(tmp_path / "b", ws=vg_ws_log(lost=64))))) == G.FAIL
    assert status(R.qa04(R.Evidence(valgrind_ev(tmp_path / "c", ws=vg_ws_log(extra="==1== Invalid write of size 4\n"))))) == G.FAIL


def test_qa04_too_few_valgrind_processes_is_notm(tmp_path):
    g = R.qa04(R.Evidence(valgrind_ev(tmp_path, ws=vg_ws_log(processes=R.VALGRIND_MIN_PROCESSES - 1))))
    assert status(g) == G.NOTM
    g = R.qa04(R.Evidence(valgrind_ev(tmp_path / "x", ws=vg_ws_log(processes=R.VALGRIND_MIN_PROCESSES))))
    assert status(g) == G.PASS


# --------------------------------------------------------------------------------------------- QA05

MIRI_SELF = {"selfcheck.clean": (0, CLEAN), "selfcheck.ub_out_of_bounds": (1, MIRI_UB), "selfcheck.ub_use_after_free": (1, MIRI_UB),
             "selfcheck.ub_aliasing": (1, MIRI_UB)}


def miri_ev(tmp, ws=None, extra=None, override=None):
    steps = dict(MIRI_SELF)
    steps["workspace"] = (0, ws if ws is not None else ws_log(passed=40, ignored=0, results=4))
    steps["profile.save"] = (0, "saved x"+chr(10))
    steps["profile.check"] = (0, "unchanged miri-cache"+chr(10)+"unchanged blender-prefs"+chr(10))
    steps.update(override or {})
    e = {"crate": "mjbx-core", "miriflags": "-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check",
         "pure_rust": {"known": True, "packages": 20, "native": []}}
    e.update(extra or {})
    return write_ev(tmp / "mi", "miri", steps, extra=e)


def test_qa05_passes(tmp_path):
    g = R.qa05(R.Evidence(miri_ev(tmp_path)))
    assert status(g) == G.PASS and g["value"] == 40


def test_qa05_no_miri_is_notm(tmp_path):
    ev = write_ev(tmp_path, "miri", {"selfcheck.clean": "preflight failed"}, pre=(False, "cargo miri is not installed"))
    assert status(R.qa05(R.Evidence(ev))) == G.NOTM


def test_qa05_a_miri_that_misses_the_deliberate_ub_is_fail(tmp_path):
    ev = miri_ev(tmp_path, override={"selfcheck.ub_aliasing": (0, "test result: ok. 1 passed\n")})
    assert status(R.qa05(R.Evidence(ev))) == G.FAIL


def test_qa05_test_floor_boundary(tmp_path):
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "a", ws=ws_log(passed=R.MIRI_MIN_TESTS, ignored=0, results=4))))) == G.PASS
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "b", ws=ws_log(passed=R.MIRI_MIN_TESTS - 1, ignored=0, results=4))))) == G.NOTM
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "c", ws="running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored\n")))) == G.NOTM


def test_qa05_ignored_tests_are_notm(tmp_path):
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path, ws=ws_log(passed=40, ignored=2, results=4))))) == G.NOTM


def test_qa05_ub_in_the_run_is_fail(tmp_path):
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path, ws=ws_log(passed=40, ignored=0, results=4, extra=MIRI_UB))))) == G.FAIL


def test_qa05_only_pure_rust_crates(tmp_path):
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "a", extra={"crate": "mjbx-io"})))) == G.NOTM
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "b", extra={"pure_rust": {"known": True, "packages": 3, "native": ["x-sys"]}})))) == G.NOTM
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "c", extra={"pure_rust": {"known": False, "reason": "no metadata"}})))) == G.NOTM


def test_qa05_profile_guard_on_windows(tmp_path):
    nl = chr(10)
    bad = "CHANGED miri-cache: was [a] now [b]" + nl + "unchanged blender-prefs" + nl
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "a", override={"profile.check": (1, bad)})))) == G.FAIL
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "b", override={"profile.check": "no guard"})))) == G.NOTM
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path / "c", override={"profile.check": (0, "")})))) == G.NOTM


def test_qa05_without_strict_provenance_is_notm(tmp_path):
    assert status(R.qa05(R.Evidence(miri_ev(tmp_path, extra={"miriflags": ""})))) == G.NOTM


# --------------------------------------------------------------------------------------------- QA06

CALLS = 100_000
BASE = 24_000_000


def make_points(slope=0.0, half_slope=None, calls=CALLS, blocks=20, steps=None):
    """Memory points of one run: a straight line (own slope in the second half when `half_slope` is given), plus `steps`."""
    pts = []
    for k in range(blocks + 1):
        n = calls * k // blocks
        y = BASE + slope * min(n, calls / 2) + (slope if half_slope is None else half_slope) * max(0, n - calls / 2)
        if steps:
            y += steps(n)
        pts.append({"n": n, "rss": int(y) + 3_000_000, "private": int(y)})
    return pts


def shape(name, fn=None, rep=1, slope=0.0, half_slope=None, steps=None, **kw):
    s = {"name": name, "function": fn or name.split(".")[0], "kind": "ok", "expect": "x", "calls": CALLS, "warmup": 2000, "arg_bytes": 1,
         "seconds": 1.0, "rep": rep, "samples": make_points(slope, half_slope, steps=steps),
         "rss_before": 1, "rss_after": 2, "rss_delta": 4096, "rss_second_half_delta": 0, "private_delta": 0,
         "private_second_half_delta": 0, "refcount_tracked": 12, "refcount_changes": {}, "refcount_delta": 0, "gc_objects_delta": 0}
    s.update(kw)
    return s


def three(name, fn=None, slopes=(0.0, 0.0, 0.0), **kw):
    """The three repetitions of one shape; `slopes` is the whole-run slope of each (B/call)."""
    return [shape(name, fn, rep=i + 1, slope=sl, **kw) for i, sl in enumerate(slopes)]


def square_wave(n):
    """The bimodal noise of the harness selfcheck: 900 KiB held for 13 000 calls, then released."""
    return 900 * 1024 * ((n // 13_000) % 2)


def pyo3_doc():
    return {"schema": "d8-evidence/1", "check": "pyo3_rss", "host": {"system": "Windows", "python": "3.13"},
            "provenance": dict(PROV), "argv": [],
            "module": {"file": "_native.pyd", "sha256": "0" * 64, "version": "0.1.0", "from_module_dir": True,
                       "functions": ["_selftest_panic", "blender_run", "sample_json"], "wheel": dict(WHEEL)},
            "params": {"calls": CALLS, "warmup": 2000, "samples": 20, "reps": 3, "selfcheck_leak_bytes_per_call": 16,
                       "selfcheck_small_leak_bytes_per_call": 12},
            "all_shapes": list(R.REQUIRED_SHAPES), "shapes": [r for n in R.REQUIRED_SHAPES for r in three(n)],
            "selfchecks": [*three("selfcheck.rss_leak", "(injected)", slopes=(32.0, 31.0, 33.0)),
                           *three("selfcheck.rss_leak_small", "(injected)", slopes=(24.0, 25.0, 23.0)),
                           *three("selfcheck.refcount_leak", "(injected)", refcount_delta=100_000),
                           *three("selfcheck.noise_bimodal", "(injected)", steps=square_wave)], "errors": []}


def qa6(doc):
    return R.qa06([doc], [], EXPECT)


def put(doc, name, recs):
    """The document with every record of `name` replaced by `recs` (a list of record dicts)."""
    d = copy.deepcopy(doc)
    key = "selfchecks" if name.startswith("selfcheck.") else "shapes"
    d[key] = [r for r in d[key] if r["name"] != name] + recs
    return d


def with_slopes(name, slopes, **kw):
    return put(pyo3_doc(), name, three(name, None, slopes=slopes, **kw))


def mod_shape(doc, name, **kw):
    d = copy.deepcopy(doc)
    for s in d["shapes"]:
        if s["name"] == name:
            s.update(kw)
    return d


def test_qa06_passes(tmp_path):
    g = qa6(pyo3_doc())
    assert status(g) == G.PASS and g["value"] == 0 and g["detail"]["runs"][0]["shapes"] == len(R.REQUIRED_SHAPES)
    assert g["detail"]["runs"][0]["points_per_run"] == 21 and g["detail"]["runs"][0]["repetitions"] == 3


def test_qa06_no_input_is_notm():
    assert status(R.qa06([], [], EXPECT)) == G.NOTM
    assert status(R.qa06([], ["x.json: ValueError"], EXPECT)) == G.NOTM


def test_theil_sen_is_the_median_of_pair_slopes_and_ignores_one_step():
    assert R.theil_sen([0, 1, 2, 3], [0, 2, 4, 6]) == 2.0
    assert R.theil_sen([0, 1, 2, 3, 4], [0, 1, 2, 3, 4000]) == 1.0      # one wild point
    assert R.theil_sen([0, 1], [5, 5]) == 0.0
    assert R.theil_sen([1], [1]) == 0.0


def test_qa06_whole_run_slope_boundary_is_one_mib_per_100k_calls(monkeypatch):
    monkeypatch.setattr(R, "HALF_SLOPE_LIMIT", 1e9)  # isolate the whole-run rule (a straight line trips the stricter half rule first)
    ok = R.RSS_LIMIT / 100_000
    assert status(qa6(with_slopes("sample_json.ok_small", (ok, ok, ok)))) == G.PASS
    assert status(qa6(with_slopes("sample_json.ok_small", (ok + 0.05, ok + 0.05, ok + 0.05)))) == G.FAIL


def test_qa06_second_half_slope_boundary_is_5_24_bytes_per_call(monkeypatch):
    lim = R.HALF_SLOPE_LIMIT
    monkeypatch.setattr(R, "WHOLE_SLOPE_LIMIT", 1e9)
    assert round(lim, 2) == 5.24
    d = put(pyo3_doc(), "blender_run.ok_help", [shape("blender_run.ok_help", rep=i, half_slope=lim) for i in (1, 2, 3)])
    assert status(qa6(d)) == G.PASS
    d = put(pyo3_doc(), "blender_run.ok_help", [shape("blender_run.ok_help", rep=i, half_slope=lim + 0.05) for i in (1, 2, 3)])
    assert status(qa6(d)) == G.FAIL


def test_qa06_a_one_off_step_is_not_a_leak_but_a_slope_is():
    """A level shift of 900 KiB early in the run or in the last two points (what the old two-point rule failed on) has no slope.
    A shift in the middle of the second half does look like a slope to a 11-point Theil-Sen (see the README); the repetition
    rule is what keeps one such run from deciding."""
    for step in (lambda n: 900 * 1024 if 20_000 <= n else 0, lambda n: 900 * 1024 if n >= 95_000 else 0):
        d = put(pyo3_doc(), "sample_json.ok_large", [shape("sample_json.ok_large", rep=i, steps=step) for i in (1, 2, 3)])
        assert status(qa6(d)) == G.PASS
    d = put(pyo3_doc(), "sample_json.ok_large", [shape("sample_json.ok_large", rep=i, slope=12.0) for i in (1, 2, 3)])
    assert status(qa6(d)) == G.FAIL


def test_qa06_fails_only_when_every_repetition_exceeds():
    """CPython regrtest -R: any 1 of 3 is not enough to fail, and not enough to pass either."""
    over = 20.0
    assert status(qa6(with_slopes("sample_json.ok_small", (over, over, over)))) == G.FAIL
    for slopes in ((over, 0.0, 0.0), (0.0, over, 0.0), (0.0, 0.0, over), (over, over, 0.0), (0.0, over, over)):
        g = qa6(with_slopes("sample_json.ok_small", slopes))
        assert status(g) == G.NOTM and "ok_small" in g["detail"]["reason"], slopes


def test_qa06_fewer_than_three_repetitions_or_points_is_notm():
    d = pyo3_doc()
    d["params"]["reps"] = 2
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["shapes"] = [s for s in d["shapes"] if not (s["name"] == "sample_json.ok_small" and s["rep"] == 3)]
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    for s in d["shapes"]:
        if s["name"] == "sample_json.ok_small":
            s["rep"] = 1  # three records, one repetition number
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["shapes"][0]["samples"] = [d["shapes"][0]["samples"][0], d["shapes"][0]["samples"][-1]]  # the old two-point measurement
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["shapes"][0]["samples"] = d["shapes"][0]["samples"][:20]  # 20 points: one short, and it stops before the end of the run
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    del d["shapes"][0]["samples"]
    assert status(qa6(d)) == G.NOTM


def test_qa06_points_must_span_the_run_in_order():
    d = pyo3_doc()
    d["shapes"][0]["samples"][5]["n"] = d["shapes"][0]["samples"][4]["n"]
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["shapes"][0]["samples"][0]["n"] = 1000
    assert status(qa6(d)) == G.NOTM


def test_qa06_two_point_deltas_are_information_only():
    d = pyo3_doc()
    for s in d["shapes"]:
        s.update(rss_delta=50_000_000, rss_second_half_delta=40_000_000, private_delta=50_000_000, private_second_half_delta=40_000_000)
    assert status(qa6(d)) == G.PASS


def test_qa06_the_rss_slope_is_information_only_private_bytes_decide():
    d = put(pyo3_doc(), "sample_json.ok_small",
            [dict(shape("sample_json.ok_small", rep=i), samples=[dict(p, rss=p["rss"] + 50 * p["n"]) for p in make_points()]) for i in (1, 2, 3)])
    assert status(qa6(d)) == G.PASS


def test_qa06_refcount_drift_of_one_is_fail_even_when_memory_is_flat():
    d = mod_shape(pyo3_doc(), "sample_json.err_not_json", refcount_delta=1, refcount_changes={"SchemaError": 1})
    assert status(qa6(d)) == G.FAIL


def test_qa06_error_path_leak_is_fail():
    g = qa6(with_slopes("sample_json.err_sampler_refuses", (64.0, 60.0, 70.0)))
    assert status(g) == G.FAIL and "err_sampler_refuses" in g["detail"]["reason"]


def test_qa06_collector_objects_growth_is_fail():
    assert status(qa6(mod_shape(pyo3_doc(), "blender_run.ok_help", gc_objects_delta=R.GC_OBJECTS_LIMIT + 1))) == G.FAIL


@pytest.mark.parametrize("name", list(R.REQUIRED_SHAPES))
def test_qa06_every_required_shape_is_required(name):
    d = pyo3_doc()
    d["shapes"] = [s for s in d["shapes"] if s["name"] != name]
    assert status(qa6(d)) == G.NOTM


def test_qa06_too_few_calls_or_warmup_is_notm():
    d = pyo3_doc()
    d["params"]["calls"] = 99_999
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["params"]["warmup"] = 0
    assert status(qa6(d)) == G.NOTM
    assert status(qa6(mod_shape(pyo3_doc(), "sample_json.ok_small", calls=1000))) == G.NOTM


@pytest.mark.parametrize("name", ["selfcheck.rss_leak", "selfcheck.rss_leak_small", "selfcheck.refcount_leak", "selfcheck.noise_bimodal"])
def test_qa06_every_selfcheck_is_required(name):
    d = pyo3_doc()
    d["selfchecks"] = [s for s in d["selfchecks"] if s["name"] != name]
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["selfchecks"] = []
    assert status(qa6(d)) == G.NOTM


@pytest.mark.parametrize("name", ["selfcheck.rss_leak", "selfcheck.rss_leak_small"])
def test_qa06_a_selfcheck_leak_the_harness_does_not_see_is_notm(name):
    """The leak selfchecks must be caught by the committed rule in all three repetitions; one blind run makes the gate blind."""
    d = put(pyo3_doc(), name, three(name, "(injected)", slopes=(0.0, 0.0, 0.0)))
    assert status(qa6(d)) == G.NOTM
    d = put(pyo3_doc(), name, three(name, "(injected)", slopes=(30.0, 30.0, 0.0)))
    assert status(qa6(d)) == G.NOTM


def test_qa06_a_leak_of_12_bytes_per_call_is_inside_what_the_gate_must_see():
    """Pre-registered sensitivity: a 12 B/call leak (above the 10.49 B/call limit) is FAIL in 3 of 3 runs."""
    d = with_slopes("sample_json.ok_small", (12.0, 12.0, 12.0))
    assert status(qa6(d)) == G.FAIL
    d = put(pyo3_doc(), "selfcheck.rss_leak_small", three("selfcheck.rss_leak_small", "(injected)", slopes=(12.0, 12.0, 12.0)))
    assert status(qa6(d)) == G.PASS


def test_qa06_the_refcount_selfcheck_must_see_the_leak_in_every_run():
    d = put(pyo3_doc(), "selfcheck.refcount_leak", three("selfcheck.refcount_leak", "(injected)", refcount_delta=0))
    assert status(qa6(d)) == G.NOTM
    recs = three("selfcheck.refcount_leak", "(injected)", refcount_delta=100_000)
    recs[2]["refcount_delta"] = 0
    assert status(qa6(put(pyo3_doc(), "selfcheck.refcount_leak", recs))) == G.NOTM


def test_qa06_the_noise_selfcheck_must_pass_and_a_false_alarm_is_notm():
    d = qa6(pyo3_doc())
    assert status(d) == G.PASS and d["detail"]["runs"][0]["selfchecks"]["selfcheck.noise_bimodal"]["verdict"] == "PASS"
    d = put(pyo3_doc(), "selfcheck.noise_bimodal", three("selfcheck.noise_bimodal", "(injected)", slopes=(30.0, 30.0, 30.0)))
    g = qa6(d)
    assert status(g) == G.NOTM and "false alarm" in g["detail"]["reason"]
    d = put(pyo3_doc(), "selfcheck.noise_bimodal", three("selfcheck.noise_bimodal", "(injected)", slopes=(30.0, 0.0, 0.0)))
    assert status(qa6(d)) == G.NOTM


def test_qa06_the_bimodal_noise_pattern_has_no_slope_for_the_committed_rule():
    xs = [float(p["n"]) for p in make_points()]
    ys = [float(BASE + square_wave(x)) for x in xs]
    assert abs(R.theil_sen(xs, ys)) < 1.0 and abs(R.theil_sen(xs[10:], ys[10:])) < 1.0


def test_qa06_a_shape_that_did_not_run_is_notm():
    d = pyo3_doc()
    d["errors"] = [{"shape": "sample_json.ok_small", "rep": 2, "exit": 1}]
    assert status(qa6(d)) == G.NOTM


def test_qa06_a_new_exported_function_without_a_shape_is_notm():
    d = pyo3_doc()
    d["module"]["functions"].append("brand_new")
    assert status(qa6(d)) == G.NOTM


def test_qa06_measuring_a_foreign_module_is_notm():
    d = pyo3_doc()
    d["module"]["from_module_dir"] = False
    assert status(qa6(d)) == G.NOTM


def test_qa06_two_platforms_all_must_pass():
    good, bad = pyo3_doc(), with_slopes("sample_json.ok_small", (50.0, 50.0, 50.0))
    assert status(R.qa06([good, good], [], EXPECT)) == G.PASS
    assert status(R.qa06([good, bad], [], EXPECT)) == G.FAIL


def test_required_shapes_equal_the_shapes_the_gate_builds():
    sys.path.insert(0, str(TOOLS))
    import pyo3_rss_gate as P
    fake = SimpleNamespace(sample_json=lambda *a: "{", blender_run=lambda *a: (0, "", ""), _selftest_panic=lambda: None,
                           SchemaError=ValueError, SamplerError=KeyError, InternalError=RuntimeError)
    assert [s.name for s in P.build_shapes(fake)] == list(R.REQUIRED_SHAPES)


# --------------------------------------------------------------------------------------------- QA07

def fuzz_log(runs=100_000, seconds=600, cov=1200, eps=1500, rss=500, extra=""):
    return (f"#8\tINITED cov: {cov} ft: 2000 corp: 7/37Kb exec/s: 0 rss: 59Mb\n#{runs}\tDONE   cov: {cov} ft: 3000 corp: 447/1586Kb "
            f"lim: 4096 exec/s: {eps} rss: {rss}Mb\nDone {runs} runs in {seconds} second(s)\nstat::number_of_executed_units: {runs}\n"
            f"stat::average_exec_per_sec:     {eps}\nstat::peak_rss_mb:              {rss}\n" + extra)


def fuzz_ev(tmp, per_target=None, drop=None, pre=(True, ""), argv_extra=(), selfcheck="found"):
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "fuzz_selfcheck.log").write_text("==1==ERROR: libFuzzer: deadly signal\nthread panicked: planted bug: the fuzzer found it\n", encoding="utf-8")
    targets = []
    for n in R.REQUIRED_TARGETS:
        if n == drop:
            continue
        kw = (per_target or {}).get(n, {})
        log = kw.pop("log", None)
        (tmp / f"{n}.log").write_text(log if log is not None else fuzz_log(**kw.pop("logkw", {})), encoding="utf-8")
        rec = {"name": n, "argv": ["cargo", "fuzz", "run", n, *argv_extra], "exit": 0, "log": f"{n}.log", "wall_seconds": 610.0,
               "seed_files": 4, "artifacts": [], "corpus_files": 400}
        rec.update(kw)
        targets.append(rec)
    doc = {"schema": "d8-evidence/1", "check": "fuzz", "host": {"system": "Linux"}, "preflight": {"ok": pre[0], "reason": pre[1]},
           "versions": {"cargo_fuzz": "0.13"}, "extra": {}, "targets": targets}
    if selfcheck == "found":
        doc["selfcheck"] = {"log": "fuzz_selfcheck.log", "exit": 77, "seconds": 3.0, "artifacts": ["crash-abc"]}
    elif selfcheck == "no_crash":
        doc["selfcheck"] = {"log": "fuzz_selfcheck.log", "exit": 0, "seconds": 120.0, "artifacts": []}
    elif selfcheck == "no_artifact":
        doc["selfcheck"] = {"log": "fuzz_selfcheck.log", "exit": 77, "seconds": 3.0, "artifacts": []}
    elif selfcheck == "other_crash":
        (tmp / "fuzz_selfcheck.log").write_text("==1==ERROR: libFuzzer: deadly signal\n", encoding="utf-8")
        doc["selfcheck"] = {"log": "fuzz_selfcheck.log", "exit": 77, "seconds": 3.0, "artifacts": ["crash-abc"]}
    (tmp / "evidence.json").write_text(json.dumps(doc), encoding="utf-8")
    return tmp


def test_qa07_passes(tmp_path):
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path)))
    assert status(g) == G.PASS and g["value"] == 100_000 * 7 and len(g["detail"]["targets"]) == 7


def test_qa07_cargo_fuzz_missing_is_notm(tmp_path):
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path, pre=(False, "cargo-fuzz or nightly rustc missing"))))
    assert status(g) == G.NOTM


@pytest.mark.parametrize("mode", ["none", "no_crash", "no_artifact", "other_crash"])
def test_qa07_a_harness_that_cannot_find_its_planted_bug_is_notm(tmp_path, mode):
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path, selfcheck=mode)))
    assert status(g) == G.NOTM and "selfcheck" in g["detail"]["reason"]


def test_qa07_no_evidence_is_notm():
    assert status(R.qa07(R.Evidence(None))) == G.NOTM


@pytest.mark.parametrize("target", list(R.REQUIRED_TARGETS))
def test_qa07_every_target_is_required(tmp_path, target):
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path, drop=target)))) == G.NOTM


@pytest.mark.parametrize("art", ["crash-1a2b", "oom-1a2b", "timeout-1a2b", "slow-unit-1a2b", "leak-1a2b"])
def test_qa07_any_artifact_is_fail(tmp_path, art):
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path, {"fuzz_npy": {"artifacts": [art]}})))
    assert status(g) == G.FAIL and g["value"] == 1


def test_qa07_nonzero_exit_is_fail(tmp_path):
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path, {"fuzz_npy": {"exit": 77}})))) == G.FAIL


def test_qa07_sanitizer_error_in_the_log_is_fail_even_if_exit_is_zero(tmp_path):
    log = fuzz_log(extra="==5==ERROR: AddressSanitizer: stack-overflow on address\n")
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path, {"fuzz_mjcf_xml": {"log": log}})))) == G.FAIL


def test_qa07_seconds_boundary(tmp_path):
    ok = {"fuzz_npy": {"logkw": {"seconds": R.FUZZ_SECONDS}}}
    short = {"fuzz_npy": {"logkw": {"seconds": R.FUZZ_SECONDS - 1}}}
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "a", ok)))) == G.PASS
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "b", short)))) == G.NOTM


def test_qa07_runs_boundary(tmp_path):
    ok = {"fuzz_npy": {"logkw": {"runs": R.FUZZ_MIN_RUNS}}}
    low = {"fuzz_npy": {"logkw": {"runs": R.FUZZ_MIN_RUNS - 1}}}
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "a", ok)))) == G.PASS
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "b", low)))) == G.NOTM


def test_qa07_no_coverage_or_zero_speed_or_no_seed_is_notm(tmp_path):
    for i, kw in enumerate(({"logkw": {"cov": 0}}, {"logkw": {"eps": 0}}, {"seed_files": 0}, {"logkw": {"rss": 4096}}, {"log": "garbage"})):
        assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / str(i), {"fuzz_npy": kw})))) == G.NOTM, kw


def test_qa07_an_optimised_build_without_overflow_checks_is_notm(tmp_path):
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path, argv_extra=("-O",))))) == G.NOTM


# --------------------------------------------------------------------------------------------- QA08 and the whole

def test_qa08_all_pass():
    gs = [{"id": f"QA0{i}", "status": G.PASS} for i in range(1, 8)]
    assert status(R.qa08(gs)) == G.PASS


def test_qa08_one_notm_is_notm_and_one_fail_is_fail():
    gs = [{"id": f"QA0{i}", "status": G.PASS} for i in range(1, 8)]
    gs[3]["status"] = G.NOTM
    assert status(R.qa08(gs)) == G.NOTM
    gs[4]["status"] = G.FAIL
    assert status(R.qa08(gs)) == G.FAIL


def test_qa08_missing_gate_is_notm():
    gs = [{"id": f"QA0{i}", "status": G.PASS} for i in range(1, 7)]
    assert status(R.qa08(gs)) == G.NOTM


def test_no_input_at_all_is_a_valid_document_that_exits_1():
    doc = R.build(None, None, None, None, [], None, EXPECT)
    G.validate(doc)
    assert [g["id"] for g in doc["gates"]] == [f"QA0{i}" for i in range(1, 9)]
    assert all(g["status"] == G.NOTM and g["value"] is None for g in doc["gates"])
    assert G.exit_code(doc) == 1


def test_full_good_input_exits_0(tmp_path):
    doc = R.build(*bound_set(tmp_path), EXPECT)
    G.validate(doc)
    assert [g["status"] for g in doc["gates"]] == [G.PASS] * 8
    assert G.exit_code(doc) == 0
    assert doc["inputs"]["expect:head"] == HEAD and any(k.startswith("fuzz:log:") for k in doc["inputs"])


def test_one_missing_input_makes_the_exit_code_1(tmp_path):
    w, lx, _vg, mi, py, fz = bound_set(tmp_path)
    doc = R.build(w, lx, None, mi, py, fz, EXPECT)
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["QA04"] == G.NOTM and st["QA08"] == G.NOTM and G.exit_code(doc) == 1


def test_cli_writes_the_document_and_returns_1_without_evidence(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert R.main(["--out", str(out), "--expect-head", HEAD, "--expect-tree", TREE]) == 1
    assert G.read(out)["gates"][0]["id"] == "QA01"


def test_cli_unreadable_pyo3_file_is_notm(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text("{nope")
    doc = R.build(None, None, None, None, [bad], None, EXPECT)
    assert doc["gates"][5]["status"] == G.NOTM


def test_owner_fixed_numbers_are_literal():
    """The numbers fixed by the owner must not move without this test changing."""
    assert R.RSS_LIMIT == 1_048_576 and R.MIN_CALLS == 100_000
    assert 590 <= R.FUZZ_SECONDS <= 600 and len(R.REQUIRED_TARGETS) == 7
    assert R.MIRI_CRATES == ("mjbx-core",)
    assert R.MIRI_MIN_TESTS >= 37 and 425 <= R.WORKSPACE_MIN_TESTS <= 435 and R.SECOND_HALF_LIMIT <= 262_144
    assert abs(R.WHOLE_SLOPE_LIMIT - 10.48576) < 1e-9 and abs(R.HALF_SLOPE_LIMIT - 5.24288) < 1e-9
    assert R.MIN_POINTS >= 20 and R.MIN_REPS >= 3


def test_literal_slope_boundaries():
    assert status(qa6(with_slopes("sample_json.ok_small", (5.24288,) * 3))) == G.PASS
    assert status(qa6(with_slopes("sample_json.ok_small", (5.3,) * 3))) == G.FAIL
    assert status(qa6(mod_shape(pyo3_doc(), "sample_json.ok_small", calls=99_999))) == G.NOTM


def test_literal_fuzz_and_test_floors(tmp_path):
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "a", {"fuzz_npy": {"logkw": {"seconds": 594}}})))) == G.NOTM
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "b", {"fuzz_npy": {"logkw": {"seconds": 600}}})))) == G.PASS
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "c", {"fuzz_npy": {"logkw": {"runs": 9_999}}})))) == G.NOTM
    ev = R.Evidence(win(tmp_path / "d", steps_kw={"ws": ws_log(passed=R.WORKSPACE_MIN_TESTS - 1)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM
    ev = R.Evidence(miri_ev(tmp_path / "e", ws=ws_log(passed=36, ignored=0, results=4)))
    assert status(R.qa05(ev)) == G.NOTM


def test_gate_ids_match_the_contract_and_are_documented():
    import re
    docs = (TOOLS.parents[2] / "docs" / "GATE_RESULT.md").read_text(encoding="utf-8")
    for gid in R.NAMES:
        assert re.fullmatch(r"[A-Z]{1,3}[0-9]{2,3}", gid)
        assert f"`{gid}`" in docs or "`QA01`-`QA08`" in docs


# ============================================================================================= binding of evidence
# Evidence must be bound to the commit, the tree, the platform, the check kind and the command that produced it.
# `harden` turns the hand-written fixtures above into evidence that a real runner would have written; every test below
# changes ONE fact of it and expects NOTM (never PASS) for the gates that depend on it.

WIN_T, LX_T = "x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu"
MIRIFLAGS = "-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check"
SYSTEMS = {"asan-win": "Windows", "asan-linux": "Linux", "valgrind": "Linux", "miri": "Windows", "fuzz": "Linux"}
VERSIONS = {"asan-win": {"rustc": "rustc nightly", "cargo": "cargo nightly"}, "asan-linux": {"rustc": "rustc nightly", "cargo": "cargo nightly"},
            "valgrind": {"rustc": "rustc", "cargo": "cargo", "valgrind": "valgrind-3.2"},
            "miri": {"rustc": "rustc nightly", "cargo": "cargo", "miri": "miri nightly"}, "fuzz": {"rustc": "rustc nightly", "cargo_fuzz": "cargo-fuzz 0.13"}}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def step_cmd(kind: str, name: str, extra: dict) -> tuple[list, dict]:
    ws = name == "workspace"
    if kind in ("asan-win", "asan-linux"):
        tgt = WIN_T if kind == "asan-win" else LX_T
        argv = ["cargo", "+nightly", "test", "--manifest-path", "m/Cargo.toml", *(["--workspace"] if ws else []), "--target", tgt]
        env = {"RUSTFLAGS": "-Zsanitizer=address", "ASAN_OPTIONS": "detect_leaks=" + ("0" if kind == "asan-win" else "1") + ":abort_on_error=0"}
        if kind == "asan-win":
            env["CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER"] = "pwsh -NoProfile -File t/asan-run.ps1"
        return argv, env
    if kind == "valgrind":
        flags = ["--error-exitcode=99", "--leak-check=full", "--show-leak-kinds=definite,indirect"]
        if ws:
            return (["cargo", "+stable", "test", "--manifest-path", "m/Cargo.toml", "--workspace", "--target", LX_T],
                    {"CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER": " ".join(["valgrind", *flags]), "RUSTFLAGS": ""})
        return ["/usr/bin/valgrind", *flags, "/x/exe", "t"], {}
    if kind == "miri":
        argv = ["cargo", "miri", "test", "--manifest-path", "m/Cargo.toml"] + (["-p", extra.get("crate", "mjbx-core")] if ws else [])
        return argv, {"MIRIFLAGS": MIRIFLAGS, "CARGO_TARGET_DIR": "t"}
    raise AssertionError(kind)


def fuzz_argv(name: str, seconds=600, timeout=10, dict_=True, rss=2048, extra=()) -> list:
    argv = ["cargo", "+nightly", "fuzz", "run", name, "corp", "--", f"-max_total_time={seconds}", f"-rss_limit_mb={rss}",
            f"-timeout={timeout}", "-print_final_stats=1", "-artifact_prefix=a/"]
    if dict_:
        argv.append("-dict=/d/edge.dict")
    return argv + list(extra)


def harden(d: Path, kind: str) -> Path:
    doc = json.loads((d / "evidence.json").read_text())
    doc["provenance"] = dict(PROV)
    doc["host"]["system"] = SYSTEMS[kind]
    doc["versions"] = dict(VERSIONS[kind])
    for rec in doc.get("steps", []):
        if "log" in rec:
            rec["argv"], rec["env"] = step_cmd(kind, rec["name"], doc.get("extra", {}))
            rec["log_sha256"] = _sha(d / rec["log"])
    for t in doc.get("targets", []):
        keep = [a for a in t.get("argv", []) if a == "-O"]
        t["argv"] = fuzz_argv(t["name"], extra=keep)
        t["log_sha256"] = _sha(d / t["log"])
    if doc.get("selfcheck"):
        sc = doc["selfcheck"]
        sc["argv"] = fuzz_argv("fuzz_selfcheck", seconds=300, dict_=False)
        if (d / sc["log"]).exists():
            sc["log_sha256"] = _sha(d / sc["log"])
    (d / "evidence.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


def edit(d: Path, fn) -> Path:
    doc = json.loads((d / "evidence.json").read_text())
    fn(doc)
    (d / "evidence.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


def step_of(doc, name):
    return next(s for s in doc["steps"] if s["name"] == name)


def bound_set(tmp: Path):
    """(asan-win, asan-linux, valgrind, miri, [pyo3 json], fuzz): good, bound evidence of every kind."""
    tmp.mkdir(parents=True, exist_ok=True)
    py = tmp / "p.json"
    py.write_text(json.dumps(pyo3_doc()))
    return (harden(win(tmp), "asan-win"), harden(linux_asan(tmp), "asan-linux"), harden(valgrind_ev(tmp), "valgrind"),
            harden(miri_ev(tmp), "miri"), [py], harden(fuzz_ev(tmp / "fz"), "fuzz"))


def run(tmp: Path, mutate=None, expect=EXPECT):
    """Build the document from the bound set after `mutate(dirs)`; returns {id: status}."""
    w, lx, vg, mi, py, fz = bound_set(tmp)
    if mutate:
        mutate({"win": w, "lx": lx, "vg": vg, "mi": mi, "py": py[0], "fz": fz})
    doc = R.build(w, lx, vg, mi, py, fz, expect)
    G.validate(doc)
    return {g["id"]: g["status"] for g in doc["gates"]}, doc


def only_notm(st, *ids):
    """Exactly `ids` (and the roll-up) are NOTM; nothing is PASS by accident."""
    bad = {k for k, v in st.items() if v != G.PASS}
    assert bad == set(ids) | {"QA08"}, st
    assert all(st[i] == G.NOTM for i in bad)


def test_bound_evidence_of_every_kind_passes(tmp_path):
    st, doc = run(tmp_path)
    assert set(st.values()) == {G.PASS} and G.exit_code(doc) == 0
    assert doc["inputs"]["expect:tree"] == TREE


# P1: evidence of an old commit, from a dirty tree
def test_p1_old_head_and_dirty_tree_are_notm_not_pass(tmp_path):
    def m(d):
        for k, kind in (("win", "asan-win"), ("lx", "asan-linux"), ("vg", "valgrind"), ("mi", "miri"), ("fz", "fuzz")):
            edit(d[k], lambda doc: doc["provenance"].update(git_head="fec0756" + "0" * 33, dirty=True))
        j = json.loads(d["py"].read_text())
        j["provenance"].update(git_head="fec0756" + "0" * 33, dirty=True)
        d["py"].write_text(json.dumps(j))
    st, doc = run(tmp_path, m)
    assert set(st.values()) == {G.NOTM} and G.exit_code(doc) == 1


@pytest.mark.parametrize("patch,gates", [
    ({"git_head": "0" * 40}, ("QA03",)), ({"git_head": ""}, ("QA03",)), ({"tree": "9" * 40}, ("QA03",)),
    ({"dirty": True}, ("QA03",)), ({"dirty": None}, ("QA03",)), ({"verified": False, "problems": ["changed x"]}, ("QA03",)),
])
def test_each_provenance_fact_is_checked_alone(tmp_path, patch, gates):
    st, _ = run(tmp_path, lambda d: edit(d["lx"], lambda doc: doc["provenance"].update(patch)))
    only_notm(st, *gates)


def test_a_missing_provenance_block_is_notm(tmp_path):
    st, _ = run(tmp_path, lambda d: edit(d["vg"], lambda doc: doc.pop("provenance")))
    only_notm(st, "QA04")


def test_an_unknown_expected_head_is_notm_everywhere(tmp_path):
    st, _ = run(tmp_path, expect=R.Expect("", ""))
    assert set(st.values()) == {G.NOTM}


# P2: evidence of another platform or check kind
def test_p2_linux_asan_evidence_offered_as_windows_is_notm(tmp_path):
    w, lx, vg, mi, py, fz = bound_set(tmp_path)
    doc = R.build(lx, lx, vg, mi, py, fz, EXPECT)
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["QA01"] == G.NOTM and st["QA02"] == G.NOTM and st["QA08"] == G.NOTM


def test_right_check_on_the_wrong_platform_is_notm(tmp_path):
    st, _ = run(tmp_path, lambda d: edit(d["win"], lambda doc: doc["host"].update(system="Linux")))
    only_notm(st, "QA01", "QA02")
    st, _ = run(tmp_path / "b", lambda d: edit(d["lx"], lambda doc: doc["host"].update(system="Windows")))
    only_notm(st, "QA03")


def test_a_missing_tool_version_is_notm(tmp_path):
    st, _ = run(tmp_path, lambda d: edit(d["mi"], lambda doc: doc["versions"].pop("miri")))
    only_notm(st, "QA05")
    st, _ = run(tmp_path / "b", lambda d: edit(d["fz"], lambda doc: doc["versions"].update(cargo_fuzz="unavailable (x)")))
    only_notm(st, "QA07")


# P3: Miri of another crate
@pytest.mark.parametrize("fn", [
    lambda doc: step_of(doc, "workspace").update(argv=step_cmd("miri", "workspace", {"crate": "mjbx-sample"})[0]),
    lambda doc: step_of(doc, "workspace").update(argv=["cargo", "miri", "test", "--manifest-path", "m"]),
    lambda doc: step_of(doc, "workspace")["argv"].append("--workspace"),
    lambda doc: step_of(doc, "workspace")["env"].update(MIRIFLAGS=""),
    lambda doc: doc["extra"].update(crate="mjbx-sample"),
])
def test_p3_miri_command_must_match_the_crate_the_evidence_names(tmp_path, fn):
    st, _ = run(tmp_path, lambda d: edit(d["mi"], fn))
    only_notm(st, "QA05") if st["QA05"] == G.NOTM else pytest.fail(str(st))


# P4: fuzz command lines
@pytest.mark.parametrize("what", ["no_dict", "timeout0", "no_timeout", "short", "rss0", "wrong_target", "selfcheck_short"])
def test_p4_fuzz_command_line_must_have_the_required_shape(tmp_path, what):
    def fn(doc):
        t = doc["targets"][0]
        if what == "no_dict":
            t["argv"] = fuzz_argv(t["name"], dict_=False)
        elif what == "timeout0":
            t["argv"] = fuzz_argv(t["name"], timeout=0)
        elif what == "no_timeout":
            t["argv"] = [a for a in t["argv"] if not a.startswith("-timeout")]
        elif what == "short":
            t["argv"] = fuzz_argv(t["name"], seconds=599)
        elif what == "rss0":
            t["argv"] = fuzz_argv(t["name"], rss=0)
        elif what == "wrong_target":
            t["argv"] = fuzz_argv("fuzz_npz_clip")
        else:
            doc["selfcheck"]["argv"] = fuzz_argv("fuzz_selfcheck", seconds=120, dict_=False)
    st, _ = run(tmp_path, lambda d: edit(d["fz"], fn))
    only_notm(st, "QA07")


# P5: PyO3 numbers of another wheel
@pytest.mark.parametrize("patch", [
    {"git_head": "0" * 40}, {"tree": "9" * 40}, {"dirty": True}, {"sha256": "d" * 64}, {"native_matches_wheel": False},
    {"readable": False}, {"verified": False}])
def test_p5_the_wheel_must_be_the_one_built_at_the_expected_head(tmp_path, patch):
    def m(d):
        j = json.loads(d["py"].read_text())
        j["module"]["wheel"].update(patch)
        d["py"].write_text(json.dumps(j))
    st, _ = run(tmp_path, m)
    only_notm(st, "QA06")


def test_p5_no_wheel_record_is_notm(tmp_path):
    def m(d):
        j = json.loads(d["py"].read_text())
        j["module"].pop("wheel")
        d["py"].write_text(json.dumps(j))
    only_notm(run(tmp_path, m)[0], "QA06")


def test_pyo3_harness_provenance_is_checked_too(tmp_path):
    def m(d):
        j = json.loads(d["py"].read_text())
        j["provenance"]["dirty"] = True
        d["py"].write_text(json.dumps(j))
    only_notm(run(tmp_path, m)[0], "QA06")


# P6: logs
def test_p6_a_log_path_that_leaves_the_evidence_directory_is_notm(tmp_path):
    def m(d):
        (d["win"].parent / "outside.log").write_text(CLEAN)
        edit(d["win"], lambda doc: step_of(doc, "selfcheck.clean").update(log="../outside.log", log_sha256=_sha(d["win"].parent / "outside.log")))
    only_notm(run(tmp_path, m)[0], "QA01", "QA02")


def test_a_log_that_changed_after_the_run_is_notm(tmp_path):
    def m(d):
        (d["vg"] / "workspace.log").write_text(vg_ws_log() + "\n")
    only_notm(run(tmp_path, m)[0], "QA04")


def test_a_log_without_a_recorded_hash_is_notm(tmp_path):
    only_notm(run(tmp_path, lambda d: edit(d["lx"], lambda doc: step_of(doc, "workspace").pop("log_sha256")))[0], "QA03")


def test_a_fuzz_target_log_that_changed_is_notm(tmp_path):
    def m(d):
        (d["fz"] / "fuzz_npy.log").write_text(fuzz_log(runs=999_999_999))
    only_notm(run(tmp_path, m)[0], "QA07")


# P7: empty and zero-test evidence stays NOTM
def test_p7_empty_json_and_zero_tests_stay_notm(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "evidence.json").write_text("{}")
    assert status(R.qa01(R.Evidence(tmp_path / "e"))) == G.NOTM
    def m(d):
        (d["win"] / "workspace.log").write_text("running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored\n")
        edit(d["win"], lambda doc: step_of(doc, "workspace").update(log_sha256=_sha(d["win"] / "workspace.log")))
    st, _ = run(tmp_path / "z", m)
    assert st["QA02"] == G.NOTM


# P8: a missing fuzz selfcheck log is a NOTM document, not a traceback
def test_p8_a_missing_fuzz_selfcheck_log_is_notm(tmp_path):
    ev = fuzz_ev(tmp_path / "f")
    (ev / "fuzz_selfcheck.log").unlink()
    g = R.qa07(R.Evidence(ev))
    assert status(g) == G.NOTM and "selfcheck" in g["detail"]["reason"]
    st, doc = run(tmp_path / "g", lambda d: (d["fz"] / "fuzz_selfcheck.log").unlink())
    only_notm(st, "QA07")
    G.validate(doc)


# P9: the sanitizer workspace command
@pytest.mark.parametrize("kind,key,fn", [
    ("win", "asan-win", lambda doc: step_of(doc, "workspace").update(argv=["cargo", "test", "-p", "mjbx-core", "--target", WIN_T])),
    ("lx", "asan-linux", lambda doc: step_of(doc, "workspace").update(argv=["cargo", "test", "-p", "mjbx-core", "--target", LX_T])),
    ("vg", "valgrind", lambda doc: step_of(doc, "workspace").update(argv=["cargo", "test", "-p", "mjbx-core", "--target", LX_T])),
    ("win", "asan-win", lambda doc: step_of(doc, "workspace")["env"].update(RUSTFLAGS="")),
    ("win", "asan-win", lambda doc: step_of(doc, "workspace")["env"].pop("CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER")),
    ("lx", "asan-linux", lambda doc: step_of(doc, "workspace")["env"].update(ASAN_OPTIONS="detect_leaks=0")),
    ("lx", "asan-linux", lambda doc: step_of(doc, "workspace").update(argv=["cargo", "test", "--workspace", "--target", WIN_T])),
    ("vg", "valgrind", lambda doc: step_of(doc, "workspace")["env"].update(CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="valgrind")),
    ("vg", "valgrind", lambda doc: step_of(doc, "workspace")["env"].update(RUSTFLAGS="-Zsanitizer=address")),
    ("vg", "valgrind", lambda doc: step_of(doc, "selfcheck.heap_overflow").update(argv=["/x/exe", "t"])),
    ("win", "asan-win", lambda doc: step_of(doc, "selfcheck.heap_overflow")["env"].update(RUSTFLAGS="")),
])
def test_p9_the_workspace_and_selfcheck_commands_must_be_the_instrumented_ones(tmp_path, kind, key, fn):
    st, _ = run(tmp_path, lambda d: edit(d[kind], fn))
    ids = {"win": ("QA01", "QA02"), "lx": ("QA03",), "vg": ("QA04",)}[kind]
    only_notm(st, *ids)


# the tree id is read from git when it is not given
def test_default_expect_reads_head_and_tree_of_this_checkout():
    e = R.default_expect()
    assert (not e.head) or (len(e.head) == 40 and len(e.tree) == 40)


def test_d8_prov_collects_head_tree_and_dirty_flag_of_a_git_checkout(tmp_path):
    import subprocess
    import d8_prov
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t", *a], check=True,
                       capture_output=True)
    git("init", "-q")
    (tmp_path / "a.txt").write_bytes(b"one\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    p = d8_prov.collect(tmp_path)
    assert p["source"] == "git" and len(p["git_head"]) == 40 and len(p["tree"]) == 40 and p["dirty"] is False and p["verified"]
    (tmp_path / "a.txt").write_bytes(b"two\n")
    assert d8_prov.collect(tmp_path)["dirty"] is True
    git("checkout", "a.txt")
    (tmp_path / "new.txt").write_text("untracked\n")
    assert d8_prov.collect(tmp_path)["dirty"] is True


def test_d8_prov_source_file_detects_a_stale_or_edited_copy(tmp_path):
    import shutil
    import subprocess
    import d8_prov
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    def git(*a):
        subprocess.run(["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t", *a], check=True, capture_output=True)
    git("init", "-q")
    (src / "a.txt").write_bytes(b"one\n")
    (src / "b.txt").write_bytes(b"two\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    d8_prov.write_source(src, src / ".d8_source.json")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))
    p = d8_prov.collect(dst)
    assert p["source"] == "source-file" and p["verified"] and not p["dirty"] and p["git_head"] == d8_prov.from_git(src)["git_head"]
    (dst / "stale.rs").write_text("old\n")
    assert d8_prov.collect(dst)["verified"] is False
    (dst / "stale.rs").unlink()
    (dst / "a.txt").write_bytes(b"edited\n")
    p = d8_prov.collect(dst)
    assert p["verified"] is False and "changed a.txt" in p["problems"]
    (dst / "a.txt").write_bytes(b"one\r\n")  # line endings are normalised like git does
    assert d8_prov.collect(dst)["verified"] is True


# --------------------------------------------------------------------------------------------- remaining MINOR items

def test_qa04_selfcheck_needs_exit_code_99_not_just_any_failure(tmp_path):
    """A mutant that drops `exit == 99` survived the first audit: another failing exit with the right text is not a detection."""
    for code in (1, 101, 23):
        ev = valgrind_ev(tmp_path / str(code), override={"selfcheck.heap_overflow": (code, VG_READ), "selfcheck.use_after_free": (code, VG_READ),
                                                        "selfcheck.memory_leak": (code, VG_LEAK)})
        g = R.qa04(R.Evidence(ev))
        assert status(g) == G.FAIL and len(g["detail"]["blind_to"]) == 3, code


def test_workspace_floor_sits_close_to_the_real_count(tmp_path):
    assert R.WORKSPACE_MIN_TESTS == 430
    ev = R.Evidence(win(tmp_path / "a", steps_kw={"ws": ws_log(passed=429)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM
    ev = R.Evidence(win(tmp_path / "b", steps_kw={"ws": ws_log(passed=430)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.PASS


def test_qa07_states_what_the_fuzzing_cannot_reach(tmp_path):
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path)))
    d = g["detail"]
    assert status(g) == G.PASS and len(d["known_limits"]) >= 3 and d["max_len"]["fuzz_npy"] == 4096
    assert d["seeds"]["fuzz_npy"] == 4
    g = R.qa07(R.Evidence(fuzz_ev(tmp_path / "b", argv_extra=("-max_len=65536",))))
    assert g["detail"]["max_len"]["fuzz_npy"] == 65536


def test_required_shapes_include_the_exit_1_shape_and_the_internal_error():
    assert "blender_run.err_data_exit1" in R.REQUIRED_SHAPES and "_selftest_panic.internal_error" in R.REQUIRED_SHAPES


def test_a_document_of_another_check_kind_is_notm_even_when_everything_else_fits(tmp_path):
    """Only the `check` field is wrong: platform, versions, commands and hashes all fit the kind that is asked for."""
    st, _ = run(tmp_path, lambda d: edit(d["win"], lambda doc: doc.update(check="asan-linux")))
    only_notm(st, "QA01", "QA02")
    st, _ = run(tmp_path / "b", lambda d: edit(d["fz"], lambda doc: doc.update(check="valgrind")))
    only_notm(st, "QA07")


@pytest.mark.parametrize("patch", [{"check": "fuzz"}, {"schema": "d8-evidence/2"}, {"check": ""}])
def test_a_pyo3_document_of_another_schema_or_check_is_notm(tmp_path, patch):
    def m(d):
        j = json.loads(d["py"].read_text())
        j.update(patch)
        d["py"].write_text(json.dumps(j))
    only_notm(run(tmp_path, m)[0], "QA06")


def test_empty_expected_and_recorded_heads_never_match(tmp_path):
    """Both guards (`expect.head` and the recorded head) are needed in turn: no head on either side is NOTM."""
    st, _ = run(tmp_path, lambda d: edit(d["lx"], lambda doc: doc["provenance"].update(git_head="")), expect=R.Expect("", ""))
    assert set(st.values()) == {G.NOTM}


def test_miri_of_another_listed_crate_than_the_evidence_names_is_notm(tmp_path, monkeypatch):
    """With two crates on the pure-Rust list, `-p` must still name the crate the evidence claims (here: it does not)."""
    monkeypatch.setattr(R, "MIRI_CRATES", ("mjbx-core", "mjbx-io"))
    def m(d):
        def fn(doc):
            argv = step_of(doc, "workspace")["argv"]
            argv[argv.index("-p") + 1] = "mjbx-io"
        edit(d["mi"], fn)
    only_notm(run(tmp_path, m)[0], "QA05")


def test_the_commands_the_fuzz_runner_really_builds_satisfy_the_report(tmp_path):
    """The report's argv rules and run_fuzz.py must agree: the real selfcheck and target commands are bound."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_fuzz_under_test", Path(R.__file__).resolve().parent.parent / "fuzz" / "run_fuzz.py")
    rf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rf)
    sc = rf.selfcheck_argv(["+nightly"], tmp_path / "c", 300, tmp_path / "a")
    assert R._fuzz_argv_problem("fuzz_selfcheck", sc, R.FUZZ_SELFCHECK_SECONDS) is None
    tg = rf.target_argv(["+nightly"], "fuzz_mjcf_xml", tmp_path / "c", 600, tmp_path / "a", "x.dict")
    assert R._fuzz_argv_problem("fuzz_mjcf_xml", tg, R.FUZZ_REQUESTED_SECONDS) is None
    assert any(a.startswith("-dict=") for a in tg)


def test_d8_prov_covers_the_sibling_fixtures_the_rust_tests_include(tmp_path):
    import shutil
    import subprocess
    import d8_prov
    mods = tmp_path / "src" / "modules"
    (mods / "mjbx").mkdir(parents=True)
    (mods / "physanim").mkdir()
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path / "src"), "-c", "user.name=t", "-c", "user.email=t", *a], check=True, capture_output=True)
    git("init", "-q")
    (mods / "mjbx" / "a.txt").write_bytes(b"one\n")
    (mods / "physanim" / "golden.json").write_bytes(b"{}\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    root = mods / "mjbx"
    (mods / "physanim" / "golden.json").write_bytes(b"{1}\n")
    assert d8_prov.collect(root)["dirty"] is True  # a modified fixture outside modules/mjbx counts
    git("checkout", "modules/physanim/golden.json")
    d8_prov.write_source(root, root / ".d8_source.json")
    dst = tmp_path / "dst" / "modules"
    shutil.copytree(mods, dst, ignore=shutil.ignore_patterns(".git"))
    p = d8_prov.collect(dst / "mjbx")
    assert p["source"] == "source-file" and p["verified"] is True
    (dst / "physanim" / "golden.json").write_bytes(b"{2}\n")
    p = d8_prov.collect(dst / "mjbx")
    assert p["verified"] is False and any("golden.json" in x for x in p["problems"])


def _fake_native():
    return SimpleNamespace(sample_json=lambda *a: "{", blender_run=lambda *a: (0, "", ""), _selftest_panic=lambda: None,
                           MjbxError=ValueError, SchemaError=ValueError, SamplerError=KeyError, InternalError=RuntimeError)


def test_the_harness_records_21_ordered_points_and_every_selfcheck_runs():
    sys.path.insert(0, str(TOOLS))
    import pyo3_rss_gate as P
    nat = _fake_native()
    mod = SimpleNamespace()
    sh = next(s for s in P.build_shapes(nat) if s.name == "sample_json.ok_small")
    rec = P.run_shape(sh, mod, nat, 1000, 10, 20)
    xs = [p["n"] for p in rec["samples"]]
    assert len(xs) == 21 and xs[0] == 0 and xs[-1] == 1000 and xs == sorted(set(xs))
    assert all(p["private"] > 0 and p["rss"] > 0 for p in rec["samples"])
    assert rec["private_delta"] == rec["samples"][-1]["private"] - rec["samples"][0]["private"]
    assert rec["gc_objects_delta"] <= R.GC_OBJECTS_LIMIT, "sampling the memory must not add objects the collector knows"
    big = P.run_shape(sh, mod, nat, 2000, 10, 20)  # more samples than the old two: the object count must not grow with them
    assert big["gc_objects_delta"] <= R.GC_OBJECTS_LIMIT
    assert P.SELFCHECKS == ("selfcheck.rss_leak", "selfcheck.rss_leak_small", "selfcheck.refcount_leak", "selfcheck.noise_bimodal")
    assert set(P.SELFCHECKS) == set(R.REQUIRED_SELFCHECKS)
    for kind in P.SELFCHECKS:
        r = P.run_selfcheck(kind, mod, nat, 400, 10, 20)
        assert r["name"] == kind and len(r["samples"]) == 21
    assert P.SELFCHECK_SMALL_LEAK_BYTES == 12 and P.DEFAULT_SAMPLES == 20 and P.DEFAULT_REPS == 3
    assert R.MIN_POINTS == P.DEFAULT_SAMPLES + 1 and R.MIN_REPS == P.DEFAULT_REPS


def test_the_small_leak_selfcheck_leaks_12_bytes_per_call_not_a_malloc_chunk():
    sys.path.insert(0, str(TOOLS))
    import pyo3_rss_gate as P
    rec = P.run_selfcheck("selfcheck.rss_leak_small", SimpleNamespace(), _fake_native(), 40_000, 100, 20)
    xs = [float(p["n"]) for p in rec["samples"]]
    ys = [float(p["private"]) for p in rec["samples"]]
    slope = R.theil_sen(xs, ys)
    assert 11.0 <= slope <= 13.0, slope
