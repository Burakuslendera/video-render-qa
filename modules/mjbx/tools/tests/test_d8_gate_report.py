"""Tests of ``d8_gate_report.py``: every verdict path of QA01-QA08, and above all the NOTM paths.

The evidence directories are written here by hand, so each test states which fact makes the verdict.
A gate that cannot be measured must be NOTM and never PASS; a tool that does not see its selfcheck bug must be FAIL.
"""
import copy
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

def shape(name, fn=None, **kw):
    s = {"name": name, "function": fn or name.split(".")[0], "kind": "ok", "expect": "x", "calls": 100_000, "warmup": 2000, "arg_bytes": 1,
         "seconds": 1.0, "rss_before": 1, "rss_after": 2, "rss_delta": 4096, "rss_second_half_delta": 0, "private_delta": 0,
         "private_second_half_delta": 0, "refcount_tracked": 12, "refcount_changes": {}, "refcount_delta": 0, "gc_objects_delta": 0}
    s.update(kw)
    return s


def pyo3_doc():
    return {"schema": "d8-evidence/1", "check": "pyo3_rss", "host": {"system": "Windows", "python": "3.13"},
            "module": {"file": "_native.pyd", "sha256": "0" * 64, "version": "0.1.0", "from_module_dir": True,
                       "functions": ["_selftest_panic", "blender_run", "sample_json"]},
            "params": {"calls": 100_000, "warmup": 2000, "selfcheck_leak_bytes_per_call": 16},
            "all_shapes": list(R.REQUIRED_SHAPES), "shapes": [shape(n) for n in R.REQUIRED_SHAPES],
            "selfchecks": [shape("selfcheck.rss_leak", "(injected)", rss_delta=3_000_000, private_delta=3_000_000),
                           shape("selfcheck.refcount_leak", "(injected)", refcount_delta=100_000)], "errors": []}


def qa6(doc):
    return R.qa06([doc], [])


def mod_shape(doc, name, **kw):
    d = copy.deepcopy(doc)
    for s in d["shapes"]:
        if s["name"] == name:
            s.update(kw)
    return d


def test_qa06_passes(tmp_path):
    g = qa6(pyo3_doc())
    assert status(g) == G.PASS and g["value"] == 4096 and g["detail"]["runs"][0]["shapes"] == len(R.REQUIRED_SHAPES)


def test_qa06_no_input_is_notm():
    assert status(R.qa06([], [])) == G.NOTM
    assert status(R.qa06([], ["x.json: ValueError"])) == G.NOTM


def test_qa06_threshold_boundary_is_one_mib_inclusive():
    d = pyo3_doc()
    assert status(qa6(mod_shape(d, "sample_json.ok_small", rss_delta=R.RSS_LIMIT))) == G.PASS
    assert status(qa6(mod_shape(d, "sample_json.ok_small", rss_delta=R.RSS_LIMIT + 1))) == G.FAIL
    assert status(qa6(mod_shape(d, "sample_json.ok_small", private_delta=R.RSS_LIMIT + 1))) == G.FAIL


def test_qa06_second_half_slope_is_judged():
    d = pyo3_doc()
    assert status(qa6(mod_shape(d, "blender_run.ok_help", rss_second_half_delta=R.SECOND_HALF_LIMIT))) == G.PASS
    assert status(qa6(mod_shape(d, "blender_run.ok_help", rss_second_half_delta=R.SECOND_HALF_LIMIT + 1))) == G.FAIL


def test_qa06_refcount_drift_of_one_is_fail_even_when_rss_is_flat():
    d = mod_shape(pyo3_doc(), "sample_json.err_not_json", refcount_delta=1, refcount_changes={"SchemaError": 1})
    assert status(qa6(d)) == G.FAIL


def test_qa06_error_path_leak_is_fail():
    d = mod_shape(pyo3_doc(), "sample_json.err_sampler_refuses", rss_delta=6_400_000)
    g = qa6(d)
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


def test_qa06_harness_selfcheck_that_sees_no_leak_is_notm():
    d = pyo3_doc()
    d["selfchecks"][0]["rss_delta"] = 1000
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["selfchecks"][1]["refcount_delta"] = 0
    assert status(qa6(d)) == G.NOTM
    d = pyo3_doc()
    d["selfchecks"] = []
    assert status(qa6(d)) == G.NOTM


def test_qa06_a_shape_that_did_not_run_is_notm():
    d = pyo3_doc()
    d["errors"] = [{"shape": "sample_json.ok_small", "exit": 1}]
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
    good, bad = pyo3_doc(), mod_shape(pyo3_doc(), "sample_json.ok_small", rss_delta=R.RSS_LIMIT + 1)
    assert status(R.qa06([good, good], [])) == G.PASS
    assert status(R.qa06([good, bad], [])) == G.FAIL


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
    doc = R.build(None, None, None, None, [], None)
    G.validate(doc)
    assert [g["id"] for g in doc["gates"]] == [f"QA0{i}" for i in range(1, 9)]
    assert all(g["status"] == G.NOTM and g["value"] is None for g in doc["gates"])
    assert G.exit_code(doc) == 1


def test_full_good_input_exits_0(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps(pyo3_doc()))
    doc = R.build(win(tmp_path), linux_asan(tmp_path), valgrind_ev(tmp_path), miri_ev(tmp_path), [tmp_path / "p.json"], fuzz_ev(tmp_path / "fz"))
    G.validate(doc)
    assert [g["status"] for g in doc["gates"]] == [G.PASS] * 8
    assert G.exit_code(doc) == 0
    assert len(doc["inputs"]) == 6


def test_one_missing_input_makes_the_exit_code_1(tmp_path):
    (tmp_path / "p.json").write_text(json.dumps(pyo3_doc()))
    doc = R.build(win(tmp_path), linux_asan(tmp_path), None, miri_ev(tmp_path), [tmp_path / "p.json"], fuzz_ev(tmp_path / "fz"))
    st = {g["id"]: g["status"] for g in doc["gates"]}
    assert st["QA04"] == G.NOTM and st["QA08"] == G.NOTM and G.exit_code(doc) == 1


def test_cli_writes_the_document_and_returns_1_without_evidence(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert R.main(["--out", str(out)]) == 1
    assert G.read(out)["gates"][0]["id"] == "QA01"


def test_cli_unreadable_pyo3_file_is_notm(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text("{nope")
    doc = R.build(None, None, None, None, [bad], None)
    assert doc["gates"][5]["status"] == G.NOTM


def test_owner_fixed_numbers_are_literal():
    """The numbers fixed by the owner must not move without this test changing."""
    assert R.RSS_LIMIT == 1_048_576 and R.MIN_CALLS == 100_000
    assert 590 <= R.FUZZ_SECONDS <= 600 and len(R.REQUIRED_TARGETS) == 7
    assert R.MIRI_CRATES == ("mjbx-core",)
    assert R.MIRI_MIN_TESTS >= 37 and R.WORKSPACE_MIN_TESTS >= 400 and R.SECOND_HALF_LIMIT <= 262_144


def test_literal_rss_boundaries():
    d = pyo3_doc()
    assert status(qa6(mod_shape(d, "sample_json.ok_small", rss_delta=1_048_576))) == G.PASS
    assert status(qa6(mod_shape(d, "sample_json.ok_small", rss_delta=1_048_577))) == G.FAIL
    assert status(qa6(mod_shape(d, "sample_json.ok_small", private_delta=1_048_577))) == G.FAIL
    assert status(qa6(mod_shape(d, "sample_json.ok_small", calls=99_999))) == G.NOTM


def test_literal_fuzz_and_test_floors(tmp_path):
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "a", {"fuzz_npy": {"logkw": {"seconds": 594}}})))) == G.NOTM
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "b", {"fuzz_npy": {"logkw": {"seconds": 600}}})))) == G.PASS
    assert status(R.qa07(R.Evidence(fuzz_ev(tmp_path / "c", {"fuzz_npy": {"logkw": {"runs": 9_999}}})))) == G.NOTM
    ev = R.Evidence(win(tmp_path / "d", steps_kw={"ws": ws_log(passed=399)}))
    assert status(R.qa02(ev, R.qa01(ev))) == G.NOTM
    ev = R.Evidence(miri_ev(tmp_path / "e", ws=ws_log(passed=36, ignored=0, results=4)))
    assert status(R.qa05(ev)) == G.NOTM


def test_gate_ids_match_the_contract_and_are_documented():
    import re
    docs = (TOOLS.parents[2] / "docs" / "GATE_RESULT.md").read_text(encoding="utf-8")
    for gid in R.NAMES:
        assert re.fullmatch(r"[A-Z]{1,3}[0-9]{2,3}", gid)
        assert f"`{gid}`" in docs or "`QA01`-`QA08`" in docs
