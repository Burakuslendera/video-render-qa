#!/usr/bin/env python3
"""d8_gate_report.py: QA01-QA08 of package D8 as one ``gate-result/1`` document.

    python -I d8_gate_report.py --out report.json [--asan-win <dir>] [--asan-linux <dir>] [--valgrind <dir>]
                                [--miri <dir>] [--pyo3 <evidence.json> ...] [--fuzz <dir>]
                                [--expect-head <sha>] [--expect-tree <sha>]

The evidence comes from ``d8_san.py`` (one directory per check), ``pyo3_rss_gate.py`` (one JSON per platform) and
``fuzz/run_fuzz.py`` (one directory). Every verdict of the package is made here and nowhere else.

Rules:

* A gate that applies and cannot be measured is NOTM, never PASS: a missing input, a failed preflight (no runtime, no
  nightly, no Valgrind), a skipped or timed-out step, a test count below its floor, a missing call shape.
* A tool that was not shown to see the bug class is blind: its selfcheck is part of the verdict. Selfcheck missing or not
  run is NOTM; selfcheck run and not reported is FAIL (the tool cannot see the bug); the workspace gate that depends on a
  selfcheck is NOTM unless the selfcheck gate is PASS.
* A sanitizer, Valgrind, Miri or fuzz finding in the workspace run is FAIL.
* ``null`` (not 0.0) is the value of a measurement that was not made.
* Evidence is bound to what it measured. Every record carries a provenance block (git head, tree id, dirty flag), the
  check kind and platform, tool versions, the exact argv and the relevant environment of every step, and the sha256 of
  every log; a PyO3 record also carries the wheel sha256 and the head the wheel was built from. Evidence from another
  commit, a dirty tree, an unverified copy, another platform or check, a command line of the wrong shape (no
  ``--workspace``, another crate under Miri, no ``-dict``, ``-timeout=0``, a short run), a log that changed or lies outside
  its directory, or another wheel is NOTM, never PASS. ``--expect-head`` defaults to the HEAD of this checkout.

Exit code 0 only when the document verdict is PASS or WARN (``gates.exit_code``); NOTM exits 1.

Gate ids (``docs/GATE_RESULT.md``): QA01 Windows ASan selfcheck, QA02 Windows ASan workspace, QA03 Linux ASan + LSan,
QA04 Linux Valgrind, QA05 Miri on a pure-Rust crate, QA06 PyO3 boundary growth, QA07 fuzzing, QA08 all of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "python" / "src"))
from render_qa import gates as G  # noqa: E402

TOOL = "d8_gate_report"
TOOL_VERSION = "1"

# ------------------------------------------------------------------------------------------------ thresholds
WORKSPACE_MIN_TESTS = 430        # cargo test --workspace runs 435 (Linux) / 436 (Windows) at D8; a margin of 5 for a test that is
                                 # removed on purpose, so that a crate of ~35 tests cannot drop out silently
VALGRIND_MIN_PROCESSES = 12      # test executables that valgrind summarised in the workspace run
MIRI_MIN_TESTS = 37              # mjbx-core has 38 integration tests; Miri must run at least 37
MIRI_CRATES = ("mjbx-core",)     # crates that are pure Rust and may be judged by Miri
RSS_LIMIT = 1_048_576            # 1 MiB over 100 000 calls
SECOND_HALF_LIMIT = 262_144      # 256 KiB over the second 50 000 calls, as a slope: 5.24 B/call
HALF_SLOPE_LIMIT = SECOND_HALF_LIMIT / 50_000
WHOLE_SLOPE_LIMIT = RSS_LIMIT / 100_000   # 1 MiB over 100 000 calls, as a slope: 10.49 B/call
MIN_POINTS = 21                  # memory points per run (20 blocks + the start); a slope from two points is noise
MIN_REPS = 3                     # independent runs per shape; FAIL needs all of them, a mixed result is NOT MEASURED
GC_OBJECTS_LIMIT = 50            # objects the collector knows, after gc.collect (noise of the interpreter itself)
MIN_CALLS = 100_000
REQUIRED_SELFCHECKS = ("selfcheck.rss_leak", "selfcheck.rss_leak_small", "selfcheck.refcount_leak", "selfcheck.noise_bimodal")
MIN_WARMUP = 1_000
FUZZ_SECONDS = 595               # libFuzzer reports whole seconds; 600 requested
FUZZ_MIN_RUNS = 10_000
FUZZ_MAX_RSS_MB = 2048
FUZZ_REQUESTED_SECONDS = 600     # -max_total_time of every target
FUZZ_SELFCHECK_SECONDS = 300     # -max_total_time of the planted-bug run: it was found after ~113 s, so 300 s is headroom
FUZZ_DEFAULT_MAX_LEN = 4096      # libFuzzer's default when -max_len is not given (and no longer seed)
REQUIRED_TARGETS = ("fuzz_npy", "fuzz_npz_clip", "fuzz_mjcf_xml", "fuzz_scene_digest", "fuzz_sample_request",
                    "fuzz_blender_schemas", "fuzz_core_primitives")
REQUIRED_SHAPES = (
    "sample_json.ok_small", "sample_json.ok_large", "sample_json.err_not_json", "sample_json.err_not_json_8kb",
    "sample_json.err_unknown_field", "sample_json.err_sampler_refuses", "sample_json.err_wrong_type",
    "sample_json.err_surrogate", "sample_json.err_no_argument", "blender_run.ok_help", "blender_run.ok_large_args",
    "blender_run.err_usage_exit2", "blender_run.err_io_exit3", "blender_run.err_data_exit1", "blender_run.err_panic_exit4",
    "blender_run.err_str_instead_of_list", "blender_run.err_item_not_str", "blender_run.err_no_argument",
    "_selftest_panic.internal_error")
SAN_CLASSES = {  # class -> (selfcheck test, marker that the tool must print)
    "asan-win": {"heap_overflow": "AddressSanitizer: heap-buffer-overflow", "stack_overflow": "AddressSanitizer: stack-buffer-overflow",
                 "use_after_free": "AddressSanitizer: heap-use-after-free"},
    "asan-linux": {"heap_overflow": "AddressSanitizer: heap-buffer-overflow", "stack_overflow": "AddressSanitizer: stack-buffer-overflow",
                   "use_after_free": "AddressSanitizer: heap-use-after-free", "memory_leak": "LeakSanitizer: detected memory leaks"},
    "valgrind": {"heap_overflow": "Invalid read of size", "use_after_free": "Invalid read of size", "memory_leak": "definitely lost:"},
    "miri": {"ub_out_of_bounds": "Undefined Behavior", "ub_use_after_free": "Undefined Behavior", "ub_aliasing": "Undefined Behavior"},
}
FILE_LINE = {"asan-win": r"asan_selfcheck[\\/]src[\\/]lib\.rs:\d+", "asan-linux": r"asan_selfcheck/src/lib\.rs:\d+"}

NAMES = {
    "QA01": "Windows AddressSanitizer selfcheck reports heap, stack and use-after-free",
    "QA02": "Windows AddressSanitizer workspace run is clean",
    "QA03": "Linux AddressSanitizer and LeakSanitizer: selfcheck and workspace run",
    "QA04": "Linux Valgrind: selfcheck and workspace run",
    "QA05": "Miri on a pure-Rust crate: selfcheck and run",
    "QA06": "PyO3 boundary: 100000 calls per shape grow private memory by at most 1 MiB (Theil-Sen slope), refcount drift 0",
    "QA07": "Fuzzing: 10 minutes per target, no crash, out-of-memory or timeout",
    "QA08": "All of QA01-QA07 measured and PASS",
}


# ------------------------------------------------------------------------------------------------ evidence access

class Evidence:
    """A ``d8-evidence/1`` directory written by ``d8_san.py`` (steps with logs) or ``run_fuzz.py`` (targets)."""

    def __init__(self, path: Path | None):
        self.path = path
        self.doc: dict[str, Any] | None = None
        self.error = ""
        if path is None:
            self.error = "no evidence given"
            return
        f = path / "evidence.json"
        try:
            self.doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.error = f"cannot read {f.name}: {type(exc).__name__}"
            return
        if not isinstance(self.doc, dict) or self.doc.get("schema") != "d8-evidence/1":
            self.error = "not a d8-evidence/1 document"
            self.doc = None

    @property
    def ok(self) -> bool:
        return self.doc is not None

    def step(self, name: str) -> dict | None:
        for s in (self.doc or {}).get("steps", []):
            if s.get("name") == name:
                return s
        return None

    def log_path(self, rel: Any) -> Path | None:
        """The log file ``rel`` of this evidence, or None when it lies outside the evidence directory."""
        try:
            base = self.path.resolve()  # type: ignore[union-attr]
            p = (base / rel).resolve()
        except (OSError, TypeError, ValueError, AttributeError):
            return None
        return p if base in p.parents else None

    def text(self, rec: dict) -> str | None:
        try:
            p = self.log_path(rec["log"])
            return p.read_text(encoding="utf-8", errors="replace") if p else None
        except (OSError, KeyError, TypeError):
            return None


def _gate(gid: str, status: str, value: Any = None, threshold: str | None = None, detail: dict | None = None,
          lesson: str | None = "D8") -> dict:
    return G.make_gate(gid, NAMES[gid], status, value, threshold, lesson, detail or {})


def _notm(gid: str, why: str, threshold: str | None = None, **detail: Any) -> dict:
    return _gate(gid, G.NOTM, None, threshold, {"reason": why, **detail})


# ------------------------------------------------------------------------------------------------ log parsing

_RESULT = re.compile(r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored")


def cargo_totals(text: str) -> dict[str, int]:
    """Sum of every ``test result:`` line of a ``cargo test`` log."""
    t = {"passed": 0, "failed": 0, "ignored": 0, "results": 0, "not_ok": 0}
    for m in _RESULT.finditer(text):
        t["results"] += 1
        t["passed"] += int(m.group(2))
        t["failed"] += int(m.group(3))
        t["ignored"] += int(m.group(4))
        if m.group(1) != "ok":
            t["not_ok"] += 1
    return t


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def valgrind_totals(text: str) -> dict[str, int]:
    """Sums over every valgrind summary of a log (one per process that ran under valgrind)."""
    errs = [_num(m) for m in re.findall(r"ERROR SUMMARY: ([\d,]+) errors", text)]
    definite = [_num(m) for m in re.findall(r"definitely lost: ([\d,]+) bytes", text)]
    indirect = [_num(m) for m in re.findall(r"indirectly lost: ([\d,]+) bytes", text)]
    return {"processes": len(errs), "errors": sum(errs), "definitely_lost": sum(definite), "indirectly_lost": sum(indirect)}


# ------------------------------------------------------------------------------------------------ sanitizer family

def _ran(rec: dict | None) -> str | None:
    """None when the step ran to a result; otherwise the reason it did not."""
    if rec is None:
        return "step missing"
    if "skipped" in rec:
        return f"skipped: {rec['skipped']}"
    if rec.get("timed_out"):
        return "timed out"
    if rec.get("exit") == 127:
        return "could not start"
    return None


def selfcheck_gate(gid: str, ev: Evidence, kind: str, threshold: str) -> dict:
    """The tool must report every bug class it claims to cover. Blind tool: FAIL. Not run: NOTM."""
    if not ev.ok:
        return _notm(gid, ev.error, threshold)
    pre = ev.doc["preflight"]  # type: ignore[index]
    if not pre.get("ok"):
        return _notm(gid, f"preflight: {pre.get('reason') or 'not ok'}", threshold)
    classes = SAN_CLASSES[kind]
    clean = ev.step("selfcheck.clean")
    why = _ran(clean)
    if why:
        return _notm(gid, f"clean selfcheck: {why}", threshold)
    clean_text = ev.text(clean) or ""  # type: ignore[arg-type]
    if clean["exit"] != 0 or not re.search(r"test result: ok\. 1 passed", clean_text):  # type: ignore[index]
        return _gate(gid, G.FAIL, None, threshold, {"reason": "the clean selfcheck test did not pass", "exit": clean["exit"]})  # type: ignore[index]
    caught, blind = [], []
    for cls, marker in classes.items():
        rec = ev.step(f"selfcheck.{cls}")
        why = _ran(rec)
        if why:
            return _notm(gid, f"selfcheck {cls}: {why}", threshold, caught=caught)
        text = ev.text(rec) or ""  # type: ignore[arg-type]
        ok = rec["exit"] != 0 and marker in text  # type: ignore[index]
        if ok and kind in FILE_LINE:
            ok = re.search(FILE_LINE[kind], text) is not None
        if ok and kind == "valgrind":
            ok = rec["exit"] == 99  # type: ignore[index]
            if cls == "memory_leak":
                m = re.search(r"definitely lost: ([\d,]+) bytes", text)
                ok = ok and m is not None and _num(m.group(1)) > 0
        (caught if ok else blind).append(cls)
    if blind:
        return _gate(gid, G.FAIL, len(caught), f"all {len(classes)} classes reported", {"blind_to": blind, "caught": caught})
    return _gate(gid, G.PASS, len(caught), f"all {len(classes)} classes reported", {"caught": caught})


def _selfcheck_dependency(gid: str, self_gate: dict, threshold: str) -> dict | None:
    if self_gate["status"] != G.PASS:
        return _notm(gid, f"{self_gate['id']} is {self_gate['status']}: a tool not shown to see the bug classes says nothing about a clean run",
                     threshold)
    return None


def workspace_gate(gid: str, ev: Evidence, kind: str, self_gate: dict, threshold: str) -> dict:
    dep = _selfcheck_dependency(gid, self_gate, threshold)
    if dep:
        return dep
    rec = ev.step("workspace")
    why = _ran(rec)
    if why:
        return _notm(gid, f"workspace: {why}", threshold)
    text = ev.text(rec) or ""  # type: ignore[arg-type]
    totals = cargo_totals(text)
    detail: dict[str, Any] = {**totals, "exit": rec["exit"], "seconds": rec.get("seconds")}  # type: ignore[index]
    findings = {"asan-win": ["AddressSanitizer"], "asan-linux": ["AddressSanitizer", "LeakSanitizer"], "valgrind": []}[kind]
    hits = [f for f in findings if f in text]
    if kind == "valgrind":
        vt = valgrind_totals(text)
        detail.update(vt)
        if vt["errors"] or vt["definitely_lost"] or vt["indirectly_lost"] or re.search(r"Invalid (read|write)", text):
            return _gate(gid, G.FAIL, vt["errors"] + vt["definitely_lost"] + vt["indirectly_lost"], threshold, {**detail, "reason": "valgrind reported"})
    if hits:
        return _gate(gid, G.FAIL, len(hits), threshold, {**detail, "reason": f"{hits} in the workspace log"})
    if rec["exit"] != 0 or totals["failed"] or totals["not_ok"]:  # type: ignore[index]
        return _gate(gid, G.FAIL, totals["failed"], threshold, {**detail, "reason": "tests failed or the run exited non-zero"})
    if totals["passed"] < WORKSPACE_MIN_TESTS:
        return _notm(gid, f"only {totals['passed']} tests ran (floor {WORKSPACE_MIN_TESTS})", threshold, **detail)
    if kind == "valgrind" and detail["processes"] < VALGRIND_MIN_PROCESSES:
        return _notm(gid, f"valgrind summarised {detail['processes']} processes (floor {VALGRIND_MIN_PROCESSES})", threshold, **detail)
    return _gate(gid, G.PASS, totals["passed"], threshold, detail)


def qa01(ev: Evidence) -> dict:
    return selfcheck_gate("QA01", ev, "asan-win", "heap, stack and use-after-free reported with file:line")


def _profile_clear(gid: str, ev: Evidence, thr: str, detail: dict) -> dict | None:
    """None when the user profile is shown unchanged; otherwise the FAIL or NOTM gate."""
    chk = ev.step("profile.check")
    why = _ran(chk)
    if why:
        return _notm(gid, f"profile guard: {why}", thr, **detail)
    text = ev.text(chk) or ""  # type: ignore[arg-type]
    changed = [m for m in re.findall(r"^CHANGED (miri-cache|blender-prefs)", text, re.M)]
    if changed:
        return _gate(gid, G.FAIL, len(changed), thr, {**detail, "reason": f"profile changed: {changed}"})
    if chk["exit"] not in (0, 1) or not re.search(r"^unchanged ", text, re.M):  # type: ignore[index]
        return _notm(gid, "the profile guard produced no verdict", thr, **detail)
    return None


def qa02(ev: Evidence, g1: dict) -> dict:
    thr = f">= {WORKSPACE_MIN_TESTS} tests passed, 0 ASan reports, profile unchanged"
    out = workspace_gate("QA02", ev, "asan-win", g1, thr)
    if out["status"] != G.PASS:
        return out
    return _profile_clear("QA02", ev, thr, out["detail"]) or out


def qa03(ev: Evidence) -> dict:
    thr = f"selfcheck reports 4 classes; >= {WORKSPACE_MIN_TESTS} tests, 0 ASan or LSan reports"
    s = selfcheck_gate("QA03", ev, "asan-linux", thr)
    if s["status"] != G.PASS:
        return s
    w = workspace_gate("QA03", ev, "asan-linux", s, thr)
    return w if w["status"] != G.PASS else _gate("QA03", G.PASS, w["value"], thr, {**w["detail"], "selfcheck": s["detail"]})


def qa04(ev: Evidence) -> dict:
    thr = f"selfcheck exit 99 for 3 classes; >= {WORKSPACE_MIN_TESTS} tests, 0 errors, 0 bytes lost"
    s = selfcheck_gate("QA04", ev, "valgrind", thr)
    if s["status"] != G.PASS:
        return s
    w = workspace_gate("QA04", ev, "valgrind", s, thr)
    return w if w["status"] != G.PASS else _gate("QA04", G.PASS, w["value"], thr, {**w["detail"], "selfcheck": s["detail"]})


def qa05(ev: Evidence) -> dict:
    thr = f"selfcheck reports 3 UB classes; >= {MIRI_MIN_TESTS} tests, 0 ignored, 0 UB"
    s = selfcheck_gate("QA05", ev, "miri", thr)
    if s["status"] != G.PASS:
        return s
    extra = ev.doc.get("extra", {})  # type: ignore[union-attr]
    crate = extra.get("crate")
    pure = extra.get("pure_rust") or {}
    if crate not in MIRI_CRATES:
        return _notm("QA05", f"crate {crate!r} is not on the pure-Rust list {MIRI_CRATES}", thr)
    if not pure.get("known") or pure.get("native"):
        return _notm("QA05", f"the crate is not shown to be pure Rust: {pure.get('reason') or pure.get('native')}", thr)
    if "-Zmiri-strict-provenance" not in str(extra.get("miriflags", "")):
        return _notm("QA05", "Miri ran without strict provenance", thr)
    rec = ev.step("workspace")
    why = _ran(rec)
    if why:
        return _notm("QA05", f"miri run: {why}", thr)
    text = ev.text(rec) or ""  # type: ignore[arg-type]
    totals = cargo_totals(text)
    detail = {**totals, "exit": rec["exit"], "crate": crate, "pure_rust_packages": pure.get("packages"), "selfcheck": s["detail"]}  # type: ignore[index]
    if "Undefined Behavior" in text:
        return _gate("QA05", G.FAIL, 1, thr, {**detail, "reason": "Miri reported undefined behavior"})
    if rec["exit"] != 0 or totals["failed"] or totals["not_ok"]:  # type: ignore[index]
        return _gate("QA05", G.FAIL, totals["failed"], thr, {**detail, "reason": "tests failed or the run exited non-zero"})
    if totals["passed"] < MIRI_MIN_TESTS:
        return _notm("QA05", f"only {totals['passed']} tests ran under Miri (floor {MIRI_MIN_TESTS})", thr, **detail)
    if totals["ignored"] != 0:
        return _notm("QA05", f"{totals['ignored']} tests were ignored", thr, **detail)
    if ev.doc.get("host", {}).get("system") == "Windows":  # type: ignore[union-attr]
        bad = _profile_clear("QA05", ev, thr, detail)
        if bad:
            return bad
    return _gate("QA05", G.PASS, totals["passed"], thr, detail)


# ------------------------------------------------------------------------------------------------ PyO3 boundary

def _wheel_problem(doc: dict, expect: Expect) -> str | None:
    w = doc.get("module", {}).get("wheel") or {}
    if not w:
        return "no wheel is recorded: the measured module is not bound to a build"
    if not w.get("readable") or not w.get("sha256"):
        return "the wheel or its build stamp could not be read"
    if w["sha256"] != w.get("sidecar_sha256"):
        return "the wheel is not the one that was stamped at build time"
    why = prov_problem({"git_head": w.get("git_head"), "tree": w.get("tree"), "dirty": w.get("dirty"), "verified": w.get("verified")}, expect)
    if why:
        return f"wheel: {why}"
    if not w.get("native_matches_wheel"):
        return "the measured _native is not byte-identical to the one inside the wheel"
    return None


def theil_sen(xs: list[float], ys: list[float]) -> float:
    """Median of the slopes of all point pairs (Sen 1968): a few displaced points or one step do not move it much."""
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]]
    return statistics.median(slopes) if slopes else 0.0


def _by_name(recs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in recs:
        out.setdefault(r.get("name"), []).append(r)
    return out


def _rep_measure(rec: dict, calls: int) -> dict | str:
    """The decisive numbers of one run (private bytes: slope over the whole run and over its second half), or a reason string."""
    if rec.get("calls", 0) < MIN_CALLS or rec.get("calls") != calls:
        return f"only {rec.get('calls')} calls"
    pts = rec.get("samples")
    if not isinstance(pts, list) or len(pts) < MIN_POINTS:
        return f"{len(pts) if isinstance(pts, list) else 0} memory points, {MIN_POINTS} needed"
    try:
        xs = [float(p["n"]) for p in pts]
        ys = [float(p["private"]) for p in pts]
    except (KeyError, TypeError, ValueError):
        return "memory points without n/private"
    if xs[0] != 0 or xs[-1] != calls or any(b <= a for a, b in zip(xs, xs[1:])):
        return "memory points do not span the run in order"
    half = [(x, y) for x, y in zip(xs, ys) if x >= calls / 2]
    whole = theil_sen(xs, ys)
    second = theil_sen([x for x, _ in half], [y for _, y in half])
    return {"whole": whole, "half": second, "exceeds": whole > WHOLE_SLOPE_LIMIT or second > HALF_SLOPE_LIMIT}


def _repeat_verdict(meas: list[dict]) -> str:
    """CPython regrtest -R rule: a leak counts only when every repetition shows it; a split result decides nothing."""
    n = sum(1 for m in meas if m["exceeds"])
    return "FAIL" if n == len(meas) else "PASS" if n == 0 else "MIXED"


def _pyo3_one(doc: dict, expect: Expect) -> tuple[str, str, dict]:
    """(status, reason, detail) of one platform's measurement."""
    host = f"{doc.get('host', {}).get('system', '?')}"
    detail: dict[str, Any] = {"platform": host, "python": doc.get("host", {}).get("python"), "module": doc.get("module", {})}
    if doc.get("schema") != "d8-evidence/1" or doc.get("check") != "pyo3_rss":
        return G.NOTM, "not a pyo3_rss evidence document", detail
    why = prov_problem(doc.get("provenance"), expect)
    if why:
        return G.NOTM, f"evidence is not bound to the expected commit: {why}", detail
    why = _wheel_problem(doc, expect)
    if why:
        return G.NOTM, f"evidence is not bound to the expected commit: {why}", detail
    if doc.get("errors"):
        return G.NOTM, f"{len(doc['errors'])} shapes did not run: {[e.get('shape') for e in doc['errors']]}", detail
    if not doc.get("module", {}).get("from_module_dir"):
        return G.NOTM, "the module that was measured is not the one under test", detail
    params = doc.get("params", {})
    if params.get("calls", 0) < MIN_CALLS or params.get("warmup", 0) < MIN_WARMUP:
        return G.NOTM, f"calls {params.get('calls')} / warmup {params.get('warmup')} below {MIN_CALLS} / {MIN_WARMUP}", detail
    shapes = {s["name"]: s for s in doc.get("shapes", [])}
    missing = [n for n in REQUIRED_SHAPES if n not in shapes]
    if missing:
        return G.NOTM, f"call shapes missing: {missing}", detail
    exported = set(doc.get("module", {}).get("functions", []))
    covered = {s["function"] for s in shapes.values()}
    if not exported or not exported <= covered:
        return G.NOTM, f"exported functions without a shape: {sorted(exported - covered)}", detail
    reps = params.get("reps", 0)
    if not isinstance(reps, int) or reps < MIN_REPS:
        return G.NOTM, f"{reps} repetitions per shape, {MIN_REPS} needed", detail
    by_name = _by_name(doc.get("shapes", []))
    selfc = _by_name(doc.get("selfchecks", []))
    for grp, what in ((by_name, "shape"), (selfc, "selfcheck")):
        short = sorted(n for n, recs in grp.items() if sorted(r.get("rep") for r in recs) != list(range(1, reps + 1)))
        if short:
            return G.NOTM, f"{what}s without repetitions 1..{reps}: {short[:3]}", detail
    missing_self = [n for n in REQUIRED_SELFCHECKS if n not in selfc]
    if missing_self:
        return G.NOTM, f"the harness selfchecks did not run: {missing_self}", detail
    calls_param = params.get("calls", 0)
    verdicts: dict[str, tuple[str, list[dict]]] = {}
    for n, recs in {**{k: by_name[k] for k in REQUIRED_SHAPES}, **selfc}.items():
        meas = []
        for r in recs:
            m = _rep_measure(r, calls_param)
            if isinstance(m, str):
                return G.NOTM, f"{n} repetition {r.get('rep')}: {m}", detail
            meas.append(m)
        verdicts[n] = (_repeat_verdict(meas), meas)
    blind = []
    for n in ("selfcheck.rss_leak", "selfcheck.rss_leak_small"):
        if verdicts[n][0] != "FAIL":
            blind.append(f"{n} ({verdicts[n][0]}: slopes {[round(m['whole'], 1) for m in verdicts[n][1]]} B/call)")
    if not all(r["refcount_delta"] > 0 for r in selfc["selfcheck.refcount_leak"]):
        blind.append("injected reference leak not seen in every repetition")
    if blind:
        return G.NOTM, "harness is blind: " + "; ".join(blind), detail
    if verdicts["selfcheck.noise_bimodal"][0] != "PASS":
        m = verdicts["selfcheck.noise_bimodal"]
        return G.NOTM, (f"harness false alarm: the noise shape is {m[0]} (whole-run slopes {[round(x['whole'], 1) for x in m[1]]}, "
                        f"second-half slopes {[round(x['half'], 1) for x in m[1]]} B/call)"), detail
    bad, mixed = [], []
    for n in REQUIRED_SHAPES:
        verdict, meas = verdicts[n]
        if verdict == "FAIL":
            bad.append(f"{n}: private slope over the limit in all {reps} runs (whole {[round(m['whole'] * 100_000) for m in meas]} B/100k, "
                       f"second half {[round(m['half'], 2) for m in meas]} B/call)")
        elif verdict == "MIXED":
            mixed.append(f"{n}: {sum(m['exceeds'] for m in meas)} of {reps} runs over the limit (whole "
                         f"{[round(m['whole'] * 100_000) for m in meas]} B/100k, second half {[round(m['half'], 2) for m in meas]} B/call)")
        for r in by_name[n]:
            if r["refcount_delta"] != 0:
                bad.append(f"{n}: refcount drift {r['refcount_changes']}")
                break
        for r in by_name[n]:
            if r["gc_objects_delta"] > GC_OBJECTS_LIMIT:
                bad.append(f"{n}: {r['gc_objects_delta']} more collector objects")
                break
    allm = [m for n in REQUIRED_SHAPES for m in verdicts[n][1]]
    detail["max_private_growth_per_100k"] = round(max(m["whole"] for m in allm) * 100_000)
    detail["max_second_half_slope"] = round(max(m["half"] for m in allm), 3)
    detail["max_rss_delta"] = detail["max_private_growth_per_100k"]
    detail["max_private_delta"] = max(r["private_delta"] for n in REQUIRED_SHAPES for r in by_name[n])
    detail["refcount_delta_total"] = sum(r["refcount_delta"] for n in REQUIRED_SHAPES for r in by_name[n])
    detail["shapes"] = len(REQUIRED_SHAPES)
    detail["repetitions"] = reps
    detail["points_per_run"] = min(len(r["samples"]) for n in REQUIRED_SHAPES for r in by_name[n])
    detail["selfchecks"] = {n: {"verdict": verdicts[n][0], "whole_slope_B_per_call": [round(m["whole"], 2) for m in verdicts[n][1]],
                                "second_half_slope_B_per_call": [round(m["half"], 2) for m in verdicts[n][1]]}
                            for n in selfc if n != "selfcheck.refcount_leak"}
    detail["slopes"] = {n: [[round(m["whole"], 2), round(m["half"], 2)] for m in verdicts[n][1]] for n in REQUIRED_SHAPES}
    if bad:
        detail["findings"] = bad
        return G.FAIL, "; ".join(bad[:3]), detail
    if mixed:
        detail["findings"] = mixed
        return G.NOTM, "measurement not decisive (repetitions disagree): " + "; ".join(mixed[:3]), detail
    return G.PASS, "", detail


def qa06(docs: list[dict | None], errors: list[str], expect: Expect) -> dict:
    thr = f"every shape: rss growth <= {RSS_LIMIT} B over >= {MIN_CALLS} calls, refcount drift 0"
    if not docs:
        return _notm("QA06", "no measurement given", thr)
    results = [_pyo3_one(d, expect) for d in docs if d is not None]
    if errors or not results:
        return _notm("QA06", "; ".join(errors) or "no readable measurement", thr)
    runs = [{"status": st, "reason": why, **d} for st, why, d in results]
    if any(r["status"] == G.FAIL for r in runs):
        bad = next(r for r in runs if r["status"] == G.FAIL)
        return _gate("QA06", G.FAIL, bad.get("max_rss_delta"), thr, {"runs": runs, "reason": bad["reason"]})
    if any(r["status"] == G.NOTM for r in runs):
        bad = next(r for r in runs if r["status"] == G.NOTM)
        return _notm("QA06", bad["reason"], thr, runs=runs)
    return _gate("QA06", G.PASS, max(r["max_rss_delta"] for r in runs), thr, {"runs": runs})


# ------------------------------------------------------------------------------------------------ fuzzing

_DONE = re.compile(r"Done (\d+) runs in (\d+) second")
_STAT = re.compile(r"stat::(\w+):\s+(\d+)")
_COV = re.compile(r"#\d+\s+DONE\s+cov: (\d+) ft: (\d+) corp: (\d+)/")


def fuzz_target_result(ev: Evidence, t: dict) -> dict:
    text = ev.text(t) or ""
    done = _DONE.search(text)
    stats = {k: int(v) for k, v in _STAT.findall(text)}
    cov = _COV.search(text)
    bad_lines = [ln for ln in text.splitlines()
                 if "ERROR: libFuzzer" in ln or "ERROR: AddressSanitizer" in ln or "ERROR: LeakSanitizer" in ln]
    kinds = {"crash": 0, "oom": 0, "timeout": 0, "slow": 0, "other": 0}
    for a in t.get("artifacts", []):
        key = "crash" if a.startswith("crash-") else "oom" if a.startswith("oom-") else "timeout" if a.startswith("timeout-") \
            else "slow" if a.startswith("slow-unit-") else "other"
        kinds[key] += 1
    return {"name": t.get("name"), "runs": int(done.group(1)) if done else None, "seconds": int(done.group(2)) if done else None,
            "exec_per_s": stats.get("average_exec_per_sec"), "peak_rss_mb": stats.get("peak_rss_mb"),
            "coverage": int(cov.group(1)) if cov else None, "features": int(cov.group(2)) if cov else None,
            "corpus": int(cov.group(3)) if cov else None, "exit": t.get("exit"), "seed_files": t.get("seed_files"),
            "optimised_without_overflow_checks": "-O" in t.get("argv", []), "artifacts": kinds, "error_lines": bad_lines[:3]}


def qa07(ev: Evidence) -> dict:
    thr = f"each of {len(REQUIRED_TARGETS)} targets: >= {FUZZ_SECONDS} s, >= {FUZZ_MIN_RUNS} runs, 0 crashes, 0 oom, 0 timeouts"
    if not ev.ok:
        return _notm("QA07", ev.error, thr)
    pre = ev.doc["preflight"]  # type: ignore[index]
    if not pre.get("ok"):
        return _notm("QA07", f"preflight: {pre.get('reason')}", thr)
    sc = ev.doc.get("selfcheck") or {}  # type: ignore[union-attr]
    if not sc:
        return _notm("QA07", "the harness selfcheck (a planted bug that libFuzzer must find) did not run", thr)
    sc_text = ev.text(sc)
    if sc_text is None:
        return _notm("QA07", "the harness selfcheck log is missing or outside the evidence directory", thr, selfcheck=sc)
    if sc.get("exit") == 0 or not any(a.startswith("crash-") for a in sc.get("artifacts", [])) or "planted bug" not in sc_text:
        return _notm("QA07", "the harness selfcheck did not find its planted bug: a crash of a real target would not be reported", thr,
                     selfcheck=sc)
    ran = {t.get("name"): t for t in ev.doc.get("targets", [])}  # type: ignore[union-attr]
    missing = [n for n in REQUIRED_TARGETS if n not in ran]
    if missing:
        return _notm("QA07", f"targets not run: {missing}", thr)
    res = [fuzz_target_result(ev, ran[n]) for n in REQUIRED_TARGETS]
    findings = [r for r in res if r["exit"] != 0 or any(r["artifacts"][k] for k in ("crash", "oom", "timeout", "slow", "other"))
                or r["error_lines"]]
    max_len = {}
    for n in REQUIRED_TARGETS:
        ml = _int_flag(ran[n].get("argv") or [], "max_len")
        max_len[n] = ml if ml else FUZZ_DEFAULT_MAX_LEN
    limits = [
        "libFuzzer mutates bytes: the JSON and XML targets are not structure-aware, so deep or large structures are reached by luck",
        f"inputs are at most max_len bytes ({sorted(set(max_len.values()))}): a 200000-level nesting needs about 600 KB and cannot be built",
        "the seed corpus is small (seed files per target in `seed_files`); the edge-number dictionary is the only structural help",
        "a clean 10-minute run shows no crash in the code that was reached; it is not a proof. The overflow and recursion "
        "bugs of D8 were found by a hand probe (fuzz/examples/probe_overflow.rs), not by libFuzzer",
    ]
    detail = {"targets": res, "platform": ev.doc.get("host"), "tool": ev.doc.get("versions"), "selfcheck": sc,  # type: ignore[union-attr]
              "known_limits": limits, "max_len": max_len, "seeds": {r["name"]: r["seed_files"] for r in res},
              "source": {k: ev.doc.get("provenance", {}).get(k) for k in ("git_head", "tree", "dirty")}}  # type: ignore[union-attr]
    if findings:
        crashes = sum(sum(r["artifacts"].values()) for r in res)
        return _gate("QA07", G.FAIL, crashes, thr, {**detail, "reason": f"findings in {[r['name'] for r in findings]}"})
    short = [r["name"] for r in res if r["runs"] is None or r["seconds"] is None or r["seconds"] < FUZZ_SECONDS or r["runs"] < FUZZ_MIN_RUNS
             or not r["exec_per_s"] or not r["coverage"] or r["peak_rss_mb"] is None or r["peak_rss_mb"] > FUZZ_MAX_RSS_MB
             or not r["seed_files"] or r["optimised_without_overflow_checks"]]
    if short:
        return _notm("QA07", f"not measured as required for {short}", thr, **detail)
    return _gate("QA07", G.PASS, sum(r["runs"] for r in res), thr, detail)


# ------------------------------------------------------------------------------------------------ binding of evidence

@dataclass(frozen=True)
class Expect:
    """The commit the evidence must have measured."""
    head: str = ""
    tree: str = ""


def default_expect() -> Expect:
    """HEAD and the tree id of ``modules/mjbx`` of the checkout this tool lives in ('' when git cannot tell)."""
    def git(*args: str) -> str:
        try:
            r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, timeout=60)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return Expect(git("rev-parse", "HEAD"), git("rev-parse", "HEAD:../"))


def _tree_of(head: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(HERE), "rev-parse", f"{head}:../"], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


SYSTEM_OF = {"asan-win": "Windows", "asan-linux": "Linux", "valgrind": "Linux", "fuzz": "Linux"}  # miri: either
TARGET_OF = {"asan-win": "x86_64-pc-windows-msvc", "asan-linux": "x86_64-unknown-linux-gnu", "valgrind": "x86_64-unknown-linux-gnu"}
RUNNER_KEY = {"asan-win": "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER", "valgrind": "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"}
VERSION_KEYS = {"asan-win": ("rustc", "cargo"), "asan-linux": ("rustc", "cargo"), "valgrind": ("rustc", "cargo", "valgrind"),
                "miri": ("rustc", "cargo", "miri"), "fuzz": ("rustc", "cargo_fuzz")}


def prov_problem(prov: Any, expect: Expect) -> str | None:
    """Why a provenance block does not show the expected, committed, verified sources; None when it does."""
    if not isinstance(prov, dict):
        return "no provenance record"
    head = prov.get("git_head")
    if not expect.head or not head:  # an unknown head on either side proves nothing, even when both are empty
        return "the expected head or the recorded head is unknown (pass --expect-head)"
    if head != expect.head:
        return f"evidence is from head {str(head)[:12]}, expected {expect.head[:12]}"
    if expect.tree and prov.get("tree") != expect.tree:
        return f"source tree {str(prov.get('tree'))[:12]} is not the expected {expect.tree[:12]}"
    if prov.get("dirty") is not False:
        return "the sources were not clean (uncommitted or untracked files)"
    if prov.get("verified") is not True:
        return f"the copy of the sources is not verified: {prov.get('problems')}"
    return None


def _after(argv: list, flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def _int_flag(argv: list, name: str) -> int | None:
    for a in argv:
        if isinstance(a, str) and a.startswith(f"-{name}="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return None
    return None


def _log_problem(ev: Evidence, rec: dict) -> str | None:
    p = ev.log_path(rec.get("log"))
    if p is None:
        return f"log {rec.get('log')!r} is outside the evidence directory"
    try:
        got = hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return f"log {rec.get('log')!r} is missing"
    if not rec.get("log_sha256"):
        return f"log {rec.get('log')!r} has no recorded hash"
    if got != rec["log_sha256"]:
        return f"log {rec.get('log')!r} changed after the run"
    return None


def _san_step_problem(kind: str, rec: dict, ev: Evidence) -> str | None:
    """argv and environment of one selfcheck or workspace step must be those of the instrumented run."""
    name, argv, env = rec["name"], rec.get("argv") or [], rec.get("env") or {}
    ws = name == "workspace"
    if kind in ("asan-win", "asan-linux"):
        if "-Zsanitizer=address" not in str(env.get("RUSTFLAGS", "")):
            return f"{name}: RUSTFLAGS has no -Zsanitizer=address"
        if kind == "asan-win" and "asan-run.ps1" not in str(env.get(RUNNER_KEY[kind], "")):
            return f"{name}: no ASan cargo runner"
        if kind == "asan-linux" and "detect_leaks=1" not in str(env.get("ASAN_OPTIONS", "")):
            return f"{name}: LeakSanitizer is off"
        if _after(argv, "--target") != TARGET_OF[kind]:
            return f"{name}: not built for {TARGET_OF[kind]}"
    if kind == "valgrind":
        if ws:
            flags = str(env.get(RUNNER_KEY[kind], ""))
            if "valgrind" not in flags or "sanitizer" in str(env.get("RUSTFLAGS", "")):
                return f"{name}: the cargo runner is not valgrind, or the build is sanitized"
            if _after(argv, "--target") != TARGET_OF[kind]:
                return f"{name}: not built for {TARGET_OF[kind]}"
        else:
            flags = " ".join(map(str, argv))
            if not argv or not Path(str(argv[0])).name.startswith("valgrind"):
                return f"{name}: not run under valgrind"
        if "--error-exitcode=99" not in flags or "--leak-check=full" not in flags:
            return f"{name}: valgrind without --error-exitcode=99 and --leak-check=full"
    if kind == "miri":
        if "miri" not in argv or "test" not in argv:
            return f"{name}: not a cargo miri test command"
        if "-Zmiri-strict-provenance" not in str(env.get("MIRIFLAGS", "")):
            return f"{name}: MIRIFLAGS has no strict provenance"
    if ws and kind != "miri" and ("--workspace" not in argv or "test" not in argv):
        return "workspace: the command is not `cargo test --workspace`"
    if ws and kind == "miri":
        crate = _after(argv, "-p")
        if "--workspace" in argv or crate is None or crate != ev.doc.get("extra", {}).get("crate") or crate not in MIRI_CRATES:  # type: ignore[union-attr]
            return f"workspace: Miri ran {crate!r}, not the crate the evidence names ({ev.doc.get('extra', {}).get('crate')!r})"  # type: ignore[union-attr]
    return None


def _fuzz_argv_problem(name: str, argv: list, want_seconds: int) -> str | None:
    if not argv or "fuzz" not in argv or "run" not in argv or name not in argv:
        return f"{name}: the command is not `cargo fuzz run {name}`"
    secs, to, rss = _int_flag(argv, "max_total_time"), _int_flag(argv, "timeout"), _int_flag(argv, "rss_limit_mb")
    if secs is None or secs < want_seconds:
        return f"{name}: -max_total_time {secs} below {want_seconds}"
    if to is None or to <= 0:
        return f"{name}: -timeout={to} (a hang would not be reported)"
    if rss is None or not 0 < rss <= FUZZ_MAX_RSS_MB:
        return f"{name}: -rss_limit_mb={rss}"
    return None


def binding_problem(ev: Evidence, kind: str, expect: Expect) -> str | None:
    """Why this evidence cannot be trusted to have measured the expected commit with the expected command; None if bound."""
    if not ev.ok:
        return None  # the gate is already NOTM with the reason
    doc = ev.doc  # type: ignore[assignment]
    if doc.get("check") != kind:
        return f"the evidence is of check {doc.get('check')!r}, not {kind!r}"
    system = doc.get("host", {}).get("system")
    if kind in SYSTEM_OF and system != SYSTEM_OF[kind]:
        return f"{kind} evidence was produced on {system}, expected {SYSTEM_OF[kind]}"
    if kind == "miri" and system not in ("Windows", "Linux"):
        return f"miri evidence from an unknown platform {system!r}"
    why = prov_problem(doc.get("provenance"), expect)
    if why:
        return why
    if doc.get("preflight", {}).get("ok"):
        for k in VERSION_KEYS[kind]:
            v = str(doc.get("versions", {}).get(k, ""))
            if not v or v.startswith("unavailable"):
                return f"tool version {k!r} not recorded"
    recs = [r for r in doc.get("steps", []) if "log" in r]
    if kind == "fuzz":
        recs = [t for t in doc.get("targets", []) if "log" in t] + ([doc["selfcheck"]] if doc.get("selfcheck") else [])
    for r in recs:
        why = _log_problem(ev, r)
        if why:
            return why
    if kind == "fuzz":
        sc = doc.get("selfcheck") or {}
        if sc:
            why = _fuzz_argv_problem("fuzz_selfcheck", sc.get("argv") or [], FUZZ_SELFCHECK_SECONDS)
            if why:
                return why
        for t in doc.get("targets", []):
            why = _fuzz_argv_problem(str(t.get("name")), t.get("argv") or [], FUZZ_REQUESTED_SECONDS)
            if why:
                return why
            if not any(str(a).startswith("-dict=") and len(str(a)) > 6 for a in t.get("argv") or []):
                return f"{t.get('name')}: run without -dict (the edge-number dictionary)"
        return None
    for r in doc.get("steps", []):
        if "exit" in r and (r["name"] == "workspace" or r["name"].startswith("selfcheck.")):
            why = _san_step_problem(kind, r, ev)
            if why:
                return why
    return None


def _bound(gid: str, why: str) -> dict:
    return _notm(gid, f"evidence is not bound to the expected commit and command: {why}",
                 "evidence of the expected head, a clean verified tree, the right platform, check and command line")


# ------------------------------------------------------------------------------------------------ whole document

def qa08(gates: list[dict]) -> dict:
    thr = "QA01-QA07 all present and PASS"
    by = {g["id"]: g["status"] for g in gates}
    want = [f"QA0{i}" for i in range(1, 8)]
    missing = [g for g in want if g not in by]
    states = {g: by.get(g) for g in want}
    detail = {"states": states}
    if any(s == G.FAIL for s in states.values()):
        return _gate("QA08", G.FAIL, sum(1 for s in states.values() if s == G.PASS), thr, detail)
    if missing or any(s != G.PASS for s in states.values()):
        return _gate("QA08", G.NOTM, None, thr, {**detail, "reason": f"not PASS: {[g for g, s in states.items() if s != G.PASS]}"})
    return _gate("QA08", G.PASS, 7, thr, detail)


def build(asan_win: Path | None, asan_linux: Path | None, valgrind: Path | None, miri: Path | None, pyo3: list[Path],
          fuzz: Path | None, expect: Expect | None = None) -> dict:
    expect = expect if expect is not None else default_expect()
    ev = {"asan-win": Evidence(asan_win), "asan-linux": Evidence(asan_linux), "valgrind": Evidence(valgrind), "miri": Evidence(miri),
          "fuzz": Evidence(fuzz)}
    docs: list[dict | None] = []
    errors: list[str] = []
    inputs: dict[str, str] = {}
    for p in pyo3:
        try:
            docs.append(json.loads(p.read_text(encoding="utf-8")))
            inputs[f"pyo3:{p.name}"] = G.sha256_file(p)
        except (OSError, ValueError) as exc:
            errors.append(f"{p.name}: {type(exc).__name__}")
    inputs["expect:head"] = expect.head or "unknown"
    inputs["expect:tree"] = expect.tree or "unknown"
    why: dict[str, str | None] = {}
    for k, e in ev.items():
        if e.ok:
            inputs[f"{k}:evidence.json"] = G.sha256_file(e.path / "evidence.json")  # type: ignore[operator]
            for r in [*e.doc.get("steps", []), *e.doc.get("targets", []), *([e.doc["selfcheck"]] if e.doc.get("selfcheck") else [])]:  # type: ignore[union-attr]
                if r.get("log_sha256"):
                    inputs[f"{k}:log:{r['log']}"] = r["log_sha256"]
        why[k] = binding_problem(e, k, expect)
    if why["asan-win"]:
        g1 = _bound("QA01", why["asan-win"])
        g2 = _bound("QA02", why["asan-win"])
    else:
        g1 = qa01(ev["asan-win"])
        g2 = qa02(ev["asan-win"], g1)
    out = [g1, g2,
           _bound("QA03", why["asan-linux"]) if why["asan-linux"] else qa03(ev["asan-linux"]),
           _bound("QA04", why["valgrind"]) if why["valgrind"] else qa04(ev["valgrind"]),
           _bound("QA05", why["miri"]) if why["miri"] else qa05(ev["miri"]),
           qa06(docs, errors, expect),
           _bound("QA07", why["fuzz"]) if why["fuzz"] else qa07(ev["fuzz"])]
    out.append(qa08(out))
    return G.make_result(TOOL, TOOL_VERSION, out, inputs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    for n in ("asan-win", "asan-linux", "valgrind", "miri", "fuzz"):
        ap.add_argument(f"--{n}", default="", help=f"{n} evidence directory")
    ap.add_argument("--expect-head", default="", help="commit the evidence must come from (default: HEAD of this checkout)")
    ap.add_argument("--expect-tree", default="", help="tree id of modules/mjbx the evidence must come from (default: that of --expect-head)")
    ap.add_argument("--pyo3", action="append", default=[], help="pyo3_rss_gate evidence JSON (one per platform)")
    a = ap.parse_args(argv)
    p = lambda s: Path(s) if s else None  # noqa: E731
    exp = default_expect()
    if a.expect_head:
        exp = Expect(a.expect_head, a.expect_tree or _tree_of(a.expect_head))
    elif a.expect_tree:
        exp = Expect(exp.head, a.expect_tree)
    doc = build(p(a.asan_win), p(a.asan_linux), p(a.valgrind), p(a.miri), [Path(x) for x in a.pyo3], p(a.fuzz), exp)
    G.validate(doc)
    G.write(a.out, doc)
    for g in doc["gates"]:
        print(f"{g['id']} {g['status']:5} {g['value']!s:>12}  {g['name']}")
    print(f"overall {G.overall(doc)}, exit {G.exit_code(doc)}")
    return G.exit_code(doc)


if __name__ == "__main__":
    sys.exit(main())
