"""Hand-written mutants for the A3 code (not collected by pytest).

Usage: ``python -I tests/mutants_a3.py [id ...]``. Each mutant edits one line of the source, runs the named test
files, and restores the file. A mutant is KILLED when the tests fail, SURVIVED when they pass. The script prints a
markdown table. Run it only when nothing else uses the working tree."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "motion_archive"

G, I, D, N, A, M = ("tests/test_a3_gates.py", "tests/test_a3_import.py", "tests/test_a3_delivery.py",
                    "tests/test_a3_normalise.py", "tests/test_a3_adapters.py", "tests/test_a3_more.py")

MUTANTS = [
    # id, file, old, new, tests, what it breaks
    ("M01", "normalise.py", "            return repr(a) == b", "            return False",
     [N], "AR16 float vs repr-string comparison"),
    ("M02", "normalise.py", "    r.missing = len([p for p in orig if p not in km.targets])", "    r.missing = 0",
     [N], "AR16 ignores leaves with no target"),
    ("M03", "normalise.py", "            if found and leaf_equal(expect, new):", "            if found:",
     [N], "AR16 ignores a changed value"),
    ("M04", "normalise.py", 'DROP_REASONS = ("absolute_path", "machine_local", "duplicate_of_field", "derived_recomputable")',
     'DROP_REASONS = ("absolute_path", "machine_local", "duplicate_of_field", "derived_recomputable", "because")',
     [N], "closed reason list is open"),
    ("M05", "normalise.py", "                if not leaf_equal(got, val):", "                if False:",
     [N], "recompute result is not compared"),
    ("M06", "normalise.py", "ZIP_DATE = (1980, 1, 1, 0, 0, 0)", "ZIP_DATE = (1981, 1, 1, 0, 0, 0)",
     [I, N], "zip date is not the fixed one"),
    ("M07", "gates_runner.py", '"verdict": measured_verdict(row["status"], det.get("verdict") if isinstance(det, dict) else None),',
     '"verdict": row["status"],', [G], "WARN over a detail FAIL counts as WARN"),
    ("M08", "gates_runner.py", '                _notm(g, c.name, "the gate document has no row for this gate id", run)',
     '                run.summaries[g] = {"status": "SKIP", "verdict": "SKIP", "value": None, "threshold": None, "tool": "x", "tool_version": "x", "doc": None}',
     [G], "a missing row is SKIP instead of NOTM"),
    ("M09", "gates_runner.py", "timeout=cmd.timeout_s, cwd=str(base))", "timeout=None, cwd=str(base))",
     [G], "gate command has no timeout"),
    ("M10", "delivery.py", "            elif e.to in weak_ok:", "            elif True:",
     [D], "every weak link counts as approved"),
    ("M11", "delivery.py", '        return "strong" if frames_doc_exact(d) else "invalid"', '        return "strong"',
     [D], "a similar match under frames is strong"),
    ("M12", "delivery.py", "MIN_FRAMES = 8", "MIN_FRAMES = 7", [D], "frames evidence needs only 7 frames"),
    ("M13", "delivery.py", '        eff = "content" if good else "path"', '        eff = "content"',
     [D], "content evidence is trusted without re-running it"),
    ("M14", "delivery.py", '        if p is None or ids.sha256_file(p) != r["sha256"]:', '        if p is None or ids.sha256_file(p) == r["sha256"]:',
     [D], "sha256 evidence inverted"),
    ("M15", "delivery.py", "            if hexd not in listed:", "            if False:",
     [D], "a manual delivery counts without a plan-approve"),
    ("M16", "importer.py", 'GROUPS_IN = ("used", "stable")', 'GROUPS_IN = ("used", "stable", "excluded")',
     [I], "excluded candidates are imported"),
    ("M17", "importer.py", "            if have != want:", "            if False:",
     [I, M], "a changed source file is not noticed"),
    ("M18", "importer.py", "        if not ar16.ok:", "        if False:", [N], "AR16 failure does not stop apply"),
    ("M19", "importer.py", "    if normalise.zip_inside_repo(p, toplevel(arc.cfg.base), arc.cfg.base):", "    if False:",
     [I], "zip folder inside the repository is accepted"),
    ("M20", "importer.py", "    if not approvals:", "    if False:", [I], "apply without a confirmed approval"),
    ("M21", "importer.py", 'Console row of the plan table.', 'Console row of the PLAN table.', [D], "(control: docstring only, must SURVIVE)"),
    ("M22", "importer.py", "        weak = sorted({e.to for e in dlv.weak_edges(chain)})", "        weak = []",
     [D], "weak links are not listed in the plan"),
    ("M23", "importer.py", '        group, reason = "used", "used by a delivery"', "        pass",
     [I, D], "candidates reached from a delivery are not Group 1"),
    ("M24", "importer.py", '        if pc["ref"] in drop:', "        if False:", [I], "--drop is ignored"),
    ("M25", "addcmd.py", "        if redact or arc.rules.check_text(rel_posix", "        if arc.rules.check_text(rel_posix",
     [I], "source file names enter the catalog"),
    ("M26", "verify.py", "    used |= _nested_refs(by_hex, pointers, used)", "    pass",
     [D, M], "objects named by delivery documents are orphans"),
    ("M27", "adapters/_common.py", "    out[:, 0:3] = d[:, 0:3]", "    out[:, 0:3] = 0.0", [A], "root velocity is zero"),
    ("M28", "adapters/_common.py", "    if not np.all(np.abs(x - r) <= 1e-6):", "    if False:",
     [A], "off-grid time axis is accepted (resampling)"),
    ("M29", "normalise.py", '            if t["dropped"] == "derived_recomputable":', '            if False:',
     [N], "derived_recomputable needs no recompute"),
]


def run(m) -> tuple[str, float, str]:
    mid, fn, old, new, tests, _what = m
    p = SRC / fn
    orig = p.read_bytes()
    text = orig.decode("utf-8")
    if text.count(old) != 1:
        return "INVALID", 0.0, f"pattern found {text.count(old)} times"
    t0 = time.time()
    try:
        p.write_bytes(text.replace(old, new).encode("utf-8"))
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
                           cwd=ROOT, capture_output=True, text=True, timeout=900)
    finally:
        p.write_bytes(orig)
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED") or " passed" in ln or " failed" in ln]
    return ("KILLED" if r.returncode != 0 else "SURVIVED"), time.time() - t0, (tail[0] if tail else "")[:110]


def main() -> int:
    want = set(sys.argv[1:])
    rows = []
    for m in MUTANTS:
        if want and m[0] not in want:
            continue
        res, secs, why = run(m)
        rows.append((m, res, secs, why))
        print(f"| {m[0]} | {m[1]} | {m[5]} | {res} | {why} |", flush=True)
    killed = sum(1 for _, r, *_ in rows if r == "KILLED")
    print(f"\n{killed} killed of {len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
