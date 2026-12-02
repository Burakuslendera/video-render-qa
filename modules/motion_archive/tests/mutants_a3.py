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

G, I, D, N, A, M, F = ("tests/test_a3_gates.py", "tests/test_a3_import.py", "tests/test_a3_delivery.py",
                       "tests/test_a3_normalise.py", "tests/test_a3_adapters.py", "tests/test_a3_more.py",
                       "tests/test_a3_fix_r1.py")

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
    ("M14", "delivery.py", "    return fh == th or th in embedded_hashes(fp)", "    return not (fh == th or th in embedded_hashes(fp))",
     [D, F], "sha256 link evidence inverted"),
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
     [D], "objects named by delivery documents are orphans"),
    ("M27", "adapters/_common.py", "    out[:, 0:3] = d[:, 0:3]", "    out[:, 0:3] = 0.0", [A], "root velocity is zero"),
    ("M28", "adapters/_common.py", "    if not np.all(np.abs(x - r) <= 1e-6):", "    if False:",
     [A], "off-grid time axis is accepted (resampling)"),
    ("M30", "delivery.py", "        return found[0][1] == output_sha256", "        return True",
     [F], "a sha256 use is strong whatever the output hash"),
    ("M31", "delivery.py", "    return fh == th or th in embedded_hashes(fp)", "    return True",
     [F], "a sha256 link is strong without the hash in the from file"),
    ("M32", "delivery.py", '        if len(ends) != 2 or {doc["a"]["ref"], doc["b"]["ref"]} != ends:', "        if False:",
     [F], "a content document need not compare the link's two ends"),
    ("M33", "delivery.py", '        if via != "link":', "        if False:", [F], "content evidence is allowed on a use"),
    ("M34", "delivery.py", '    return (p, real) if real == ref["sha256"] else None', "    return (p, real)",
     [F], "the declared hash of an end is not compared with the real file"),
    ("M35", "delivery.py", '    return [e for e in chain if e.grade == "weak"]', '    return [e for e in chain if e.grade != "strong"]',
     [F], "invalid and unmeasured links are listed as approvable weak links"),
    ("M36", "importer.py", '        if w in never:', "        if False:", [F], "weak_ok may name an invalid link"),
    ("M37", "importer.py", '        elif any(e["grade"] in ("invalid", "notm") for e in pc["evidence_chain"]) or pc.get("unapprovable"):',
     "        elif False:", [F], "a candidate with invalid evidence is imported"),
    ("M38", "importer.py", '        elif any(w not in weak_ok for w in pc["weak"]):', '        elif any(w not in weak_ok for w in pc["weak"][:1]):',
     [F], "only the first weak link of a candidate needs approval (audit X12)"),
    ("M39", "human.py", '            if not _has_token(q, ref):', "            if False:", [F], "a log quote need not name the ids"),
    ("M40", "human.py", "        for ref in sum(_plan_lists(event), []):", "        for ref in sum(_plan_lists(event), [])[:1]:",
     [F], "a log quote must name only the first id"),
    ("M41", "human.py", '        return p[:8] + (("-" + _lists_digest(wo, dr)) if (wo or dr) else "")', "        return p[:8]",
     [F, I], "the typed code does not bind weak_ok and drop"),
    ("M42", "delivery.py", '_HEX64_TOKEN = re.compile(rb"(?<![0-9A-Fa-f])[0-9a-f]{64}(?![0-9A-Fa-f])")', '_HEX64_TOKEN = re.compile(rb"[0-9a-f]{64}")',
     [F], "a longer hex run counts as the hash"),
    ("M43", "normalise.py", ', "recompute": None, "sha256": leaf_sha256(val)}', ', "recompute": None}',
     [F], "the hash of a dropped absolute path is not kept"),
    ("M44", "importer.py", '            report_ref = arc.store.put(report_body, "json", label="import report")',
     '            report_ref = "sha256:" + "0" * 64', [F], "the import report is not stored"),
    # audit round 1: the mutants that survived (X02-X12) and the tests written for them
    ("X02", "importer.py", "    if fp_before != fp_after:", "    if False:", [F], "a source tree that changes while planning is accepted"),
    ("X03", "importer.py", "        zip_ok = normalise.verify_originals_zip(zip_dir / zname, zinfo) if zinfo else None",
     "        zip_ok = True if zinfo else None", [F], "the zip read-back after the write is always fine"),
    ("X04", "delivery.py", '            if e.grade == "strong":', '            if e.grade in ("strong", "notm"):',
     [F], "AR32 counts an unmeasured link as strong"),
    ("X05", "normalise.py", "                if ids.sha256_bytes(data) != src:", "                if False:",
     [F], "a zip member is not compared on read-back"),
    ("X07", "adapters/__init__.py", '    if Path(rel).is_absolute() or ".." in Path(rel).parts:', "    if Path(rel).is_absolute():",
     [F], "an adapter path may leave its folder with .."),
    ("X10", "delivery.py", "    found = [_file_matches(arc, r) for r in refs]", "    found = [_file_matches(arc, refs[0])] * len(refs)",
     [F], "a link sha256 checks only the from end"),
    ("X11", "gates_runner.py", "    need = [c for c in cfg.commands.values() if any(g in applies for g in c.provides)]",
     "    need = [c for c in cfg.commands.values() if all(g in applies for g in c.provides)]",
     [F], "a multi-row gate command runs only when every row applies"),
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
