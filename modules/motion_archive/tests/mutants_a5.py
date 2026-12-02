"""Hand-written mutants for the A5 code (not collected by pytest).

Usage: ``python -I tests/mutants_a5.py [id ...]``. Each mutant edits one spot of the source, runs the selected
tests of ``tests/test_a5_integration.py`` and restores the file. KILLED = the tests fail, SURVIVED = they pass.
Run it only when nothing else uses the working tree."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "motion_archive"
T = "tests/test_a5_integration.py"

AR13 = "a5_10_ar13"
STAGE = "a5_8 or a5_10_stage or a5_10_rerun"
BIND = "a5_9"
AR40 = "a5_11"

MUTANTS = [
    # id, file, old, new, -k expression, what it breaks
    ("A01", "budget.py", "FAIL_AT = 0.9", "FAIL_AT = 5.0", AR13, "AR13 never reaches FAIL"),
    ("A02", "budget.py", "WARN_AT = 0.5", "WARN_AT = 5.0", AR13 + " or a5_10_stage_at_warn", "AR13 never reaches WARN"),
    ("A03", "stagecmd.py", '    if worst != "PASS":', "    if False:", "a5_8_a_run", "a run that failed its gates enters (FAIL/NOTM -> pass)"),
    ("A04", "stagecmd.py", 'deferred = req.deferred or (share.status == "WARN" and not _already_stored(arc, req))',
     "deferred = req.deferred", "a5_10_stage_at_warn", "AR13 WARN does not defer the objects"),
    ("A05", "stagecmd.py", '    if share.status == "FAIL":', "    if False:", "a5_10_stage_at_fail", "AR13 FAIL still adds"),
    ("A06", "stagecmd.py", "    return st is not None and st.latest[\"entry\"][\"objects\"] == \"stored\"", "    return False",
     "a5_10_rerun", "a re-run at WARN turns a stored entry into a deferred one"),
    ("A07", "binding.py", '        return "NOTM", {"message": "the render recorded no inputs; nothing can be compared with the bound choices"}',
     '        return "PASS", {"message": "x"}', AR40, "NOTM -> PASS: a render with no inputs is accepted"),
    ("A08", "binding.py", "    extra = sorted(set(have) - set(bound))", "    extra = []", AR40, "an input that is not a bound entry is ignored"),
    ("A09", "binding.py", "    missing = sorted(set(bound) - set(have))", "    missing = []", AR40, "a bound entry without an input is ignored"),
    ("A10", "binding.py", "    wrong = sorted(i for i in have if i in bound and not have[i] <= bound[i])", "    wrong = []",
     AR40, "a wrong hash is ignored (equivalent when the chosen object is also required)"),
    ("A11", "binding.py", "    no_motion = sorted(i for i in have if i in bound and expected_sha(f.entries[i]) not in have[i])",
     "    no_motion = []", AR40, "the chosen object need not be among the inputs"),
    ("A12", "binding.py", "    if not sels or missing:", "    if False:", BIND, "bind without a recorded choice proceeds"),
    ("A13", "binding.py", '        gates.append(_g("AS03", "blend written for each bound entry", "SKIP", None, None,',
     '        gates.append(_g("AS03", "blend written for each bound entry", "PASS", None, None,', BIND, "a skipped blend is reported as PASS"),
    ("A14", "binding.py", "    if status == \"PASS\":\n        digest", "    if True:\n        digest", AR40, "a failing render is recorded as an event"),
    ("A15", "verify.py", "        gates.append(binding.ar40_verify_gate(f))", "        pass", "a5_11_verify_flags", "verify does not run AR40"),
    ("A16", "cli.py", '"lock": args.lock, "lock_max_wait": args.lock_max_wait}', '"lock": args.lock or "gpu-lock-dir", "lock_max_wait": args.lock_max_wait}',
     "a5_9_bind_with_blend", "a GPU lock is taken although none is configured"),
    ("A17", "gitsetup.py", "    if before:\n        rel = _rel_objects(cfg, top)", "    if False:\n        rel = _rel_objects(cfg, top)",
     "a5_1_init_makes", "init does not add the ignore exception"),
    ("A18", "repo.py", '    if not git(top, "config", "filter.lfs.clean").stdout.strip():\n        raise GateFailure("sync: the LFS filter',
     '    if False:\n        raise GateFailure("sync: the LFS filter', "a5_3_sync_refuses_without", "sync skips the LFS filter check"),
    ("A19", "repo.py", "    if ign or hidden_objs:", "    if False:", "a5_3_sync_refuses_objects", "sync ignores objects that git ignores"),
    ("A20", "repo.py", "    blobs = _indexed_objects(top, rel_objects)\n    if not blobs:",
     "    blobs = [b for b in _indexed_objects(top, rel_objects) if b[1] in set(_staged_objects(top, rel_objects))]\n    if not blobs:",
     "a5_3_sync_looks", "the pointer check looks only at newly staged files"),
    ("A21", "repo.py", '    if share.status == "FAIL":\n        raise GateFailure(f"sync: AR13', '    if False:\n        raise GateFailure(f"sync: AR13',
     "a5_3_sync_refuses_when_ar13", "sync ignores AR13 FAIL"),
    ("A22", "drillcmd.py", '    if any(s != "PASS" for s in st) or len({s["step"] for s in steps}) < 6:\n        return "NOTM"',
     '    if False:\n        return "NOTM"', "a5_4", "an unmeasured drill step counts as a pass"),
    ("A23", "drillcmd.py", '_step(steps, "events_present", "FAIL" if missing else "PASS"', '_step(steps, "events_present", "PASS"',
     "a5_7_drill_fails_when_the_remote", "the drill does not check that local events reached the remote"),
    ("A24", "drillcmd.py", 'wrong = sorted(o for o, sz in declared.items() if store.get(o) != sz)', 'wrong = []',
     "a5_7_drill_fails_when_an_lfs", "the drill does not compare LFS object sizes (equivalent if pull already fails)"),
    ("A25", "gitsetup.py", 'PROBE_EXTS = ("npz", "json", "xml", "toml", "png", "bin", "npy")', 'PROBE_EXTS = ("npz",)',
     "a5_1_init_makes", "the ignore measurement looks at one extension only"),
    ("A26", "repo.py", '        drv = gitsetup.merge_driver_of_catalog(cfg, top)\n        gates.append(_g("AD10", "catalog parts merge as a union", "PASS" if drv == "union" else "FAIL"',
     '        drv = gitsetup.merge_driver_of_catalog(cfg, top)\n        gates.append(_g("AD10", "catalog parts merge as a union", "PASS"', "a5_1_doctor", "doctor does not check merge=union"),
    ("A27", "cli.py", '    if args.quick:\n        raise UsageError("drill always runs', '    if False:\n        raise UsageError("drill always runs',
     "a5_7_drill_usage", "a quick drill is accepted"),
    ("A28", "binding.py", "        if as_of is not None and e[\"created_utc\"] > as_of:\n            continue\n", "", "a5_11_verify_flags",
     "(control: as_of is not exercised by these tests; may survive)"),
    # audit round 1
    ("R01", "lint.py", "        pattern = _mask_pattern(pattern)", "        pass", "r1_b2", "pattern not masked: Turkish class stops matching"),
    ("R02", "lint.py", "return _Rx(re.compile(pattern, f), ci)", "return _Rx(re.compile(pattern, f), False)", "r1_b2",
     "text not masked: ASCII i matches the Turkish class again or letters stop matching"),
    ("R03", "binding.py", "        l1_only = _l1_rows(f, inputs)", "        l1_only = _valid_inputs(inputs)", "r1_b1", "blend row stored in the render event"),
    ("R04", "binding.py", "    if basis != BASIS_OPENED:", "    if False:", "r1_m3", "declared-only inputs pass"),
    ("R05", "stagecmd.py", "    if not req.gates:", "    if False:", "r1_m1", "no gate document is accepted"),
    ("R06", "repo.py", "lfs_missing_remote=len(missing), remote_lfs_objects=len(declared))", "lfs_missing_remote=0, remote_lfs_objects=len(declared))",
     "r1_m2", "a missing remote object is not counted"),
    ("R07", "cli.py", 'not res.get("remote_lfs_measured") or res.get("lfs_missing_remote")', "False", "r1_m2", "sync --push exits 0 unmeasured"),
    ("R08", "binding.py", '    if run.get("error"):', "    if False:", "r1_m3_a_failed", "a failed render is recorded"),
    ("R09", "delivery.py", "        ok = l1_sha in inputs.get(chosen, set())", "        ok = False", "r1_b1", "derive loses the sha256 class"),
    ("R10", "binding.py", 'basis=e.get("inputs_basis"))', 'basis="opened")', "r1_m3", "verify ignores the recorded basis"),
    ("R11", "repo.py", "measured\"\n            return res",
     "measured\"\n            pass", "r1_m2_an_unreadable", "an unreadable remote counts as measured"),
    ("R12", "budget.py", "    share = total / quota if quota else 1.0", "    share = total / quota if quota else 0.0", "r1_m10_a_zero", "quota 0 reads as an empty share"),
    # audit round 2
    ("S01", "delivery.py", ' and rnd.get("inputs_basis") == "opened"', "", "r2_m2", "declared-only render gives strong delivery evidence"),
    ("S02", "repo.py", "        if old is not None and blob in old:\n            continue", "        if False:\n            continue", "r2_m1",
     "every pointer is measured again on each push"),
    ("S03", "repo.py", "    old = _tree_blobs(top, old_tip, rel_objects) if old_tip else None", "    old = None", "r2_m1", "old tip ignored"),
    ("S04", "repo.py", '"--depth", ', "", "r1_m2_sync_push_measures", "full history fetched (equivalent for the result)"),
    ("S05", "repo.py", '"--include=" + ",".join(paths[i:i + 40])', '"--all"', "r2_m1_only", "fetch is not limited to the new objects"),
    ("S06", "repo.py", "        old_tip = _remote_tip(top, remote, branch)", "        old_tip = None", "r2_m1", "old remote tip never read"),
    ("S07", "repo.py", '    return first[0] if first and re.fullmatch(r"[0-9a-f]{40,64}", first[0]) else None', "    return None", "r2_m1", "remote tip lookup disabled"),
    ("S08", "repo.py", "        missing = sorted(o for o, sz in added.values() if store.get(o) != sz)", "        missing = []", "r1_m2_sync_push_measures", "missing new object not counted"),
]


def run(m) -> tuple[str, float]:
    mid, fname, old, new, k, _what = m
    p = SRC / fname
    text = p.read_bytes().decode("utf-8")
    crlf = "\r\n" in text
    t = text.replace("\r\n", "\n")
    if old not in t:
        return "NOTFOUND", 0.0
    p.write_bytes(t.replace(old, new, 1).replace("\n", "\r\n" if crlf else "\n").encode("utf-8"))
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", T, "-k", k],
                           cwd=ROOT, capture_output=True, text=True, timeout=900)
        verdict = "SURVIVED" if r.returncode == 0 else ("KILLED" if r.returncode == 1 else f"ERROR({r.returncode})")
    except subprocess.TimeoutExpired:
        verdict = "KILLED(timeout)"
    finally:
        p.write_bytes(text.encode("utf-8"))
    return verdict, time.time() - t0


def main() -> None:
    want = set(sys.argv[1:])
    print("| id | verdict | seconds | what it breaks |\n|---|---|---|---|")
    for m in MUTANTS:
        if want and m[0] not in want:
            continue
        v, s = run(m)
        print(f"| {m[0]} | {v} | {s:.0f} | {m[5]} |", flush=True)


if __name__ == "__main__":
    main()
