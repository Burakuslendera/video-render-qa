"""``verify``: the AR gates that A1 owns (AR01-AR13, AR14, AR15, AR17, AR33; AR41 is an INFO line).

Gates AR16 and AR18+ belong to later packages. Every gate says what it measured; a gate that applies but
cannot be measured is NOTM, never PASS.
"""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from render_qa import gates as rq_gates
from render_qa import provenance as rq_prov

from . import __version__, binding, catalog, delivery, human, ids, quality
from .archive import Archive
from .errors import ConfigError
from .l1_min import L1Invalid, load_l1
from .lint import TEXT_EXTENSIONS, lint_text_object
from .schema import SCHEMA
from .store import is_pointer, pointer_size

TOOL = "motion-archive verify"


def _g(gid, name, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, name, status, value, threshold, None, detail)


def _git(base: Path, *args: str) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", "-C", str(base), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return r.returncode, r.stdout.strip()


def collect_refs(ev: dict, into: set, deferred: set) -> None:
    refs = {s for _p, s, k in ids.iter_strings(ev) if not k and ids.SHA_REF_RE.fullmatch(s)}
    if ev["event"] == "generate":                    # the sweep/1 recipe is named by a bare hash: it is reachable, not an orphan
        refs.add(ids.sha_ref(ev["sweep_sha256"]))
    if ev["event"] == "add" and ev["entry"].get("objects") == "deferred":
        deferred.update(refs)
    else:
        into.update(refs)


def run_verify(arc: Archive, *, quick: bool = False) -> dict:
    cfg = arc.cfg
    events, problems, counts = catalog.read_all(cfg.catalog_dir)
    inputs = {f"catalog/{p.name}": ids.sha256_file(p) for p in sorted(cfg.catalog_dir.glob("*.jsonl"))} \
        if cfg.catalog_dir.is_dir() else {}
    gates: list[dict] = []
    total_lines = sum(counts.values())
    if total_lines == 0:
        gates.append(_g("AR01", "catalog lines parse, match schema and are canonical", "SKIP",
                        detail={"message": "nothing to verify"}))
        return rq_gates.make_result(TOOL, __version__, gates, inputs)

    # AR01 / AR02 ------------------------------------------------------------------------------
    id_probs = [p for p in problems if p.problem.startswith("event_id")]
    line_probs = [p for p in problems if not p.problem.startswith("event_id")]
    fmt = lambda ps: [{"part": p.part, "line": p.line, "problem": p.problem} for p in ps[:10]]
    gates.append(_g("AR01", "catalog lines parse, match schema and are canonical",
                    "FAIL" if line_probs else "PASS", len(line_probs), "== 0",
                    {"lines": total_lines, "problems": fmt(line_probs)}))
    gates.append(_g("AR02", "event ids unique and equal to the hash of their line",
                    "FAIL" if id_probs else "PASS", len(id_probs), "== 0", {"problems": fmt(id_probs)}))
    try:
        f = catalog.fold(events)
    except Exception as e:                        # a retract cycle
        f = None
        gates.append(_g("AR33", "human decisions are confirmed", "FAIL", None, None, {"error": str(e)}))
    # objects ----------------------------------------------------------------------------------------
    files = list(arc.store.all_objects())
    by_hex: dict[str, Path] = {}
    pointers: list[Path] = []
    bad_hash: list[str] = []
    for p in files:
        hexd = p.name.split(".")[0]
        by_hex[hexd] = p
        data = p.read_bytes() if p.stat().st_size < 1024 else None
        if data is not None and is_pointer(data):
            pointers.append(p)
            continue
        if not quick and ids.sha256_file(p) != hexd:
            bad_hash.append(hexd[:12])
    if quick:
        gates.append(_g("AR03", "object hash equals its name", "NOTM", None, None,
                        {"message": "hash gates are not measured with --quick"}))
    else:
        gates.append(_g("AR03", "object hash equals its name", "FAIL" if bad_hash else "PASS", len(bad_hash),
                        "== 0", {"objects": len(files) - len(pointers), "bad": bad_hash[:10]}))
    refs: set[str] = set()
    deferred: set[str] = set()
    for ev in events:
        collect_refs(ev, refs, deferred)
    missing = sorted(r for r in refs if ids.ref_hex(r) not in by_hex)
    d_missing = sorted(r for r in deferred if ids.ref_hex(r) not in by_hex)
    if missing:
        st4 = "FAIL"
    elif d_missing:
        st4 = "WARN"
    else:
        st4 = "PASS"
    gates.append(_g("AR04", "referenced objects exist", st4, len(missing), "== 0",
                    {"missing": [m[7:19] for m in missing[:10]], "objects deferred": len(d_missing)}))
    gates.append(_g("AR05", "objects materialized", "NOTM" if pointers else "PASS", len(pointers), "== 0",
                    {"message": "object is an LFS pointer; run git lfs pull" if pointers else "all objects are real files"}))
    # AR06 -------------------------------------------------------------------------------------------
    if f is not None:
        miss_par, cyc = [], False
        for st in f.entries.values():
            for p in st.parents:
                if p["id"] not in f.entries:
                    miss_par.append(p["id"][:10])
        graph = {i: [p["id"] for p in st.parents if p["id"] in f.entries] for i, st in f.entries.items()}
        color: dict[str, int] = {}

        def dfs(n):
            color[n] = 1
            for m in graph[n]:
                if color.get(m) == 1:
                    return True
                if m not in color and dfs(m):
                    return True
            color[n] = 2
            return False
        import sys
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
        cyc = any(dfs(n) for n in list(graph) if n not in color)
        # a ``generate`` event names the entries it kept; one that is not in the archive is an unfinished acceptance
        # (run ``generate`` with the same request again to finish it): a warning, not an error
        unfinished = sorted(k[:10] for g in f.effective_events("generate") for k in g["kept"] if k not in f.entries)
        gates.append(_g("AR06", "lineage is acyclic and parents exist",
                        "FAIL" if (miss_par or cyc) else ("WARN" if unfinished else "PASS"),
                        len(miss_par) + (1 if cyc else 0), "== 0",
                        {"missing_parents": miss_par[:10], "cycle": cyc, "generate_kept_missing": unfinished[:10]}))
    else:
        gates.append(_g("AR06", "lineage is acyclic and parents exist", "NOTM"))
    # AR07 -------------------------------------------------------------------------------------------
    viol = []
    for ev in events:
        viol.extend(arc.rules.check_json(ev, f"event {ev['event_id'][:8]}", virtual_path=f"{arc.rules.archive_root}/catalog/x.jsonl"))
    for p in files:
        ext = p.suffix.lstrip(".")
        if ext in TEXT_EXTENSIONS and p not in pointers:
            viol.extend(lint_text_object(arc.rules, p.read_bytes(), ext, f"object {p.name[:12]}"))
    gates.append(_g("AR07", "every catalog line and text object passes lint", "FAIL" if viol else "PASS",
                    len(viol), "== 0", {"violations": [{"rule": v.rule, "location": v.location} for v in viol[:10]]}))
    # AR08 -------------------------------------------------------------------------------------------
    looks = bad_looks = 0
    for p in files:
        if p.suffix == ".json" and p not in pointers and p.stat().st_size < 1_000_000:
            try:
                doc = json.loads(p.read_bytes())
            except Exception:
                continue
            if isinstance(doc, dict) and doc.get("schema") == "look/1":
                looks += 1
                b = doc.get("base")
                if not (isinstance(b, str) and ids.SHA_REF_RE.fullmatch(b) and ids.ref_hex(b) in by_hex):
                    bad_looks += 1
    gates.append(_g("AR08", "looks reference existing bases", "SKIP" if not looks else ("FAIL" if bad_looks else "PASS"),
                    bad_looks, "== 0", {"looks": looks}))
    # AR09 -------------------------------------------------------------------------------------------
    used = {ids.ref_hex(r) for r in refs | deferred}
    used |= _nested_refs(by_hex, pointers, used)
    orphans = sorted(h for h in by_hex if h not in used)
    gates.append(_g("AR09", "no orphan objects", "WARN" if orphans else "PASS", len(orphans), "== 0",
                    {"orphans": [o[:12] for o in orphans[:10]]}))
    # AR10 / AR14 / AR15 / AR17 --------------------------------------------------------------------------
    if f is not None:
        _entry_gates(arc, f, by_hex, pointers, quick, gates)
    # AR11 -------------------------------------------------------------------------------------------
    if f is not None:
        gates.append(_ar11(arc, f))
    else:                                   # the fold failed: these gates cannot be measured, never absent
        for gid, name in (("AR10", "stored digests recompute"), ("AR11", "quality matches the gate summaries"),
                          ("AR14", "motion-l1 validates"), ("AR15", "run.json digest and output match"),
                          ("AR17", "observations agree")):
            gates.append(_g(gid, name, "NOTM", None, None, {"message": "the catalog could not be folded"}))
    # AR12 / AR13 / AR41 ---------------------------------------------------------------------------------
    gates.extend(_lfs_gates(arc, files, pointers))
    # AR32 -------------------------------------------------------------------------------------------
    if f is not None:
        docs, weak_ok = delivery.effective_deliveries(arc, f)
        gates.append(delivery.ar32(arc, docs, weak_ok))
    else:
        gates.append(_g("AR32", "delivery evidence grade", "NOTM", None, None, {"message": "the catalog could not be folded"}))
    # AR33 -------------------------------------------------------------------------------------------
    if f is not None:
        gates.append(_ar33(arc, f, events))
        gates.append(binding.ar40_verify_gate(f))
        from . import preview as _preview
        g34 = _preview.ar34_for_verify(arc, f, quick)
        if g34 is not None:
            gates.append(g34)
    gates.sort(key=lambda g: g["id"])
    return rq_gates.make_result(TOOL, __version__, gates, inputs)


_NESTING_SCHEMAS = ("delivery/1", "import-plan/1", "key-map/1")


def _nested_refs(by_hex, pointers, used) -> set:
    """Objects that a delivery, import plan or key map document names (evidence documents, gate documents) are
    reachable, not orphans: follow ``sha256:`` strings inside those documents."""
    ptr = {p.name.split(".")[0] for p in pointers}
    out: set = set()
    todo = [h for h in used if h in by_hex and h not in ptr]
    seen = set(todo)
    while todo:
        h = todo.pop()
        p = by_hex[h]
        if p.suffix != ".json" or p.stat().st_size > 4_000_000:
            continue
        try:
            doc = json.loads(p.read_bytes())
        except ValueError:
            continue
        if not (isinstance(doc, dict) and doc.get("schema") in _NESTING_SCHEMAS):
            continue
        for _path, s, is_key in ids.iter_strings(doc):
            if not is_key and ids.SHA_REF_RE.fullmatch(s):
                r = ids.ref_hex(s)
                if r not in seen:
                    seen.add(r)
                    out.add(r)
                    if r in by_hex:
                        todo.append(r)
    return out


def _entry_gates(arc, f, by_hex, pointers, quick, gates):
    ptr_hex = {p.name.split(".")[0] for p in pointers}
    bad10, bad14, bad15, checked = [], [], [], 0
    disagree = []
    run_checked = 0
    for st in f.entries.values():
        base = None
        for o in st.observations:
            en = o["entry"]
            l1 = en["layers"].get("L1")
            if en["kind"] == "motion" and l1 and en["objects"] == "stored":
                h = ids.ref_hex(l1["object"])
                if h in by_hex and h not in ptr_hex and not quick:
                    checked += 1
                    try:
                        info = load_l1(by_hex[h])
                    except L1Invalid:
                        bad14.append(st.id)
                        continue
                    if info.digest != l1["motion_digest"] or st.id != ids.motion_id(info.digest):
                        bad10.append(st.id)
            elif en["kind"] == "take" and en["layers"].get("L1take") and en["objects"] == "stored":
                h = ids.ref_hex(en["layers"]["L1take"]["object"])
                if h in by_hex and h not in ptr_hex and not quick:
                    checked += 1
                    if st.id != ids.take_id(h):
                        bad10.append(st.id)
            prov = en["provenance"]
            ro = prov.get("run_object")
            if ro and ids.ref_hex(ro) in by_hex and ids.ref_hex(ro) not in ptr_hex:
                run_checked += 1
                try:
                    rec = rq_prov.validate_record(json.loads(by_hex[ids.ref_hex(ro)].read_bytes()))
                except Exception:
                    bad15.append(st.id)
                    continue
                outs = set((rec.get("outputs") or {}).values())
                l1sha = ids.ref_hex(l1["object"]) if l1 else None
                ext_ok = any(any(x.startswith(p["id"][2:]) for x in outs) for p in en["parents"]
                             if p["relation"] == "extract")
                if rec["digest"] != prov.get("run_digest") or not (l1sha in outs or ext_ok):
                    bad15.append(st.id)
            if base is None:
                base = en
            else:
                a, b = base["layers"], en["layers"]
                if a.get("L0") != b.get("L0") or a.get("L2") != b.get("L2"):
                    disagree.append(st.id)
    if quick:
        for gid, name in (("AR10", "stored digests recompute"), ("AR14", "motion-l1 validates")):
            gates.append(_g(gid, name, "NOTM", None, None, {"message": "hash gates are not measured with --quick"}))
    else:
        gates.append(_g("AR10", "stored digests recompute", "FAIL" if bad10 else ("SKIP" if not checked else "PASS"),
                        len(bad10), "== 0", {"checked": checked, "bad": [x[:10] for x in bad10[:10]]}))
        gates.append(_g("AR14", "motion-l1 validates", "FAIL" if bad14 else ("SKIP" if not checked else "PASS"),
                        len(bad14), "== 0", {"checked": checked, "bad": [x[:10] for x in bad14[:10]]}))
    gates.append(_g("AR15", "run.json digest and output match", "FAIL" if bad15 else ("SKIP" if not run_checked else "PASS"),
                    len(bad15), "== 0", {"checked": run_checked}))
    gates.append(_g("AR17", "observations agree", "WARN" if disagree else "PASS", len(set(disagree)), "== 0",
                    {"entries": sorted(set(disagree))[:10]}))


def _ar11(arc, f):
    bad = []
    n = 0
    notm = 0
    for st in f.entries.values():
        for o in st.observations:
            en = o["entry"]
            n += 1
            exp = quality.compute_quality(en["provenance"], en["gates"], arc.cfg.required_gates)
            if en["quality_at_add"] == "final" and exp != "final":
                bad.append(st.id[:10])
            if en["group"] == "stable":
                try:
                    verdict, _ = quality.classify(en["gates"], arc.cfg.applies(en["kind"]))
                except ConfigError:
                    notm += 1
                    continue
                if verdict != "stable":
                    bad.append(st.id[:10])
    st_ = "FAIL" if bad else ("NOTM" if notm else "PASS")
    return _g("AR11", "quality and group labels consistent", st_, len(bad), "== 0", {"observations": n, "bad": bad[:10]})


def _lfs_gates(arc, files, pointers):
    base = arc.cfg.base
    rc, top = _git(base, "rev-parse", "--show-toplevel")
    out = []
    if rc != 0:
        out.append(_g("AR12", "objects stored through LFS", "SKIP", detail={"message": "not a git work tree"}))
    else:
        rel = (arc.cfg.objects_dir / "00" / "00" / "x.npz").resolve().relative_to(Path(top).resolve()).as_posix()
        rc2, attr = _git(base, "check-attr", "filter", "--", rel)
        val = attr.rsplit(":", 1)[-1].strip() if rc2 == 0 else "unknown"
        out.append(_g("AR12", "objects stored through LFS", "PASS" if val == "lfs" else "FAIL", val, "== lfs",
                      {"path_checked": "objects/sha256/00/00/x.npz"}))
    total = 0
    for p in files:
        sz = p.stat().st_size
        if p in pointers:
            sz = pointer_size(p.read_bytes()) or sz
        total += sz
    quota = float(arc.cfg.lfs_quota_gib) * (1 << 30)
    share = total / quota if quota else 1.0
    st = "FAIL" if share >= 0.9 else ("WARN" if share >= 0.5 else "PASS")
    out.append(_g("AR13", "repo LFS storage share", st, round(share, 6), "WARN >= 0.5, FAIL >= 0.9",
                  {"bytes": total, "quota_gib": arc.cfg.lfs_quota_gib}))
    out.append(_g("AR41", "LFS bandwidth", "INFO", detail={"message": "bandwidth not measurable locally"}))
    return out


def _ar33(arc, f, events):
    decisions = [e for e in events if e["event"] in human.DECISION_EVENTS or
                 (e["event"] == "retract" and catalog.needs_confirmation(f.events, e["target_event"]))]
    if not decisions:
        return _g("AR33", "human decisions are confirmed", "SKIP", detail={"decisions": 0})
    fails, unverifiable, terminal, log = [], 0, 0, 0
    text = None
    log_state = "unset"
    if arc.cfg.log_file is not None:
        try:
            text = human.read_log_file(arc.cfg.log_file)
            log_state = "read"
        except human.ConfirmationRefused:
            log_state = "unreadable"
    for e in decisions:
        eid = e["event_id"]
        if eid in f.problems:
            fails.append({"event": eid[:12], "problems": f.problems[eid][:3]})
            continue
        conf = e["confirmation"]
        if conf["mode"] == "terminal":
            terminal += 1
        else:
            log += 1
            if text is None:
                unverifiable += 1
            else:
                ok, reason = human.verify_log_confirmation(text, e, conf)
                if not ok:
                    fails.append({"event": eid[:12], "problems": [reason]})
    # one effective select per video and slot: a second one must be retracted first
    per_slot: dict[tuple, list[str]] = {}
    for e in f.effective_events("select"):
        per_slot.setdefault((e["video"], e["slot"]), []).append(e["event_id"][:12])
    for (v, sl), evs in sorted(per_slot.items()):
        if len(evs) > 1:
            fails.append({"event": evs[0], "problems": [f"{len(evs)} effective select events for one video and slot"]})
    detail = {"decisions": len(decisions), "terminal": terminal, "log": log, "log_file": log_state,
              "note": "terminal mode cannot prove a person typed (a written line or injected keystrokes look the same on "
                      "disk); log mode is a self-check against a file the user controls"}
    if fails:
        detail["failed"] = fails[:10]
        return _g("AR33", "human decisions are confirmed", "FAIL", len(fails), "== 0", detail)
    if unverifiable:
        detail["unverifiable_log_events"] = unverifiable
        return _g("AR33", "human decisions are confirmed", "NOTM", unverifiable, "== 0", detail)
    if terminal:
        detail["terminal_issuance_not_verifiable"] = terminal
        return _g("AR33", "human decisions are confirmed", "WARN", terminal, "== 0 terminal decisions", detail)
    return _g("AR33", "human decisions are confirmed", "PASS", 0, "== 0", detail)
