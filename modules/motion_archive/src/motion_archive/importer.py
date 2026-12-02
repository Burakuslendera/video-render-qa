"""``import-legacy``: plan, approve, apply.

plan     scans the configured root with an adapter, gates every candidate on the CPU, groups them
         (``used`` / ``stable`` / ``excluded``) and writes one ``import-plan/1`` object plus a ``plan`` event. The source
         tree is only read. Real file names never enter a document (candidates are named by a hash id).
approve  records a ``plan-approve`` decision; it carries a human confirmation or it is inert (see ``human.py``).
apply    needs a confirmed ``plan-approve``, re-checks every source hash, checks AR16 and lint for the WHOLE batch
         before the first write, writes the deterministic originals zip (outside the repository) and only then the
         objects and catalog lines. Nothing is deleted, moved or changed in the source tree.
"""
from __future__ import annotations

import fnmatch
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from render_qa import gates as rq_gates

from . import __version__, delivery as dlv, ids, normalise, quality
from .adapters import AdapterError, Candidate, LegacyRecord, resolve
from .addcmd import AddRequest, _json_bytes, _provenance_explicit, _source_paths, add_motion
from .archive import Archive
from .errors import ArchiveError, ConfigError, GateFailure, IOFailure, UsageError
from .gates_runner import GateConfig, run_gates_detailed
from .l1 import write_l1
from .lint import require_clean
from .repo import toplevel

GROUPS_IN = ("used", "stable")


# ---------------------------------------------------------------- small helpers

def pending_dir(arc: Archive) -> Path:
    return arc.cfg.archive_dir / ".pending"


def _model_bytes(rec: LegacyRecord) -> bytes:
    if rec.model_xml is None or not Path(rec.model_xml).is_file():
        raise AdapterError("the record has no model file")
    return Path(rec.model_xml).read_bytes()


def _l0_doc(rec: LegacyRecord, model_sha: str) -> dict:
    l0 = json.loads(json.dumps(rec.l0))
    l0["model_sha256"] = model_sha
    want = {"model_sha256", "seed", "controller", "sim", "synthetic"}
    if set(l0) != want:
        raise UsageError("an adapter's l0 must hold exactly: " + ", ".join(sorted(want - {"model_sha256"})))
    return l0


def _write_motion(part, path: Path, model_sha: str, synthetic: bool):
    a = part.arrays
    return write_l1(path, t_tick=a["t_tick"], qpos=a["qpos"], qvel=a["qvel"], model_sha256=model_sha,
                    joint_names=part.joint_names, synthetic=synthetic, ctrl=a.get("ctrl"),
                    act_force=a.get("act_force"), contact_flags=a.get("contact_flags"),
                    contact_names=a.get("contact_names"))


def _rel(root: Path, p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        raise AdapterError("an original lies outside the import root") from None


def _originals_info(root: Path, rec: LegacyRecord) -> list[dict]:
    out = []
    for o in rec.originals:
        out.append({"name_sha256": ids.sha256_bytes(_rel(root, o).encode("utf-8")), "sha256": ids.sha256_file(o),
                    "size": Path(o).stat().st_size})
    return sorted(out, key=lambda d: d["name_sha256"])


def _attach_rules(adapter: Any, arc: Archive) -> None:
    if hasattr(adapter, "rules"):
        adapter.rules = arc.rules


def candidate_ref(root_name: str, rel: str) -> str:
    return dlv.ref_id(root_name, dlv.path_hash(rel))


@dataclass
class Row:
    """Console row of the plan table. Real file names live here only (stdout), never in a stored document."""
    ref: str
    rel_path: str
    kind: str
    group: str
    reason: str
    bytes: int
    gates: str
    weak: int
    bad: int = 0


@dataclass
class PlanResult:
    sha: str
    doc: dict
    rows: list
    ar38: dict
    event: dict
    notes: list = field(default_factory=list)
    ar32: dict | None = None


# ---------------------------------------------------------------- plan

def _known_answers(specs: Sequence[str]) -> list[tuple[str, str, str]]:
    out = []
    for s in specs:
        rel, sep, rest = s.rpartition(":")
        gate, eq, verdict = rest.partition("=")
        if not (sep and eq and rel and gate and verdict in ("PASS", "WARN", "FAIL", "SKIP", "NOTM")):
            raise UsageError("--expect must look like relative/path:GATE=VERDICT")
        out.append((rel.replace("\\", "/"), gate, verdict))
    return out


def make_plan(arc: Archive, adapter: Any, root_name: str, delivery_files: Sequence[Path], *,
              scan_globs: Sequence[str] = (), expects: Sequence[str] = (), workers: int = 0,
              lock_wait: float = 60.0) -> PlanResult:
    cfg = arc.cfg
    root = cfg.named_root(root_name)
    gcfg = GateConfig.from_config(cfg)
    _attach_rules(adapter, arc)
    expect = _known_answers(expects)
    fp_before = normalise.tree_fingerprint(root)
    cands = [c for c in adapter.scan(root) if not scan_globs or any(fnmatch.fnmatch(c.rel_path, g) for g in scan_globs)]
    cands.sort(key=lambda c: c.rel_path)
    if not cands:
        raise GateFailure("no import candidates found")
    for kind in sorted({c.kind for c in cands}):
        gcfg.applies_for(kind)                              # a kind with no applicability row: exit 2
    dels = [dlv.normalise_delivery(arc, Path(f), store=False) for f in delivery_files]
    ev_cache = {k: v for d in dels for k, v in d.evidence_docs.items()}
    reach = dlv.chains(arc, [d.doc for d in dels], ev_cache) if dels else {}
    results, rows, errors, cache = [], [], [], {}
    summaries_by_rel: dict[str, dict] = {}
    _mk(pending_dir(arc))
    with tempfile.TemporaryDirectory(prefix="ma-plan-", dir=str(pending_dir(arc))) as td:
        work = Path(td)
        for n, c in enumerate(cands):
            try:
                pc, row, summ, docs = _evaluate(arc, adapter, gcfg, root, root_name, c, work / f"c{n}", reach, workers)
            except AdapterError as e:
                errors.append(str(e))
                continue
            results.append(pc)
            rows.append(row)
            summaries_by_rel[c.rel_path] = summ
            cache.update(docs)
    if errors:
        raise GateFailure(f"{len(errors)} candidate(s) could not be loaded: " + "; ".join(sorted(set(errors))[:5]))
    for rel, gate, want in expect:
        got = summaries_by_rel.get(rel, {}).get(gate)
        if got is None or got["verdict"] != want:
            raise GateFailure(f"known answer differs: {gate} of a named candidate is "
                              f"{'not measured' if got is None else got['verdict']}, expected {want}")
    totals = {"used": 0, "stable": 0, "excluded": 0, "bytes": 0}
    for pc in results:
        totals[pc["group"]] += 1
        if pc["group"] in GROUPS_IN:
            totals["bytes"] += pc["bytes"]
    ar32 = dlv.ar32(arc, [d.doc for d in dels], set(), ev_cache)          # informational: no weak link approved yet
    doc = {"schema": "import-plan/1", "adapter": adapter.name, "root": root_name,
           "deliveries": sorted(d.sha for d in dels), "candidates": results, "totals": totals,
           "ar32_at_plan": {"status": ar32["status"], "detail": ar32.get("detail")},
           "applies": {k: list(v) for k, v in sorted(gcfg.applies.items())}}
    body = _json_bytes(doc)
    require_clean(arc.store.lint(body, "json", "import plan"))
    fp_after = normalise.tree_fingerprint(root)
    ar38 = _ar38(fp_before == fp_after, None)
    if fp_before != fp_after:
        raise GateFailure("AR38: the source tree changed while the plan was made")
    with arc.lock(lock_wait):
        arc.clean_partials()
        for f in delivery_files:                             # evidence and delivery documents become objects now
            d = dlv.normalise_delivery(arc, Path(f), store=True)
            dlv.add_delivery_event(arc, d, origin="manual", lock_wait=lock_wait, locked=True)
        ref = arc.store.put(body, "json", label="import plan")
        ev = arc.append("plan", {"doc": ref, "totals": totals})
    sha = ref[7:]
    cdir = pending_dir(arc) / f"import-{sha[:12]}" / "gates"
    cdir.mkdir(parents=True, exist_ok=True)
    for hexd, data in cache.items():
        (cdir / f"{hexd}.json").write_bytes(data)
    return PlanResult(sha, doc, rows, ar38, ev, ar32=ar32)


def _mk(p: Path) -> bool:
    p.mkdir(parents=True, exist_ok=True)
    return True


def _evaluate(arc, adapter, gcfg: GateConfig, root: Path, root_name: str, c: Candidate, work: Path, reach: Mapping,
              workers: int):
    work.mkdir(parents=True, exist_ok=True)
    rec = adapter.load(c)
    if c.kind == "take":
        if rec.take_file is None or not Path(rec.take_file).is_file():
            raise AdapterError("a take candidate needs its take file")
        if not rec.motions:
            raise AdapterError("a take candidate needs at least one extracted motion")
    elif len(rec.motions) != 1:
        raise AdapterError("a motion or reference candidate holds exactly one motion part")
    mbytes = _model_bytes(rec)
    msha = ids.sha256_bytes(mbytes)
    l0 = _l0_doc(rec, msha)
    l1s: list[tuple[Any, Path, Any]] = []
    for i, part in enumerate(rec.motions):
        p = work / f"motion{i}.npz"
        info = _write_motion(part, p, msha, bool(l0["synthetic"]))
        l1s.append((part, p, info))
    docs: dict[str, bytes] = {}
    mkind = "motion" if c.kind == "take" else c.kind
    mgate = run_gates_detailed({p: Path(rec.model_xml) for _, p, _ in l1s}, mkind, gcfg, workers,
                               rules_archive=arc, base=arc.cfg.base, work=work)
    motion_groups, motions_out = [], []
    for part, p, info in l1s:
        run = mgate[p]
        g, why = quality.classify(run.summaries, gcfg.applies_for(mkind))
        motion_groups.append(g)
        docs.update(run.doc_bytes)
        app = gcfg.applies_for(mkind)
        motions_out.append({"label": part.label, "motion_id": ids.motion_id(info.digest),
                            "gates": {k: _brief(v) for k, v in sorted(run.summaries.items()) if k in app},
                            "gate_docs": {k: v["doc"] for k, v in sorted(run.summaries.items())
                                          if v.get("doc") and k in app}})
    if c.kind == "take":
        trun = run_gates_detailed({Path(rec.take_file): Path(rec.model_xml)}, "take", gcfg, workers,
                                  rules_archive=arc, base=arc.cfg.base, work=work)[Path(rec.take_file)]
        docs.update(trun.doc_bytes)
        summ = trun.summaries
        group, reason = quality.classify(summ, gcfg.applies_for("take"), motion_groups)
        take_sha = ids.sha256_file(rec.take_file)
        take_id = ids.take_id(take_sha)
        nbytes = Path(rec.take_file).stat().st_size + sum(p.stat().st_size for _, p, _ in l1s)
    else:
        run = mgate[l1s[0][1]]
        summ = run.summaries
        group, reason = quality.classify(summ, gcfg.applies_for(c.kind))
        take_id = None
        nbytes = l1s[0][1].stat().st_size
    nbytes += len(mbytes)
    ref = candidate_ref(root_name, c.rel_path)
    chain = reach.get(ref)
    weak: list[str] = []
    bad: list[str] = []
    if chain is not None:
        group, reason = "used", "used by a delivery"
        weak = sorted({e.to for e in dlv.weak_edges(chain)})
        bad = sorted({e.to for e in dlv.bad_edges(chain)})
    applicable = gcfg.applies_for(c.kind)
    pc = {"ref": ref, "kind": c.kind, "group": group, "reason": reason,
          "gates": {k: _brief(v) for k, v in sorted(summ.items()) if k in applicable},
          "gate_docs": {k: v["doc"] for k, v in sorted(summ.items()) if v.get("doc") and k in applicable},
          "evidence_chain": [{"to": e.to, "class": e.cls, "grade": e.grade} for e in (chain or [])],
          "weak": weak, "unapprovable": bad, "bytes": int(nbytes), "originals": _originals_info(root, rec), "motions": motions_out,
          "take_id": take_id}
    row = Row(ref, c.rel_path, c.kind, group, reason, int(nbytes),
              " ".join(f"{k}={v['verdict']}" for k, v in sorted(summ.items()) if k in applicable), len(weak), len(bad))
    return pc, row, summ, docs


def _brief(s: Mapping[str, Any]) -> dict:
    return {"status": s["status"], "verdict": s["verdict"]}


def _ar38(untouched: bool, zip_ok: bool | None, *, in_repo: bool = False) -> dict:
    bad = (not untouched) or zip_ok is False or in_repo
    return rq_gates.make_gate("AR38", "originals untouched and zipped", "FAIL" if bad else "PASS", int(bad), "== 0", None,
                              {"source_tree_unchanged": untouched, "zip_verified": zip_ok, "zip_inside_repo": in_repo})


# ---------------------------------------------------------------- approve

def approve_plan(arc: Archive, plan_hex: str, *, weak_ok: Sequence[str] = (), drop: Sequence[str] = (),
                 confirmation: Mapping[str, Any], lock_wait: float = 60.0) -> dict:
    """Write a ``plan-approve`` event. It is inert unless ``confirmation`` is valid for this decision."""
    plan = _load_plan(arc, plan_hex)
    refs = {c["ref"] for c in plan["candidates"]}
    weak_known = {w for c in plan["candidates"] for w in c["weak"]}
    never = {w for c in plan["candidates"] for w in c.get("unapprovable", [])}
    for w in weak_ok:
        if w in never:
            raise UsageError("a weak_ok entry names a link whose evidence is invalid or not measured; "
                             "such a link can never be approved")
    for r in drop:
        if r not in refs:
            raise UsageError("a drop entry names no candidate of the plan")
    for w in weak_ok:
        if w not in weak_known and w not in refs:
            raise UsageError("a weak_ok entry names no weak link of the plan")
    with arc.lock(lock_wait):
        arc.clean_partials()
        return arc.append("plan-approve", {"plan_sha256": plan_hex, "weak_ok": sorted(set(weak_ok)),
                                           "drop": sorted(set(drop)), "confirmation": dict(confirmation)})


def _load_plan(arc: Archive, plan_hex: str) -> dict:
    if not ids.HEX64_RE.fullmatch(plan_hex):
        raise UsageError("the plan id must be 64 hex characters")
    p = arc.store.find(plan_hex)
    if p is None:
        raise GateFailure("no such plan in the archive")
    try:
        doc = json.loads(p.read_bytes())
    except ValueError:
        raise GateFailure("the plan object cannot be read (LFS pointer? run git lfs pull)") from None
    if doc.get("schema") != "import-plan/1":
        raise GateFailure("the object is not an import-plan/1 document")
    return doc


# ---------------------------------------------------------------- apply

@dataclass
class ApplyResult:
    added: list = field(default_factory=list)        # [(candidate ref, [entry ids], [new flags])]
    blocked: list = field(default_factory=list)
    invalid: list = field(default_factory=list)      # candidates whose evidence is invalid or not measured
    dropped: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    report: dict = field(default_factory=dict)
    zip_sha256: str | None = None

    def doc(self) -> dict:
        return rq_gates.make_result("motion-archive import-legacy apply", __version__, self.gates)


def _zip_root(arc: Archive) -> Path:
    spec = arc.cfg.section("import").get("originals_zip_root")
    if not (isinstance(spec, dict) and isinstance(spec.get("env"), str)):
        raise ConfigError("import.originals_zip_root must be { env = \"NAME\" }")
    val = os.environ.get(spec["env"], "")
    if not val.strip():
        raise ConfigError(f"environment variable {spec['env']} of import.originals_zip_root is undefined or empty")
    p = Path(val)
    if normalise.zip_inside_repo(p, toplevel(arc.cfg.base), arc.cfg.base):
        raise UsageError("the originals zip folder must be outside the repository")
    return p


def _provenance(rec: LegacyRecord, plan_ref: str, zip_sha: str, refs: Mapping[str, Any]) -> dict:
    p = rec.provenance or {}
    reason = "legacy: not recorded"

    def repo(name):
        r = dict((p.get("repos") or {}).get(name) or {})
        out = {"commit": r.get("commit"), "dirty": r.get("dirty"), "tree_hash": r.get("tree_hash")}
        if any(v is None for v in out.values()):
            out["reason"] = r.get("reason") or reason
        return out
    tools = dict(p.get("tools") or {"mujoco": None, "numpy": None, "python": None})
    notes = dict(p.get("tool_notes") or {})
    for k, v in tools.items():
        if v is None and k not in notes:
            notes[k] = reason
    out = {"source": "legacy", "repos": {"engine": repo("engine"), "producer": repo("producer")},
           "tools": tools, "tool_notes": notes,
           "backend": p.get("backend") or {"kind": "cpu", "device": None, "reason": "legacy record: backend not recorded"},
           "threads": p.get("threads") or {"omp": None, "mujoco": None, "warp_streams": None, "reason": reason},
           "platform": p.get("platform") or {"os": "unknown", "machine": "unknown"},
           "run_digest": None, "source_paths": [],
           "legacy": {"plan": plan_ref, "originals_zip_sha256": zip_sha, **refs}}
    return out


def apply_plan(arc: Archive, plan_hex: str, *, lock_wait: float = 60.0, workers: int = 0) -> ApplyResult:
    cfg = arc.cfg
    f = arc.fold()
    approvals = [e for e in f.effective_events("plan-approve") if e["plan_sha256"] == plan_hex]
    if not approvals:
        raise GateFailure("plan not approved: no confirmed plan-approve names this plan")
    plan = _load_plan(arc, plan_hex)
    weak_ok = {w for a in approvals for w in a["weak_ok"]}
    drop = {d for a in approvals for d in a["drop"]}
    adapter = resolve(plan["adapter"], cfg)
    _attach_rules(adapter, arc)
    root_name = plan["root"]
    root = cfg.named_root(root_name)
    zip_dir = _zip_root(arc)
    fp_before = normalise.tree_fingerprint(root)
    scanned = {candidate_ref(root_name, c.rel_path): c for c in adapter.scan(root)}
    res = ApplyResult()
    chosen: list[dict] = []
    for pc in plan["candidates"]:
        if pc["group"] not in GROUPS_IN:
            continue
        if pc["ref"] in drop:
            res.dropped.append(pc["ref"])
        elif any(e["grade"] in ("invalid", "notm") for e in pc["evidence_chain"]) or pc.get("unapprovable"):
            res.invalid.append(pc["ref"])                    # AR32 FAIL: never taken, whatever was approved
        elif any(w not in weak_ok for w in pc["weak"]):
            res.blocked.append(pc["ref"])
        else:
            chosen.append(pc)
    deliveries = []
    for hexd in plan["deliveries"]:
        d = dlv._load_doc(arc, "sha256:" + hexd)
        if d is None:
            raise GateFailure("a delivery document of the plan is missing")
        deliveries.append(d)
    res.gates.append(dlv.ar32(arc, deliveries, weak_ok))
    pend = pending_dir(arc) / f"import-{plan_hex[:12]}"
    # ---- preflight: nothing is written until the whole batch passes -----------------------------------
    _mk(pending_dir(arc))
    work = Path(tempfile.mkdtemp(prefix="ma-apply-", dir=str(pending_dir(arc))))
    try:
        loaded = []
        ar16 = normalise.Ar16()
        for pc in chosen:
            c = scanned.get(pc["ref"])
            if c is None:
                raise GateFailure("a planned source no longer exists; plan again")
            rec = adapter.load(c)
            have = {o["name_sha256"]: o["sha256"] for o in _originals_info(root, rec)}
            want = {o["name_sha256"]: o["sha256"] for o in pc["originals"]}
            if have != want:
                raise GateFailure("a source file differs from the plan (hash mismatch); nothing was written")
            mbytes = _model_bytes(rec)
            msha = ids.sha256_bytes(mbytes)
            l0 = _l0_doc(rec, msha)
            cw = work / pc["ref"]
            cw.mkdir(parents=True, exist_ok=True)
            infos = []
            for i, part in enumerate(rec.motions):
                p = cw / f"motion{i}.npz"
                info = _write_motion(part, p, msha, bool(l0["synthetic"]))
                infos.append((part, p, info))
            if [ids.motion_id(i.digest) for _, _, i in infos] != [m["motion_id"] for m in pc["motions"]]:
                raise GateFailure("a record produces other motion ids than the plan; plan again")
            for km in rec.key_map.values():
                km.value_map = {**km.value_map, **{k: v for k, v in rec.value_map.items()}}
                ar16.add(normalise.check_normalisation(km))
            gate_files = []
            wanted_docs = {*pc["gate_docs"].values(), *(r for m in pc["motions"] for r in m["gate_docs"].values())}
            for ref in sorted(wanted_docs):
                src = pend / "gates" / f"{ids.ref_hex(ref)}.json"
                if not src.is_file() or ids.sha256_file(src) != ids.ref_hex(ref):
                    raise GateFailure("a cached gate document is missing; run the plan again")
                gate_files.append(src)
            for km in rec.key_map.values():
                require_clean(arc.store.lint(_json_bytes(km.new_doc), "json", "normalised record"))
            loaded.append((pc, rec, l0, mbytes, cw, infos, sorted(set(gate_files))))
        res.gates.append(rq_gates.make_gate("AR16", "normalisation covers every leaf", "FAIL" if not ar16.ok else "PASS",
                                            ar16.missing + ar16.extra + ar16.value_diffs + ar16.unrecomputable
                                            + ar16.recompute_diffs, "== 0", None, ar16.as_detail()))
        if not ar16.ok:
            res.report = {"schema": "import-report/1", "ar16": ar16.as_detail(), "written": False}
            raise ApplyAbort(res)
        members: dict[str, Path] = {}
        for pc, rec, *_ in loaded:
            for o in rec.originals:
                members[f"{root_name}/{_rel(root, o)}"] = Path(o)
        zname = f"originals-{plan_hex[:12]}.zip"
        zinfo = normalise.write_originals_zip(zip_dir / zname, members) if members else None
        zip_sha = zinfo["sha256"] if zinfo else ids.sha256_bytes(b"")
        members_doc = {"schema": "import-report/1", "plan": "sha256:" + plan_hex, "originals_zip_sha256": zip_sha,
                       "members": zinfo["members"] if zinfo else [], "candidates_written": len(loaded),
                       "blocked": len(res.blocked), "invalid_evidence": len(res.invalid), "dropped": len(res.dropped),
                       "ar16": {"ok": ar16.ok, "leaves": ar16.leaves}}
        report_body = _json_bytes(members_doc)
        require_clean(arc.store.lint(report_body, "json", "import report"))
        with arc.lock(lock_wait):
            arc.clean_partials()
            report_ref = arc.store.put(report_body, "json", label="import report")
        # ---- write -------------------------------------------------------------------------------------
        n_new = n_existing = clashes = 0
        for pc, rec, l0, mbytes, cw, infos, gate_files in loaded:
            made = _write_candidate(arc, plan_hex, pc, rec, l0, mbytes, cw, infos, gate_files, root, root_name, zip_sha,
                                    lock_wait, report_ref)
            res.added.append((pc["ref"], [m[0] for m in made], [m[1] for m in made]))
            n_new += sum(1 for m in made if m[1])
            n_existing += sum(1 for m in made if not m[1])
            clashes += sum(m[2] for m in made)
        fp_after = normalise.tree_fingerprint(root)
        zip_ok = normalise.verify_originals_zip(zip_dir / zname, zinfo) if zinfo else None
        res.gates.append(_ar38(fp_before == fp_after, zip_ok))
        res.zip_sha256 = zip_sha
        res.report = {"schema": "import-report/1", "new": n_new, "existing": n_existing, "alias_clashes": clashes,
                      "blocked": len(res.blocked), "invalid_evidence": len(res.invalid), "dropped": len(res.dropped), "ar16": ar16.as_detail(),
                      "bytes": sum(pc["bytes"] for pc, *_ in loaded), "originals_zip_sha256": zip_sha,
                      "originals_zip_members": len(zinfo["members"]) if zinfo else 0, "report_object": report_ref,
                      "next": "run the restore drill after this first import (README: drill)"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


class ApplyAbort(ArchiveError):
    """The batch failed a gate before any write (AR16): exit 1, nothing was written."""
    code = 1

    def __init__(self, result: ApplyResult):
        self.result = result
        super().__init__("AR16 failed: the normalisation does not cover every leaf; nothing was written")


def _write_candidate(arc, plan_hex, pc, rec, l0, mbytes, cw, infos, gate_files, root, root_name, zip_sha, lock_wait,
                     report_ref):
    """Write one candidate. Returns ``[(entry id, is_new, alias_clash 0/1)]``."""
    group = pc["group"]
    plan_ref = "sha256:" + plan_hex
    # normalised copies and the key map are objects; the entry names them by hash
    norm_refs, kmaps = [], []
    for km in rec.key_map.values():
        norm_refs.append(arc.store.put(_json_bytes(km.new_doc), "json", label="normalised record"))
    kdoc = normalise.key_map_doc(rec.key_map.values(), None)
    kref = arc.store.put(_json_bytes(kdoc), "json", label="key map")
    refs = {"key_map": kref, "normalised": norm_refs, "import_report": report_ref}
    out = []
    prov = _provenance(rec, plan_ref, zip_sha, refs)
    pfile = cw / "prov.json"
    pfile.write_bytes(_json_bytes(prov))
    sources = [f"{root_name}:{_rel(root, o)}" for o in rec.originals]
    l0f, mf = cw / "l0.json", cw / "model.xml"
    l0f.write_bytes(_json_bytes(l0))
    mf.write_bytes(mbytes)
    alias_taken = set(arc.fold().alias_index)
    take = None
    parents: list[str] = []
    if pc["kind"] == "take":
        take_hex = {ids.ref_hex(r) for r in pc["gate_docs"].values()}
        tid, was_new = _add_take(arc, rec, l0, mbytes, group, pc, prov, sources, _files_for(gate_files, take_hex),
                                 root_name, cw, lock_wait)
        out.append((tid, was_new, 0))
        take = {"id": tid, "label": "take"}
    kind = pc["kind"] if pc["kind"] in ("motion", "reference") else "motion"
    for part, p, info in infos:
        aliases, clash = [], 0
        if rec.alias:
            a = rec.alias if len(infos) == 1 else f"{rec.alias}-{part.label}".lower()
            if ids.ALIAS_RE.fullmatch(a) and not arc.rules.check_text(a, "alias"):
                if a in alias_taken:
                    clash = 1
                else:
                    aliases = [a]
        mparents = []
        if take:
            mparents = [f"{take['id']}:extract:" + ids.sha256_bytes(ids.canonical_json(
                {"label": part.label, "adapter": plan_ref}))]
        req = AddRequest(l1=p, model=mf, l0=l0f, provenance=pfile, sources=sources,
                         gates=_files_for(gate_files, _motion_docs(pc, part)), title=None,
                         aliases=aliases, group=group, parents=mparents, kind=kind, redact_sources=True,
                         take=({"id": take["id"], "label": part.label} if take else None))
        r = add_motion(arc, req, lock_wait=lock_wait)
        out.append((r.entry_id, r.new, clash))
    return out


def _motion_docs(pc, part) -> set:
    return {ids.ref_hex(r) for m in pc["motions"] if m["label"] == part.label for r in m["gate_docs"].values()}


def _files_for(gate_files, hexes: set) -> list:
    return [Path(g) for g in gate_files if Path(g).stem in hexes]


def _add_take(arc, rec, l0, mbytes, group, pc, prov, sources, gate_files, root_name, cw, lock_wait):
    cfg = arc.cfg
    tb = Path(rec.take_file).read_bytes()
    tsha = ids.sha256_bytes(tb)
    tid = ids.take_id(tsha)
    pf = cw / "take-prov.json"
    prov = dict(prov)
    prov["source_paths"] = []
    pf.write_bytes(_json_bytes(prov))
    ns = type("R", (), {"provenance": pf})()
    prov = _provenance_explicit(arc, ns)
    prov["source_paths"] = _source_paths(arc, sources, True)
    summaries: dict[str, dict] = {}
    objs = [(tb, "npz", "take"), (mbytes, "xml", "model"), (_json_bytes(l0), "json", "L0 source")]
    for gp in gate_files:
        doc = rq_gates.read(gp)
        from .addcmd import sanitize_gate_doc
        clean = sanitize_gate_doc(arc, doc)
        gb = _json_bytes(clean)
        ref = ids.sha_ref(ids.sha256_bytes(gb))
        for g in doc["gates"]:
            if g["id"] not in pc["gates"]:
                continue                                         # the take's own gates only; motion gates belong to the children
            det = g.get("detail") or {}
            from .addcmd import _summary_value
            summaries[g["id"]] = {"status": g["status"],
                                  "verdict": quality.measured_verdict(g["status"], det.get("verdict") if isinstance(det, dict) else None),
                                  "value": _summary_value(g.get("value")), "threshold": g.get("threshold"),
                                  "tool": doc["tool"], "tool_version": doc["tool_version"], "doc": ref}
        objs.append((gb, "json", "gate document"))
    layers = {"L0": {"model": ids.sha_ref(ids.sha256_bytes(mbytes)),
                     "source": ids.sha_ref(ids.sha256_bytes(_json_bytes(l0))),
                     "recipe_sha256": ids.sha256_bytes(json.dumps({k: v for k, v in l0.items() if k != "seed"},
                                                                  sort_keys=True, separators=(",", ":")).encode())},
              "L1take": {"object": ids.sha_ref(tsha), "format": "npz"}}
    q = quality.compute_quality(prov, summaries, cfg.required_gates)
    entry = {"id": tid, "kind": "take", "title": tid, "aliases": [], "tags": [], "layers": layers, "parents": [],
             "provenance": prov, "gates": summaries, "quality_at_add": q, "default_fps": cfg.default_fps,
             "group": group, "objects": "stored"}
    ev = arc.prepare("add", {"entry": entry})
    for data, ext, label in objs:
        require_clean(arc.store.lint(data, ext, label))
    with arc.lock(lock_wait):
        arc.clean_partials()
        existing = tid in arc.fold().entries
        for data, ext, label in objs:
            arc.store.put(data, ext, label=label, lint=False)
        arc.commit(ev)
    return tid, not existing
