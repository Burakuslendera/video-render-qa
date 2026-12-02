"""``add``: validate a clip and its provenance, store the objects, append one observation line.

Order matters: everything is checked and linted BEFORE the first object is written, so a rejected add
leaves no files behind. Objects are written first, the catalog line last (a crash leaves at most an
orphan object, never a line without its objects).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from render_qa import gates as rq_gates
from render_qa import provenance as rq_prov

from . import catalog, ids, quality
from .archive import Archive
from .errors import GateFailure, IOFailure, UsageError
from .l1_min import DIGEST_REV, L1Invalid, load_l1
from .lint import Violation, require_clean
from .schema import GROUPS, RELATIONS

_L0_KEYS = {"model_sha256", "seed", "controller", "sim", "synthetic"}


@dataclass
class AddRequest:
    l1: Path
    model: Path
    l0: Path
    rig: Path | None = None
    events: Path | None = None
    run_json: Path | None = None
    provenance: Path | None = None
    extract_parent: str | None = None
    backend: str | None = None
    device: str | None = None
    threads: str | None = None
    sources: list[str] = field(default_factory=list)
    gates: list[Path] = field(default_factory=list)
    title: str | None = None
    aliases: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    group: str = "new"
    parents: list[str] = field(default_factory=list)      # "ID:relation:params_sha256"
    default_fps: str | None = None
    deferred: bool = False
    deferred_reason: str | None = None
    kind: str = "motion"                                   # "motion" or "reference" (a reference classifies with its own gates)
    take: dict | None = None                               # {id, label}: the take a motion was extracted from
    redact_sources: bool = False                           # legacy import: a source file name never enters the catalog


@dataclass
class AddResult:
    entry_id: str
    new: bool
    event: dict


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError:
        raise IOFailure(f"cannot read {what}") from None
    except json.JSONDecodeError:
        raise UsageError(f"{what} is not valid JSON") from None


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError:
        raise IOFailure(f"cannot read {what}") from None


def _json_bytes(doc: Any) -> bytes:
    return (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _summary_value(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, (dict, list)):
        return ids.canonical_json(v).decode("ascii") if not ids.find_floats(v) else json.dumps(v, sort_keys=True)
    return ids.repr_number(v)


def sanitize_gate_doc(arc: Archive, doc: dict) -> dict:
    """``lesson`` or ``detail`` that lint rejects becomes ``{"redacted_sha256": ...}``; numbers are kept."""
    out = json.loads(json.dumps(doc))
    for g in out.get("gates", []):
        for key in ("lesson", "detail"):
            val = g.get(key)
            if val in (None, {}, ""):
                continue
            if arc.rules.check_json({key: val}, "gate"):
                g[key] = {"redacted_sha256": ids.sha256_bytes(ids.canonical_json(val))}
    return out


def _parse_parent(spec: str) -> dict:
    m = re.fullmatch(r"([mtl]_[0-9a-f]{24}):([a-z]+):([0-9a-f]{64})", spec)
    if not m or m.group(2) not in RELATIONS:
        raise UsageError("--parent must be ID:relation:params_sha256")
    return {"id": m.group(1), "relation": m.group(2), "params_sha256": m.group(3)}


def _check_nullable(repo: dict, what: str) -> None:
    if any(repo.get(k) is None for k in ("commit", "dirty", "tree_hash")) and not repo.get("reason"):
        raise UsageError(f"provenance {what}: a null value needs a reason")


def _source_paths(arc: Archive, specs: list[str], redact: bool = False) -> list[dict]:
    out = []
    for spec in specs:
        root, sep, rel = spec.partition(":")
        if not sep or not rel:
            raise UsageError("--source must be ROOT:relative/path")
        base = arc.cfg.named_root(root)               # undefined or empty variable: exit 2
        rel_posix = rel.replace("\\", "/")
        f = base / rel_posix
        if not f.is_file():
            raise IOFailure("a --source file does not exist")
        digest = ids.sha256_file(f)
        if redact or arc.rules.check_text(rel_posix, "source path", virtual_path=f"{arc.rules.archive_root}/catalog/x.jsonl"):
            out.append({"root": root, "path_sha256": ids.sha256_bytes(rel_posix.encode()),
                        "path_redacted": True, "sha256": digest})
        else:
            out.append({"root": root, "path": rel_posix, "sha256": digest})
    return out


def _provenance_from_run_json(arc: Archive, req: AddRequest, l1_sha: str) -> tuple[dict, bytes]:
    try:
        rec = rq_prov.read(req.run_json)
    except rq_prov.ProvenanceError:
        raise UsageError("run.json is invalid or its digest does not match its content") from None
    except OSError:
        raise IOFailure("cannot read run.json") from None
    if req.backend not in ("cpu", "warp", "mjx"):
        raise UsageError("--backend cpu|warp|mjx is required with --run-json")
    outputs = set((rec.get("outputs") or {}).values())
    if l1_sha not in outputs and not (req.extract_parent and req.extract_parent in outputs):
        raise GateFailure("AR15: neither the clip nor its extract parent is listed in run.json outputs")
    eng = {k: rec["repos"]["engine"].get(k) for k in ("commit", "dirty", "tree_hash")}
    stu = (rec["repos"].get("studio") or {})
    if stu:
        prod = {k: stu.get(k) for k in ("commit", "dirty", "tree_hash")}
    else:
        prod = {"commit": None, "dirty": None, "tree_hash": None, "reason": "no producer repository in run.json"}
    if not eng.get("tree_hash") and "reason" not in eng:
        eng["reason"] = "run.json recorded no engine tree hash"
    _check_nullable(eng, "repos.engine")
    _check_nullable(prod, "repos.producer")
    tools = {k: (v if isinstance(v, str) else None) for k, v in (rec.get("tools") or {}).items()}
    notes = {k: str(v) for k, v in (rec.get("tool_notes") or {}).items()}
    for k, v in tools.items():
        if v is None and k not in notes:
            raise UsageError(f"provenance tools.{k} is null without a note in run.json tool_notes")
    th = {"omp": None, "mujoco": None, "warp_streams": None}
    reason = "thread values were not recorded"
    if req.threads:
        for part in req.threads.split(","):
            k, _, v = part.partition("=")
            if k not in th or not v.isdigit():
                raise UsageError("--threads must look like omp=4,mujoco=1,warp_streams=0")
            th[k] = int(v)
        reason = None
    thr = dict(th)
    if reason:
        thr["reason"] = reason
    backend = {"kind": req.backend, "device": req.device, "reason": None if req.device else "device not given"}
    plat = rec.get("platform") or {}
    prov = {"source": "run-json", "repos": {"engine": eng, "producer": prod}, "tools": tools,
            "backend": backend, "threads": thr,
            "platform": {"os": plat.get("system") or "unknown", "machine": plat.get("machine") or "unknown"},
            "run_digest": rec["digest"], "source_paths": _source_paths(arc, req.sources)}
    if notes:
        prov["tool_notes"] = notes
    return prov, _json_bytes(rec)


def _provenance_explicit(arc: Archive, req: AddRequest) -> dict:
    prov = _read_json(req.provenance, "provenance file")
    if not isinstance(prov, dict) or prov.get("source") not in ("explicit", "legacy"):
        raise UsageError("provenance.source must be 'explicit' or 'legacy' in a provenance file")
    for sp in prov.get("source_paths", []) if isinstance(prov.get("source_paths"), list) else []:
        if isinstance(sp, dict) and isinstance(sp.get("root"), str):
            arc.cfg.named_root(sp["root"])             # undefined or empty variable: exit 2
    for name in ("engine", "producer"):
        r = (prov.get("repos") or {}).get(name)
        if isinstance(r, dict):
            _check_nullable(r, f"repos.{name}")
    notes = prov.get("tool_notes") or {}
    for k, v in (prov.get("tools") or {}).items():
        if v is None and k not in notes:
            raise UsageError(f"provenance tools.{k} is null without a note in tool_notes")
    return prov


def add_motion(arc: Archive, req: AddRequest, *, lock_wait: float = 60.0) -> AddResult:
    cfg = arc.cfg
    # --- inputs --------------------------------------------------------------------------------
    if not Path(req.l1).is_file():
        raise IOFailure("cannot read the L1 file")
    try:
        info = load_l1(req.l1)
    except L1Invalid as e:
        raise UsageError("AR14: " + "; ".join(e.errors[:6])) from None
    except OSError:
        raise IOFailure("cannot read the L1 file") from None
    l1_bytes = _read_bytes(req.l1, "the L1 file")
    l1_sha = ids.sha256_bytes(l1_bytes)
    model_bytes = _read_bytes(req.model, "the model file")
    if ids.sha256_bytes(model_bytes) != info.header["model_sha256"]:
        raise UsageError("the model file does not match header model_sha256")
    l0 = _read_json(req.l0, "the L0 source file")
    if not isinstance(l0, dict) or set(l0) != _L0_KEYS:
        raise UsageError("l0-source/1 needs exactly: " + ", ".join(sorted(_L0_KEYS)))
    if l0["model_sha256"] != info.header["model_sha256"]:
        raise UsageError("l0 model_sha256 does not match the clip")
    l0_bytes = _json_bytes(l0)
    recipe = {k: v for k, v in l0.items() if k != "seed"}
    recipe_sha = ids.sha256_bytes(json.dumps(recipe, sort_keys=True, separators=(",", ":"),
                                             ensure_ascii=True).encode("ascii"))
    objs: list[tuple[bytes, str, str]] = [(l1_bytes, "npz", "L1"), (model_bytes, "xml", "model"),
                                          (l0_bytes, "json", "L0 source")]
    layers: dict[str, Any] = {}
    rig_ref = ev_ref = None
    if req.rig:
        rb = _json_bytes(_read_json(req.rig, "the rig file"))
        objs.append((rb, "json", "rig"))
        rig_ref = ids.sha_ref(ids.sha256_bytes(rb))
    if req.events:
        eb = _json_bytes(_read_json(req.events, "the events file"))
        objs.append((eb, "json", "events"))
        ev_ref = ids.sha_ref(ids.sha256_bytes(eb))
    run_bytes = None
    if bool(req.run_json) == bool(req.provenance):
        raise UsageError("give exactly one of --run-json and --provenance")
    if req.run_json:
        prov, run_bytes = _provenance_from_run_json(arc, req, l1_sha)
        objs.append((run_bytes, "json", "run.json"))
        prov["run_object"] = ids.sha_ref(ids.sha256_bytes(run_bytes))
    else:
        prov = _provenance_explicit(arc, req)
        if req.sources:
            prov["source_paths"] = list(prov.get("source_paths", [])) + _source_paths(arc, req.sources, req.redact_sources)
    summaries: dict[str, dict] = {}
    for gp in req.gates:
        try:
            doc = rq_gates.read(gp)
        except (OSError, rq_gates.GateError):
            raise UsageError("a --gates file is not a valid gate-result/1 document") from None
        clean = sanitize_gate_doc(arc, doc)
        gb = _json_bytes(clean)
        objs.append((gb, "json", "gate document"))
        ref = ids.sha_ref(ids.sha256_bytes(gb))
        for g in doc["gates"]:
            if g["id"] in summaries:
                raise UsageError("a gate id appears more than once across the --gates documents; "
                                 "a measured verdict must not be overwritten silently")
            det = g.get("detail") or {}
            summaries[g["id"]] = {
                "status": g["status"],
                "verdict": quality.measured_verdict(g["status"], det.get("verdict") if isinstance(det, dict) else None),
                "value": _summary_value(g.get("value")), "threshold": g.get("threshold"),
                "tool": doc["tool"], "tool_version": doc["tool_version"], "doc": ref}
    # --- entry ---------------------------------------------------------------------------------
    mid = ids.motion_id(info.digest)
    model_ref = ids.sha_ref(ids.sha256_bytes(model_bytes))
    layers["L0"] = {"model": model_ref, "source": ids.sha_ref(ids.sha256_bytes(l0_bytes)), "recipe_sha256": recipe_sha}
    layers["L1"] = {"object": ids.sha_ref(l1_sha), "format": "motion-l1/1", "motion_digest": info.digest,
                    "digest_rev": DIGEST_REV, "tick_start": info.tick_start, "tick_count": info.tick_count,
                    "nq": info.nq, "nv": info.nv, "qvel_dtype": info.qvel_dtype}
    if rig_ref:
        layers["L2"] = {"rig": rig_ref, **({"events": ev_ref} if ev_ref else {})}
    elif ev_ref:
        raise UsageError("--events needs --rig")
    fps = req.default_fps or None
    if fps:
        if not re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", fps):
            raise UsageError("--default-fps must be an integer fraction like 30000/1001")
        n, d = fps.split("/")
        fps_obj = {"num": int(n), "den": int(d)}
    else:
        fps_obj = cfg.default_fps
    q = quality.compute_quality(prov, summaries, cfg.required_gates)
    if req.group not in GROUPS:
        raise UsageError("--group must be one of " + ", ".join(GROUPS))
    if req.group == "stable":
        verdict, _ = quality.classify(summaries, cfg.applies(req.kind))
        if verdict != "stable":
            raise UsageError("--group stable is refused: classify() does not call this clip stable")
    if req.kind not in ("motion", "reference"):
        raise UsageError("kind must be motion or reference")
    entry = {"id": mid, "kind": req.kind, "title": req.title or mid, "aliases": sorted(set(req.aliases)),
             "tags": sorted(set(req.tags)), "layers": layers, "parents": [_parse_parent(p) for p in req.parents],
             "provenance": prov, "gates": summaries, "quality_at_add": q, "default_fps": fps_obj,
             "group": req.group, "objects": "deferred" if req.deferred else "stored"}
    if req.take:
        entry["take"] = dict(req.take)
    if req.deferred:
        if not req.deferred_reason:
            raise UsageError("--deferred-objects needs --deferred-reason")
        entry["deferred_reason"] = req.deferred_reason
    # --- lint everything before anything is written ------------------------------------------------
    ev = arc.prepare("add", {"entry": entry})
    viol: list[Violation] = []
    for data, ext, label in objs:
        viol.extend(arc.store.lint(data, ext, label))
    require_clean(viol)
    # --- write ---------------------------------------------------------------------------------
    with arc.lock(lock_wait):
        arc.clean_partials()
        evs, _problems, _ = catalog.read_all(cfg.catalog_dir)
        existing = mid in catalog.fold(evs).entries
        if not req.deferred:
            for data, ext, label in objs:
                arc.store.put(data, ext, label=label, lint=False)
        arc.commit(ev)
    return AddResult(entry_id=mid, new=not existing, event=ev)
