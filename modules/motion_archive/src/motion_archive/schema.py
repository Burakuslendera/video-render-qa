"""``archive-event/1``: the frozen event schemas (all event types are defined in A1).

``validate_event`` returns a list of problems. Problems name fields, never values. Unknown keys are
problems, so a typo (or a ``sig`` field) cannot hide. Hashed JSON contains no floats.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from .ids import (ALIAS_RE, ENTRY_ID_RE, HEX16_RE, HEX64_RE, SHA_REF_RE, UTC_RE, find_floats)

SCHEMA = "archive-event/1"
EVENT_TYPES = ("add", "annotate", "status", "retract", "delivery", "context", "plan", "plan-approve",
               "candidates", "preview", "choice", "generate", "select", "suitability", "drill", "render")
COMMON = ("schema", "event", "event_id", "nonce", "created_utc", "writer")
RELATIONS = ("seed", "retarget", "edit", "style", "look", "resample", "extract", "import", "sweep")
STATUSES = ("active", "deprecated", "quarantined")
GROUPS = ("used", "stable", "variant", "new")
QUALITIES = ("final", "preliminary")
REASONS = ("context_mismatch", "camera", "player", "setting", "quality", "other")
BACKENDS = ("cpu", "warp", "mjx")
LAYER_KEYS = ("L0", "L1", "L1take", "L2", "L3")
NOTE_MAX = 200
LINE_MAX = 64 * 1024

Spec = Callable[[Any, str, list], None]


def _bad(errs: list, path: str, what: str) -> None:
    errs.append(f"{path}: {what}")


def s(v, p, e):
    if not isinstance(v, str):
        _bad(e, p, "must be a string")


def ne(v, p, e):
    if not isinstance(v, str) or not v:
        _bad(e, p, "must be a non-empty string")


def i(v, p, e):
    if not isinstance(v, int) or isinstance(v, bool):
        _bad(e, p, "must be an integer")


def b(v, p, e):
    if not isinstance(v, bool):
        _bad(e, p, "must be a boolean")


def hex64(v, p, e):
    if not (isinstance(v, str) and HEX64_RE.fullmatch(v)):
        _bad(e, p, "must be 64 hex characters")


def sha(v, p, e):
    if not (isinstance(v, str) and SHA_REF_RE.fullmatch(v)):
        _bad(e, p, "must be sha256:<64 hex>")


def eid(v, p, e):
    if not (isinstance(v, str) and ENTRY_ID_RE.fullmatch(v)):
        _bad(e, p, "must be an entry id")


def alias(v, p, e):
    if not (isinstance(v, str) and ALIAS_RE.fullmatch(v)):
        _bad(e, p, "must be a valid alias")


def enum(*values) -> Spec:
    def f(v, p, e):
        if v not in values:
            _bad(e, p, "is not an allowed value")
    return f


def lst(item: Spec) -> Spec:
    def f(v, p, e):
        if not isinstance(v, list):
            _bad(e, p, "must be a list")
            return
        for n, x in enumerate(v):
            item(x, f"{p}[{n}]", e)
    return f


def opt(item: Spec) -> Spec:
    def f(v, p, e):
        if v is not None:
            item(v, p, e)
    return f


def obj(fields: Mapping[str, tuple[Spec, bool]]) -> Spec:
    """``fields``: key -> (spec, required)."""
    def f(v, p, e):
        if not isinstance(v, Mapping):
            _bad(e, p, "must be an object")
            return
        for k in v:
            if k not in fields:
                _bad(e, f"{p}.{k}", "unknown key")
        for k, (spec, req) in fields.items():
            if k in v:
                spec(v[k], f"{p}.{k}", e)
            elif req:
                _bad(e, f"{p}.{k}", "is required")
    return f


def free(v, p, e):
    pass


def smap(item: Spec) -> Spec:
    def f(v, p, e):
        if not isinstance(v, Mapping):
            _bad(e, p, "must be an object")
            return
        for k, x in v.items():
            item(x, f"{p}.{k}", e)
    return f


def str_or_int(v, p, e):
    if not (isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))):
        _bad(e, p, "must be a string or integer")


def nullable_reason(value_spec: Spec) -> Spec:
    return opt(value_spec)


R, O = True, False

_writer = obj({"tool": (ne, R), "version": (ne, R), "writer_id": (lambda v, p, e: (
    None if isinstance(v, str) and HEX16_RE.fullmatch(v) else _bad(e, p, "must be 16 hex")), R)})

_repo = obj({"commit": (opt(ne), R), "dirty": (opt(b), R), "tree_hash": (opt(ne), R), "reason": (opt(s), O)})

_VERDICTS = ("PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO")
_gate_summary = obj({"status": (enum(*_VERDICTS), R), "verdict": (enum(*_VERDICTS), R), "value": (opt(s), R), "threshold": (opt(s), R),
                     "tool": (ne, R), "tool_version": (ne, R), "doc": (opt(sha), R)})

_provenance = obj({
    "source": (enum("run-json", "explicit", "legacy"), R),
    "repos": (obj({"engine": (_repo, R), "producer": (_repo, R)}), R),
    "tools": (smap(opt(s)), R),
    "tool_notes": (smap(s), O),
    "backend": (obj({"kind": (enum(*BACKENDS), R), "device": (opt(s), R), "reason": (opt(s), O)}), R),
    "threads": (obj({"omp": (opt(i), R), "mujoco": (opt(i), R), "warp_streams": (opt(i), R),
                     "reason": (opt(s), O)}), R),
    "platform": (obj({"os": (ne, R), "machine": (ne, R)}), R),
    "run_digest": (opt(hex64), R),
    "run_object": (opt(sha), O),
    "source_paths": (lst(obj({"root": (ne, R), "path": (s, O), "path_sha256": (hex64, O),
                              "path_redacted": (b, O), "sha256": (hex64, R)})), R),
    "legacy": (free, O),
})

_layers = obj({
    "L0": (obj({"model": (sha, R), "source": (sha, R), "recipe_sha256": (hex64, R)}), O),
    "L1": (obj({"object": (sha, R), "format": (enum("motion-l1/1"), R), "motion_digest": (hex64, R),
                "digest_rev": (i, R), "tick_start": (i, R), "tick_count": (i, R), "nq": (i, R),
                "nv": (i, R), "qvel_dtype": (ne, R)}), O),
    "L1take": (obj({"object": (sha, R), "format": (s, O)}), O),
    "L2": (obj({"rig": (sha, R), "events": (opt(sha), O)}), O),
    "L3": (obj({"look": (sha, R)}), O),
})

_entry = obj({
    "id": (eid, R), "kind": (enum("motion", "take", "reference"), R), "title": (s, R),
    "aliases": (lst(alias), R), "tags": (lst(ne), R), "layers": (_layers, R),
    "take": (obj({"id": (eid, R), "label": (s, R)}), O),
    "parents": (lst(obj({"id": (eid, R), "relation": (enum(*RELATIONS), R), "params_sha256": (hex64, R)})), R),
    "provenance": (_provenance, R), "gates": (smap(_gate_summary), R),
    "quality_at_add": (enum(*QUALITIES), R),
    "default_fps": (obj({"num": (i, R), "den": (i, R)}), R),
    "group": (enum(*GROUPS), R), "objects": (enum("stored", "deferred"), R), "deferred_reason": (ne, O),
})

_context = obj({k: (s, O) for k in ("sport", "scene", "camera", "setting", "style")})
_ids = lst(eid)
_basis = obj({"kind": (enum("preview", "candidates"), R), "event_id": (hex64, R)})


def _note(v, p, e):
    if not isinstance(v, str) or len(v) > NOTE_MAX:
        _bad(e, p, f"must be a string of at most {NOTE_MAX} characters")


def _any_obj(v, p, e):
    if not isinstance(v, Mapping):
        _bad(e, p, "must be an object")


_EVENTS: dict[str, dict[str, tuple[Spec, bool]]] = {
    "add": {"entry": (_entry, R)},
    "annotate": {"target": (eid, R), "set": (obj({
        "aliases_add": (lst(alias), O), "tags_add": (lst(ne), O), "reuse": (_any_obj, O),
        "gates": (smap(_gate_summary), O),
        "parents_add": (lst(obj({"id": (eid, R), "relation": (enum(*RELATIONS), R), "params_sha256": (hex64, R)})), O)}), R)},
    "status": {"target": (eid, R), "status": (enum(*STATUSES), R), "reason": (_note, R)},
    "retract": {"target_event": (hex64, R), "reason": (_note, R), "confirmation": (opt(free), O)},
    "context": {"target": (eid, R), "context": (_context, R)},
    "delivery": {"doc": (sha, R), "name": (ne, R), "output_sha256": (hex64, R),
                 "origin": (enum("manual", "derived"), R)},
    "plan": {"doc": (sha, R), "totals": (_any_obj, R)},
    "plan-approve": {"plan_sha256": (hex64, R), "weak_ok": (lst(ne), R), "drop": (lst(ne), R),
                     "confirmation": (opt(free), O)},
    "candidates": {"video": (ne, R), "slot": (ne, R), "context": (_context, R), "listed": (_ids, R),
                   "ranking_rule": (ne, R)},
    "preview": {"video": (ne, R), "slot": (ne, R), "candidates": (_ids, R), "grid_sha256": (hex64, R),
                "camera_sha256": (hex64, R), "display_offsets": (_any_obj, R),
                "export_receipts": (lst(hex64), R), "render_receipt_sha256": (hex64, R),
                "order_verified": (b, O)},
    "choice": {"video": (ne, R), "slot": (ne, R), "basis": (_basis, R), "answer": (enum("generate", "stop"), R),
               "n": (i, R), "confirmation": (opt(free), O)},
    "generate": {"video": (ne, R), "slot": (ne, R), "choice": (hex64, R), "generator": (ne, R),
                 "sweep_sha256": (hex64, R), "shown": (_ids, R), "kept": (_ids, R)},
    "select": {"video": (ne, R), "slot": (ne, R), "preview": (hex64, R), "chosen": (eid, R),
               "rejected": (lst(obj({"id": (eid, R), "reason": (enum(*REASONS), R), "note": (_note, O)})), R),
               "confirmation": (opt(free), O)},
    "suitability": {"target": (eid, R), "context": (obj({"video": (ne, R), "slot": (ne, R),
                    **{k: (s, O) for k in ("sport", "scene", "camera", "setting", "style")}}), R),
                    "verdict": (enum("suitable", "unsuitable"), R), "reason": (enum(*REASONS), R), "note": (_note, O)},
    "drill": {"result": (sha, R), "verdict": (ne, R)},
    "render": {"video": (ne, R), "output_sha256": (hex64, R),
               "inputs": (lst(obj({"id": (eid, R), "sha256": (hex64, R)})), R), "run_digest": (opt(hex64), R),
               "inputs_basis": (enum("opened"), O)},
}


def validate_event(ev: Any) -> list[str]:
    if not isinstance(ev, Mapping):
        return ["line is not a JSON object"]
    errs: list[str] = []
    kind = ev.get("event")
    if kind not in _EVENTS:
        return ["unknown event type"]
    if ev.get("schema") != SCHEMA:
        errs.append("schema: must be archive-event/1")
    allowed = set(COMMON) | set(_EVENTS[kind])
    for k in ev:
        if k not in allowed:
            errs.append(f"{k}: unknown key")
    _writer(ev.get("writer"), "writer", errs) if "writer" in ev else errs.append("writer: is required")
    hex64(ev.get("event_id"), "event_id", errs)
    if not (isinstance(ev.get("nonce"), str) and HEX16_RE.fullmatch(ev["nonce"])):
        errs.append("nonce: must be 16 hex")
    if not (isinstance(ev.get("created_utc"), str) and UTC_RE.fullmatch(ev["created_utc"])):
        errs.append("created_utc: must be YYYY-MM-DDTHH:MM:SSZ")
    for k, (spec, req) in _EVENTS[kind].items():
        if k in ev:
            spec(ev[k], k, errs)
        elif req:
            errs.append(f"{k}: is required")
    for fp in find_floats(ev):
        errs.append(f"{fp}: floats are not allowed in hashed JSON (use a repr string)")
    if kind == "add" and isinstance(ev.get("entry"), Mapping):
        en = ev["entry"]
        if en.get("objects") == "deferred" and "deferred_reason" not in en:
            errs.append("entry.deferred_reason: is required when objects are deferred")
        pfx = {"motion": "m_", "take": "t_", "reference": "m_"}.get(en.get("kind"))
        if pfx and isinstance(en.get("id"), str) and not en["id"].startswith(pfx):
            errs.append("entry.id: prefix does not match the kind")
    return errs


def event_keys(kind: str) -> set[str]:
    return set(COMMON) | set(_EVENTS[kind])
