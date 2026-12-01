"""Appending operations other than ``add``: annotate, status, retract, context, and the read views."""
from __future__ import annotations

import re
from typing import Any

from . import catalog, human
from .archive import Archive
from .errors import GateFailure, UsageError
from .schema import RELATIONS, STATUSES


def _target(f: catalog.Fold, ref: str) -> catalog.EntryState:
    try:
        st = f.resolve(ref)
    except catalog.AmbiguousRef as e:
        raise UsageError(f"{len(e.ids)} entries match this reference; use an id") from None
    if st is None:
        raise GateFailure("no such entry")
    return st


def annotate(arc: Archive, ref: str, *, aliases=(), tags=(), parents=(), lock_wait=60.0) -> dict:
    with arc.lock(lock_wait):
        arc.clean_partials()
        tgt = _target(arc.fold(), ref)
        s: dict[str, Any] = {}
        if aliases:
            s["aliases_add"] = sorted(set(aliases))
        if tags:
            s["tags_add"] = sorted(set(tags))
        if parents:
            ps = []
            for p in parents:
                m = re.fullmatch(r"([mtl]_[0-9a-f]{24}):([a-z]+):([0-9a-f]{64})", p)
                if not m or m.group(2) not in RELATIONS:
                    raise UsageError("--parent must be ID:relation:params_sha256")
                ps.append({"id": m.group(1), "relation": m.group(2), "params_sha256": m.group(3)})
            s["parents_add"] = ps
        if not s:
            raise UsageError("nothing to annotate")
        return arc.append("annotate", {"target": tgt.id, "set": s})


def set_status(arc: Archive, ref: str, status: str, reason: str, *, lock_wait=60.0) -> dict:
    if status not in STATUSES:
        raise UsageError("status must be one of " + ", ".join(STATUSES))
    with arc.lock(lock_wait):
        arc.clean_partials()
        tgt = _target(arc.fold(), ref)
        return arc.append("status", {"target": tgt.id, "status": status, "reason": reason})


def retract(arc: Archive, target_event: str, reason: str, *, confirmation: dict | None = None,
            lock_wait=60.0) -> dict:
    """Retract an event. A retract aimed at a decision event needs a valid human confirmation."""
    with arc.lock(lock_wait):
        arc.clean_partials()
        f = arc.fold()
        full = [i for i in f.events if i.startswith(target_event)] if len(target_event) < 64 else \
            ([target_event] if target_event in f.events else [])
        if len(full) != 1:
            raise GateFailure("no such event (or the prefix is ambiguous)")
        fields: dict[str, Any] = {"target_event": full[0], "reason": reason}
        tgt = f.events[full[0]]
        if tgt["event"] in human.DECISION_EVENTS:
            if confirmation is None:
                raise human.ConfirmationRefused("retracting a decision needs a human confirmation")
            fields["confirmation"] = confirmation
        return arc.append("retract", fields)


def decision_target(arc: Archive, target_event: str) -> str | None:
    """The full id of a decision event addressed by ``target_event`` (prefix allowed), else ``None``."""
    f = arc.fold()
    full = [i for i in f.events if i.startswith(target_event)]
    if len(full) == 1 and f.events[full[0]]["event"] in human.DECISION_EVENTS:
        return full[0]
    return None


# ---------------------------------------------------------------- views

def entry_view(arc: Archive, st: catalog.EntryState) -> dict:
    from .quality import compute_quality
    latest = st.latest["entry"]
    prov = latest["provenance"]
    return {
        "id": st.id, "kind": st.kind, "title": latest["title"], "aliases": sorted(st.aliases),
        "tags": sorted(st.tags), "status": st.status, "group": latest["group"],
        "quality": compute_quality(prov, st.gates, arc.cfg.required_gates),
        "quality_at_add": latest["quality_at_add"], "observations": [o["event_id"] for o in st.observations],
        "parents": st.parents, "context": st.context, "gates": st.gates, "reuse": st.reuse,
        "layers": latest["layers"], "objects": latest["objects"],
        "suitability": [{"event_id": e["event_id"], "verdict": e["verdict"], "reason": e["reason"],
                         "context": e["context"]} for e in st.suitability],
        "selected_in": st.selected_in, "rejected_in": st.rejected_in,
    }
