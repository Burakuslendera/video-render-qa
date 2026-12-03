"""Catalog parts, the event fold and decision validity.

The fold is a pure function of the SET of lines: it never looks at their order. Events are valid or not
(decision events need a valid human confirmation), and effective when valid and not undone by an
effective ``retract`` (recursively). Everything else is derived from effective events only.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import human
from .errors import CatalogError
from .ids import canonical_line, event_id
from .schema import LINE_MAX, validate_event

PRECEDENCE = {"active": 0, "deprecated": 1, "quarantined": 2}


# ---------------------------------------------------------------- reading lines

@dataclass
class LineProblem:
    part: str
    line: int          # 1-based
    problem: str       # a fixed phrase, never the line's text


def parse_line(raw: bytes) -> tuple[dict | None, str | None]:
    """``(event, problem)``. A line is fine when it is JSON, passes the schema, equals its own
    canonical bytes, ends with LF and carries the correct event id."""
    if not raw.endswith(b"\n"):
        return None, "line has no trailing LF (truncated?)"
    if len(raw) > LINE_MAX:
        return None, "line is longer than 64 KiB"
    try:
        ev = json.loads(raw.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None, "line is not ASCII JSON"
    errs = validate_event(ev)
    if errs:
        return None, "schema: " + "; ".join(errs[:3])
    try:
        canon = canonical_line(ev)
    except (ValueError, TypeError):
        return None, "line cannot be canonicalised"
    if canon != raw:
        return None, "line bytes are not canonical"
    if event_id(ev) != ev["event_id"]:
        return None, "event_id does not match the line"
    return ev, None


def read_part_bytes(path: Path) -> bytes:
    return path.read_bytes() if path.exists() else b""


def split_lines(data: bytes) -> list[bytes]:
    out, start = [], 0
    while start < len(data):
        nl = data.find(b"\n", start)
        if nl == -1:
            out.append(data[start:])
            break
        out.append(data[start:nl + 1])
        start = nl + 1
    return out


def read_all(catalog_dir: Path) -> tuple[list[dict], list[LineProblem], dict[str, int]]:
    """Every parsable event (duplicates of identical bytes collapsed), the problems found, and the
    number of lines per part. Never raises on a bad line."""
    events: dict[str, tuple[dict, bytes]] = {}
    problems: list[LineProblem] = []
    counts: dict[str, int] = {}
    parts = sorted(catalog_dir.glob("*.jsonl")) if catalog_dir.is_dir() else []
    for p in parts:
        data = p.read_bytes()
        lines = split_lines(data)
        counts[p.name] = len(lines)
        for n, raw in enumerate(lines, 1):
            ev, prob = parse_line(raw)
            if ev is None:
                problems.append(LineProblem(p.name, n, prob or "bad line"))
                continue
            old = events.get(ev["event_id"])
            if old is not None and old[1] != raw:
                problems.append(LineProblem(p.name, n, "event_id repeats with different bytes"))
                continue
            events[ev["event_id"]] = (ev, raw)
    return [v[0] for v in events.values()], problems, counts


def load_strict(catalog_dir: Path) -> list[dict]:
    """For folding commands: a malformed line is an error (exit 2), nothing is skipped."""
    events, problems, _ = read_all(catalog_dir)
    if problems:
        p = problems[0]
        raise CatalogError(f"malformed catalog line: {p.part} line {p.line} ({p.problem}); "
                           f"{len(problems)} problem(s) in total")
    return events


# ---------------------------------------------------------------- fold

def sort_key(ev: Mapping[str, Any]):
    return (ev["created_utc"], ev["event_id"])


@dataclass
class EntryState:
    id: str
    kind: str
    observations: list = field(default_factory=list)      # effective add events, oldest first
    aliases: set = field(default_factory=set)
    tags: set = field(default_factory=set)
    parents: list = field(default_factory=list)           # [{id, relation, params_sha256}] unique
    status: str = "active"
    status_events: list = field(default_factory=list)
    context: dict = field(default_factory=dict)
    gates: dict = field(default_factory=dict)
    annotated_gates: dict = field(default_factory=dict)
    reuse: dict = field(default_factory=dict)
    suitability: list = field(default_factory=list)
    selected_in: list = field(default_factory=list)       # effective select event ids that chose it
    rejected_in: list = field(default_factory=list)

    @property
    def latest(self) -> dict:
        return self.observations[-1]


@dataclass
class Fold:
    events: dict[str, dict]
    effective: set[str]
    problems: dict[str, list[str]]        # decision event id -> why it is invalid (inert)
    entries: dict[str, EntryState]
    alias_index: dict[str, set[str]]

    def effective_events(self, kind: str | None = None) -> list[dict]:
        out = [self.events[i] for i in self.effective if kind is None or self.events[i]["event"] == kind]
        return sorted(out, key=sort_key)

    def resolve(self, ref: str) -> EntryState | None:
        """Exact id, unique id prefix or alias. Ambiguous -> ``AmbiguousRef``."""
        if ref in self.entries:
            return self.entries[ref]
        if ref in self.alias_index:
            ids = sorted(self.alias_index[ref])
            if len(ids) == 1:
                return self.entries[ids[0]]
            raise AmbiguousRef(ref, ids)
        pre = [i for i in self.entries if i.startswith(ref)] if len(ref) >= 4 else []
        if len(pre) == 1:
            return self.entries[pre[0]]
        if len(pre) > 1:
            raise AmbiguousRef(ref, sorted(pre))
        return None


class AmbiguousRef(Exception):
    def __init__(self, ref, ids):
        super().__init__(f"reference matches {len(ids)} entries")
        self.ref, self.ids = ref, ids


def _is_decision(ev: Mapping[str, Any]) -> bool:
    return ev["event"] in human.DECISION_EVENTS


def needs_confirmation(events: Mapping[str, Mapping[str, Any]], target_id: str) -> bool:
    """A ``retract`` aimed at ``target_id`` needs a human confirmation when the target is a decision event or a
    retract whose chain of targets ends in one (a person's retraction can only be undone by a person)."""
    seen: set[str] = set()
    cur = events.get(target_id)
    while cur is not None and cur["event"] == "retract" and cur["event_id"] not in seen:
        seen.add(cur["event_id"])
        cur = events.get(cur["target_event"])
    return cur is not None and _is_decision(cur)


def decision_root(events: Mapping[str, Mapping[str, Any]], target_id: str) -> Mapping[str, Any] | None:
    """The decision event at the end of a chain of retracts that starts at ``target_id`` (``None`` if there is none)."""
    seen: set[str] = set()
    cur = events.get(target_id)
    while cur is not None and cur["event"] == "retract" and cur["event_id"] not in seen:
        seen.add(cur["event_id"])
        cur = events.get(cur["target_event"])
    return cur if cur is not None and _is_decision(cur) else None


def fold(events: Iterable[Mapping[str, Any]]) -> Fold:
    ev_by_id: dict[str, dict] = {}
    for e in events:
        ev_by_id[e["event_id"]] = dict(e)
    retracts_of: dict[str, list[str]] = defaultdict(list)
    for e in ev_by_id.values():
        if e["event"] == "retract":
            retracts_of[e["target_event"]].append(e["event_id"])

    problems: dict[str, list[str]] = {}
    memo: dict[str, bool] = {}
    # a (quote, quote_at) pair confirms exactly one decision: the earliest by (time, id); later ones are invalid
    by_pair: dict[tuple, list[dict]] = defaultdict(list)
    for e in ev_by_id.values():
        c = e.get("confirmation")
        if isinstance(c, dict) and c.get("mode") == "log" and "quote" in c and "quote_at" in c                 and (_is_decision(e) or e["event"] == "retract"):
            by_pair[(c["quote"], c["quote_at"])].append(e)
    reused: set[str] = set()                # filled after a first pass: only a valid decision can keep a row

    def problems_of(e: dict, stack: tuple) -> list[str]:
        kind = e["event"]
        if kind == "retract":
            tgt = ev_by_id.get(e["target_event"])
            if tgt is None or not needs_confirmation(ev_by_id, tgt["event_id"]):
                return []
            return _conf_problems(e, human.expected_typed(e, target_event_id=tgt["event_id"]), preview=tgt,
                                  root=decision_root(ev_by_id, tgt["event_id"]))
        if not _is_decision(e):
            return []
        if kind == "plan-approve":
            return _conf_problems(e, human.expected_typed(e))
        if kind == "choice":
            b = e["basis"]
            base = ev_by_id.get(b["event_id"])
            out = _conf_problems(e, human.expected_typed(e), preview=base)
            want = "preview" if b["kind"] == "preview" else "candidates"
            if base is None or base["event"] != want:
                out.append("basis does not point at an existing " + want + " event")
            else:
                if (base["video"], base["slot"]) != (e["video"], e["slot"]):
                    out.append("basis is for another video or slot")
                if not eff(base["event_id"], stack):
                    out.append("basis event is not effective")
                if want == "candidates" and base["listed"] != []:
                    out.append("basis candidates event is not empty (use the preview)")
            if e["answer"] == "generate" and e["n"] < 1:
                out.append("generate needs n >= 1")
            if e["answer"] == "stop" and e["n"] != 0:
                out.append("stop needs n == 0")
            return out
        if kind == "select":
            pv = ev_by_id.get(e["preview"])
            out: list[str] = []
            cands = None
            if pv is None or pv["event"] != "preview":
                out.append("preview event does not exist")
            else:
                cands = pv["candidates"]
                if (pv["video"], pv["slot"]) != (e["video"], e["slot"]):
                    out.append("preview is for another video or slot")
                if not eff(pv["event_id"], stack):
                    out.append("preview event is not effective")
                if pv.get("order_verified") is not True:
                    out.append("the preview was recorded without a verified cell order")
                if e["chosen"] not in cands:
                    out.append("chosen id is not in the preview list")
                rej = [r["id"] for r in e["rejected"]]
                if any(r not in cands for r in rej):
                    out.append("a rejected id is not in the preview list")
                if e["chosen"] in rej:
                    out.append("chosen id is also rejected")
            out += _conf_problems(e, human.expected_typed(e, preview_candidates=cands),
                                  preview=pv if pv is not None and pv.get("event") == "preview" else None)
            return out
        return []

    def _conf_problems(e: dict, expected: str | None, preview: dict | None = None, root: dict | None = None) -> list[str]:
        conf = e.get("confirmation")
        out = human.validate_confirmation(conf)
        if out:
            return out
        if conf["mode"] == "terminal" and not human.check_typed(conf, expected):
            out.append("typed text does not match what this decision expects")
        if conf["mode"] == "terminal" and "quote" in conf and conf["quote"] != human.english_statement(e, conf["typed"]):
            out.append("the recorded statement is not the one the tool generates for this decision")
        if conf["mode"] == "log":
            out.extend(human.log_binding_problems(e, conf, expected, preview, root))
            if e["event_id"] in reused:
                out.append("this quote and timestamp already confirm another decision")
        return out

    def eff(i: str, stack: tuple = ()) -> bool:
        if i in memo:
            return memo[i]
        if i in stack:
            raise CatalogError("retract cycle in the catalog")
        e = ev_by_id[i]
        st = stack + (i,)
        pr = problems_of(e, st)
        if pr:
            problems[i] = pr
        ok = not pr
        if ok:
            ok = not any(eff(r, st) for r in retracts_of.get(i, ()) if r in ev_by_id)
        memo[i] = ok
        return ok

    for i in sorted(ev_by_id):              # first pass: the reuse rule is ignored, to learn which events are valid
        eff(i)
    for g in by_pair.values():              # the earliest event that passes its own checks keeps the quote
        keeper = next((x["event_id"] for x in sorted(g, key=sort_key) if x["event_id"] not in problems), None)
        if keeper is not None:                  # every event of the pair is invalid: none of them "already" used the quote
            reused.update(x["event_id"] for x in g if x["event_id"] != keeper)
    memo.clear()
    problems.clear()
    for i in sorted(ev_by_id):
        eff(i)
    effective = {i for i, v in memo.items() if v}

    entries: dict[str, EntryState] = {}
    ordered = sorted((ev_by_id[i] for i in effective), key=sort_key)
    for e in ordered:
        if e["event"] == "add":
            en = e["entry"]
            st = entries.setdefault(en["id"], EntryState(id=en["id"], kind=en["kind"]))
            st.observations.append(e)
            st.kind = en["kind"]
            st.aliases.update(en["aliases"])
            st.tags.update(en["tags"])
            for p in en["parents"]:
                if p not in st.parents:
                    st.parents.append(p)
            st.gates.update(en["gates"])
    for e in ordered:
        k = e["event"]
        tgt = entries.get(e.get("target", "")) if k in ("annotate", "status", "context", "suitability") else None
        if tgt is None:
            continue
        if k == "annotate":
            s = e["set"]
            tgt.aliases.update(s.get("aliases_add", []))
            tgt.tags.update(s.get("tags_add", []))
            for p in s.get("parents_add", []):
                if p not in tgt.parents:
                    tgt.parents.append(p)
            tgt.annotated_gates.update(s.get("gates", {}))     # notes only: never feed quality or stability
            tgt.reuse.update(s.get("reuse", {}))
        elif k == "status":
            tgt.status_events.append(e)
        elif k == "context":
            tgt.context.update(e["context"])
        elif k == "suitability":
            tgt.suitability.append(e)
    for st in entries.values():
        if st.status_events:
            best = max(st.status_events, key=lambda e: (PRECEDENCE[e["status"]],) + sort_key(e))
            st.status = best["status"]
    for e in ordered:
        if e["event"] == "select":
            if e["chosen"] in entries:
                entries[e["chosen"]].selected_in.append(e["event_id"])
            for r in e["rejected"]:
                if r["id"] in entries:
                    entries[r["id"]].rejected_in.append(e["event_id"])
    alias_index: dict[str, set[str]] = defaultdict(set)
    for st in entries.values():
        for a in st.aliases:
            alias_index[a].add(st.id)
    return Fold(events=ev_by_id, effective=effective, problems=problems, entries=entries,
                alias_index=dict(alias_index))


def snapshot(f: Fold) -> dict:
    """A JSON-able, order-independent description of a fold (used by tests to compare two orders)."""
    return {
        "effective": sorted(f.effective),
        "problems": {k: v for k, v in sorted(f.problems.items())},
        "entries": {i: {"aliases": sorted(s.aliases), "tags": sorted(s.tags), "status": s.status,
                        "obs": [o["event_id"] for o in s.observations],
                        "parents": sorted(json.dumps(p, sort_keys=True) for p in s.parents),
                        "context": s.context, "gates": s.gates, "selected_in": sorted(s.selected_in)}
                    for i, s in sorted(f.entries.items())},
    }
