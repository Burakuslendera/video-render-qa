"""gate-result/1: the shared result format of every gate-style check (writer, reader, validator).

Document shape::

    {"schema": "gate-result/1", "tool": "mjbx check", "tool_version": "0.1.0",
     "inputs": {"clip.npz": "<sha256>"},
     "gates": [{"id": "X03", "name": "model digest matches", "status": "FAIL",
                "value": 1e-06, "threshold": "<= 1e-9", "lesson": "R7,B12", "detail": {}}]}

Rules:

* The writer emits English status values only (``PASS FAIL WARN SKIP NOTM INFO``) and ASCII-only JSON.
* The reader additionally understands legacy non-English verdict strings and maps them to the English
  values (see ``LEGACY_STATUS``). They are read, never written.
* ``NOTM`` means "applies but could not be measured". It is never a pass.
* Exit codes are the same in every tool: see ``EXIT_*``.

This module depends on the standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "gate-result/1"

PASS, FAIL, WARN, SKIP, NOTM, INFO = "PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO"
STATUSES = (PASS, FAIL, WARN, SKIP, NOTM, INFO)

EXIT_OK = 0        # verdict PASS or WARN
EXIT_FAIL = 1      # any gate FAIL or NOTM, or nothing measured (same as the studio audit: not measured != pass)
EXIT_USAGE = 2     # bad command line
EXIT_IO = 3        # unreadable / unwritable input or output
EXIT_INTERNAL = 4  # internal error

# Legacy verdict strings seen in older producers. Kept as unicode escapes so this file stays ASCII
# (the repository leak-guard rejects non-English letters). They are accepted by the reader only.
LEGACY_STATUS: dict[str, str] = {
    "GE\u00c7T\u0130": PASS,                     # passed
    "GECTI": PASS,                               # ASCII-folded form of the same word
    "KALDI": FAIL,                               # failed
    "\u00d6L\u00c7\u00dcLMED\u0130": NOTM,       # not measured
    "OLCULMEDI": NOTM,                           # ASCII-folded form of the same word
    "NOT MEASURED": NOTM,                        # audit report verdict wording
    "PASS (warnings)": WARN,                     # audit report verdict wording
}

# Identifier namespaces (see docs/GATE_RESULT.md). Informational: an id only has to match ID_RE.
ID_RE = re.compile(r"[A-Z]{1,3}[0-9]{2,3}")  # used with fullmatch
NAMESPACES = {
    "C": "studio audit (C01-C36)",
    "X": "mjbx check (X01-X10)",
    "S": "render_qa screen gates (S01-S07)",
    "RS": "render_qa resource-sampler (RS01-RS02)",
}

_GATE_KEYS = {"id", "name", "status", "value", "threshold", "lesson", "detail"}
_REQUIRED_GATE_KEYS = {"id", "name", "status"}
_TOP_KEYS = {"schema", "tool", "tool_version", "inputs", "gates"}


class GateError(ValueError):
    """The document does not follow gate-result/1. ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


# ---------------------------------------------------------------- status

def normalize_status(value: Any) -> str:
    """Map a verdict string (English or legacy) to one of STATUSES. Raises GateError if unknown."""
    if isinstance(value, str):
        v = value.strip()
        if v in STATUSES:
            return v
        if v in LEGACY_STATUS:
            return LEGACY_STATUS[v]
    raise GateError([f"unknown status {value!r}"])


# ---------------------------------------------------------------- building

def make_gate(gid: str, name: str, status: str, value: Any = None, threshold: str | None = None,
              lesson: str | None = None, detail: Mapping[str, Any] | None = None) -> dict:
    """One gate row. Status must already be English (use ``normalize_status`` for legacy input)."""
    return {"id": gid, "name": name, "status": status, "value": value, "threshold": threshold,
            "lesson": lesson, "detail": dict(detail) if detail else {}}


def make_result(tool: str, tool_version: str, gates: Iterable[Mapping[str, Any]],
                inputs: Mapping[str, str] | None = None) -> dict:
    return {"schema": SCHEMA, "tool": tool, "tool_version": tool_version,
            "inputs": dict(inputs) if inputs else {}, "gates": [dict(g) for g in gates]}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exit_code(doc: Mapping[str, Any]) -> int:
    """EXIT_OK only when ``overall(doc)`` is PASS or WARN. FAIL, NOTM and an empty or all-SKIP/INFO
    gate list give EXIT_FAIL, so a gate that was not measured never passes a stage."""
    return EXIT_OK if overall(doc) in (PASS, WARN) else EXIT_FAIL


def _status_or_none(v: Any) -> str | None:
    try:
        return normalize_status(v)  # legacy words count too
    except GateError:
        return None


def overall(doc: Mapping[str, Any]) -> str:
    """FAIL > NOTM > WARN > PASS (INFO and SKIP do not count). An empty gate list is NOTM."""
    st = [_status_or_none(g.get("status")) for g in doc.get("gates", [])]
    if FAIL in st:
        return FAIL
    if not any(s in (PASS, WARN, NOTM) for s in st) or NOTM in st:
        return NOTM
    return WARN if WARN in st else PASS


# ---------------------------------------------------------------- validation

def _json_ok(v: Any, path: str, errors: list[str]) -> None:
    """Value must be strict JSON: no NaN / Infinity, string keys only."""
    if isinstance(v, float):
        if not math.isfinite(v):
            errors.append(f"{path}: non-finite number")
    elif isinstance(v, Mapping):
        for k, x in v.items():
            if not isinstance(k, str):
                errors.append(f"{path}: non-string key {k!r}")
            else:
                _json_ok(x, f"{path}.{k}", errors)
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _json_ok(x, f"{path}[{i}]", errors)
    elif v is None or isinstance(v, (str, int, bool)):
        pass
    else:
        errors.append(f"{path}: not JSON-serialisable ({type(v).__name__})")


def validation_errors(doc: Any) -> list[str]:
    """All problems of a document against the strict (writer) form. Empty list means valid."""
    errs: list[str] = []
    if not isinstance(doc, Mapping):
        return ["document is not an object"]
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}, got {doc.get('schema')!r}")
    for k in ("tool", "tool_version"):
        if not isinstance(doc.get(k), str) or not doc.get(k):
            errs.append(f"{k} must be a non-empty string")
    inputs = doc.get("inputs")
    if not isinstance(inputs, Mapping):
        errs.append("inputs must be an object")
    else:
        for k, v in inputs.items():
            if not isinstance(k, str) or not isinstance(v, str) or not v:
                errs.append(f"inputs[{k!r}] must map a name to a non-empty hash string")
    for k in doc:
        if k not in _TOP_KEYS:
            errs.append(f"unknown top-level key {k!r}")
    gates = doc.get("gates")
    if not isinstance(gates, (list, tuple)):
        errs.append("gates must be an array")
        return errs
    seen: set[str] = set()
    for i, g in enumerate(gates):
        p = f"gates[{i}]"
        if not isinstance(g, Mapping):
            errs.append(f"{p}: not an object")
            continue
        for k in _REQUIRED_GATE_KEYS - set(g):
            errs.append(f"{p}: missing {k!r}")
        for k in g:
            if k not in _GATE_KEYS:
                errs.append(f"{p}: unknown key {k!r}")
        gid = g.get("id")
        if "id" in g:
            if not isinstance(gid, str) or not ID_RE.fullmatch(gid):
                errs.append(f"{p}: id {gid!r} does not match {ID_RE.pattern}")
            elif gid in seen:
                errs.append(f"{p}: duplicate id {gid!r}")
            else:
                seen.add(gid)
        if "name" in g and (not isinstance(g["name"], str) or not g["name"]):
            errs.append(f"{p}: name must be a non-empty string")
        if "status" in g and g["status"] not in STATUSES:
            errs.append(f"{p}: status {g['status']!r} not in {'|'.join(STATUSES)}")
        for k in ("threshold", "lesson"):
            if g.get(k) is not None and not isinstance(g[k], str):
                errs.append(f"{p}: {k} must be a string or null")
        if g.get("detail") is not None and not isinstance(g["detail"], Mapping):
            errs.append(f"{p}: detail must be an object")
        if "value" in g:
            _json_ok(g["value"], f"{p}.value", errs)
        if isinstance(g.get("detail"), Mapping):
            _json_ok(g["detail"], f"{p}.detail", errs)
    return errs


def validate(doc: Any) -> dict:
    """Return ``doc`` if it follows gate-result/1 (English statuses), else raise GateError."""
    errs = validation_errors(doc)
    if errs:
        raise GateError(errs)
    return doc  # type: ignore[return-value]


# ---------------------------------------------------------------- writing

def dumps(doc: Mapping[str, Any], *, indent: int | None = 2) -> str:
    """Validated, ASCII-only JSON text (English statuses only; legacy values are rejected here)."""
    validate(doc)
    return json.dumps(doc, indent=indent, ensure_ascii=True, allow_nan=False)


def write(path: str | Path, doc: Mapping[str, Any]) -> None:
    text = dumps(doc) + "\n"
    p = Path(path)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:  # LF on every OS: equal hashes
            f.write(text)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- reading

def normalize(doc: Any) -> dict:
    """Lenient read: legacy status strings become English, then the strict validation runs."""
    if not isinstance(doc, Mapping):
        raise GateError(["document is not an object"])
    out = {k: v for k, v in doc.items()}
    gates = []
    raw = doc.get("gates")
    if isinstance(raw, (list, tuple)):
        for i, g in enumerate(raw):
            if isinstance(g, Mapping):
                g = dict(g)
                if "status" in g:
                    try:
                        g["status"] = normalize_status(g["status"])
                    except GateError:
                        pass  # left as is; validation reports it
                gates.append(g)
            else:
                gates.append(g)
        out["gates"] = gates
    errs = validation_errors(out)
    if errs:
        raise GateError(errs)
    return out


def loads(text: str) -> dict:
    try:
        data = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except ValueError as e:
        raise GateError([f"invalid JSON: {e}"]) from e
    return normalize(data)


def read(path: str | Path) -> dict:
    return loads(Path(path).read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------- studio audit mapping

def from_audit_row(row: Mapping[str, Any]) -> dict:
    """Map one studio ``audit.Report`` row to a gate.

    Row keys: ``id, check, status, value, threshold, lesson, note``. Mapping:
    ``check -> name``, ``note -> detail.note`` (only when non-empty); ``threshold`` and ``lesson`` are
    kept as text. ``value`` is passed through (numpy scalars are converted to Python numbers).
    """
    thr = row.get("threshold")
    les = row.get("lesson")
    note = row.get("note")
    return make_gate(
        row["id"], row["check"], normalize_status(row["status"]), _plain(row.get("value")),
        None if thr is None else str(thr), None if les is None else str(les),
        {"note": str(note)} if note else None)


def from_audit_report(report: Any, *, tool: str = "audit", tool_version: str = "0",
                      inputs: Mapping[str, str] | None = None) -> dict:
    """Build a gate-result/1 document from an ``audit.Report`` (anything with ``.rows``) or a row list."""
    rows = getattr(report, "rows", report)
    if isinstance(rows, Mapping):  # an audit.json dict: rows live under "checks"
        rows = rows.get("checks")
    if not isinstance(rows, (list, tuple)):
        raise GateError(["audit report has no row list (expected .rows, a list, or a dict with 'checks')"])
    try:
        gates_ = [from_audit_row(r) for r in rows]
    except (KeyError, TypeError, AttributeError) as e:
        raise GateError([f"bad audit row: {e!r}"]) from e
    return validate(make_result(tool, tool_version, gates_, inputs))


def _plain(v: Any) -> Any:
    """numpy scalars/arrays and tuples to plain JSON types, without importing numpy."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, tuple):
        v = list(v)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, float) and not math.isfinite(v):
        return "NaN" if v != v else ("Infinity" if v > 0 else "-Infinity")  # strict JSON has no NaN
    return v
