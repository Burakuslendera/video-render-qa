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
* An unknown or unreadable status never passes: ``overall`` counts it as NOTM (exit 1).
* Malformed input fails loud with ``GateError`` (bad JSON, duplicate keys, nesting deeper than ``MAX_DEPTH``,
  undecodable bytes), so a tool exits 3 and never 4 for a bad file.
* Exit codes are the same in every tool: see ``EXIT_*``.

Command line: ``python -m render_qa.gates validate FILE`` (exit 0 valid, 1 invalid, 3 unreadable).

This module depends on the standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
import uuid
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
    "FM": "render_qa final-mux (FM01-FM04)",
    "ST": "render_qa stitch-audit (ST01-ST06)",
    "GL": "render_qa glyph-check (GL01-GL02)",
}

MAX_DEPTH = 64   # deepest nesting accepted inside one gate's ``value`` / ``detail`` (and the reader's JSON text)
SHA256_RE = re.compile(r"[0-9a-f]{64}")      # used with fullmatch; ``strict`` mode for ``inputs`` values
ADDON_MODES = ("report-only", "enforce", "off")   # ``audit.json["addons"]["mode"]``

_GATE_KEYS = {"id", "name", "status", "value", "threshold", "lesson", "detail"}
_REQUIRED_GATE_KEYS = {"id", "name", "status"}
_TOP_KEYS = {"schema", "tool", "tool_version", "inputs", "gates"}


class GateError(ValueError):
    """The document does not follow gate-result/1. ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


# ---------------------------------------------------------------- status

_ASCII_WS = " \t\r\n"   # the only padding a status may carry; NBSP, U+3000, U+2028, U+0085, C0 separators are not


def normalize_status(value: Any) -> str:
    """Map a verdict string (English or legacy) to one of STATUSES. Raises GateError if unknown.

    The text is NFC-normalised first, so a decomposed (NFD) legacy word maps like the precomposed one. Nothing else is
    folded: lower case, the dotless-I upper-casing mixed with a cedilla letter, and compatibility forms are all
    rejected (a guess here could turn a failure into a pass)."""
    if isinstance(value, str):
        v = unicodedata.normalize("NFC", value).strip(_ASCII_WS)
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


def _status_or_notm(v: Any) -> str:
    """The English status of one gate status value; anything unknown or unreadable counts as NOTM."""
    try:
        return normalize_status(v)  # legacy words count too
    except GateError:
        return NOTM


def _gate_status(g: Any) -> str:
    """Status of one gate for ``overall``. A PASS or WARN that carries a non-finite measurement record
    (``detail.nonfinite`` from the Python mapping, ``detail.non_finite_value`` from the Rust writer) is NOTM:
    a value that could not be measured never passes."""
    if not isinstance(g, Mapping):
        return NOTM
    st = _status_or_notm(g.get("status"))
    det = g.get("detail")
    if st in (PASS, WARN) and isinstance(det, Mapping) and (det.get("nonfinite") or det.get("non_finite_value")):
        return NOTM
    return st


def overall(doc: Mapping[str, Any]) -> str:
    """FAIL > NOTM > WARN > PASS (INFO and SKIP do not count). An empty gate list is NOTM.

    Anything that is not a readable status counts as NOTM, never as "ignore": a gate with an unknown or missing
    status, a gate that is not an object, a gate list that is not a list, or a document that is not an object."""
    if not isinstance(doc, Mapping):
        return NOTM
    raw = doc.get("gates", [])
    if not isinstance(raw, (list, tuple)):
        return NOTM
    st = [_gate_status(g) for g in raw]
    if FAIL in st:
        return FAIL
    if not any(s in (PASS, WARN, NOTM) for s in st) or NOTM in st:
        return NOTM
    return WARN if WARN in st else PASS


# ---------------------------------------------------------------- validation

def _json_ok(v: Any, path: str, errors: list[str]) -> None:
    """Value must be strict JSON: no NaN / Infinity, string keys only, nesting at most ``MAX_DEPTH``.

    Iterative on purpose: a deeply nested value must give an error text, never a RecursionError."""
    stack: list[tuple[Any, str, int]] = [(v, path, 0)]
    while stack:
        x, p, depth = stack.pop()
        if isinstance(x, (Mapping, list, tuple)) and depth >= MAX_DEPTH:
            errors.append(f"{p}: nested deeper than {MAX_DEPTH} levels")
        elif isinstance(x, float):
            if not math.isfinite(x):
                errors.append(f"{p}: non-finite number")
        elif isinstance(x, Mapping):
            for k, y in x.items():
                if not isinstance(k, str):
                    errors.append(f"{p}: non-string key {k!r}")
                else:
                    stack.append((y, f"{p}.{k}", depth + 1))
        elif isinstance(x, (list, tuple)):
            for i, y in enumerate(x):
                stack.append((y, f"{p}[{i}]", depth + 1))
        elif x is None or isinstance(x, (str, int, bool)):
            pass
        else:
            errors.append(f"{p}: not JSON-serialisable ({type(x).__name__})")


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_PRINTABLE_ASCII_RE = re.compile(r"[\x20-\x7e]+")


def validation_errors(doc: Any, *, strict: bool = False) -> list[str]:
    """All problems of a document against the strict (writer) form. Empty list means valid.

    ``strict=True`` adds two opt-in rules that the default accepts for producers with other needs:
    every ``inputs`` value is a sha256 hex digest (``^[0-9a-f]{64}$``) and every gate name is printable ASCII.
    The default checks that an input hash is a non-empty string without control characters and that a name is
    non-empty without control characters."""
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
            if not isinstance(k, str) or not isinstance(v, str) or not v or _CTRL_RE.search(v):
                errs.append(f"inputs[{k!r}] must map a name to a non-empty hash string")
            elif strict and not SHA256_RE.fullmatch(v):
                errs.append(f"inputs[{k!r}] is not a sha256 hex digest (strict)")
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
        if "name" in g and (not isinstance(g["name"], str) or not g["name"] or _CTRL_RE.search(g["name"])):
            errs.append(f"{p}: name must be a non-empty string without control characters")
        elif strict and "name" in g and not _PRINTABLE_ASCII_RE.fullmatch(g["name"]):
            errs.append(f"{p}: name must be printable ASCII (strict)")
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


def validate(doc: Any, *, strict: bool = False) -> dict:
    """Return ``doc`` if it follows gate-result/1 (English statuses), else raise GateError."""
    errs = validation_errors(doc, strict=strict)
    if errs:
        raise GateError(errs)
    return doc  # type: ignore[return-value]


# ---------------------------------------------------------------- writing

def dumps(doc: Mapping[str, Any], *, indent: int | None = 2) -> str:
    """Validated, ASCII-only JSON text (English statuses only; legacy values are rejected here)."""
    validate(doc)
    try:
        return json.dumps(doc, indent=indent, ensure_ascii=True, allow_nan=False)
    except RecursionError as e:  # validate() caps the depth, so this is a second line of defence
        raise GateError(["document is nested too deeply to write"]) from e


def write(path: str | Path, doc: Mapping[str, Any]) -> None:
    text = dumps(doc) + "\n"
    p = Path(path)
    # unique per call (pid, thread, random): two threads or two calls on one path never share a temp file
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:12]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:  # LF on every OS: equal hashes
            f.write(text)
            f.flush()
            os.fsync(f.fileno())        # the content is on disk before the rename makes it the document
        for attempt in range(40):
            try:
                tmp.replace(p)
                break
            except PermissionError:   # Windows: the target is being replaced or read by another writer right now
                if attempt == 39:
                    raise
                time.sleep(0.005 * (attempt + 1))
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


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    """json.loads keeps the last of two equal keys silently; a second ``status`` must not overrule the first."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _parse_json(text: str) -> Any:
    """Strict JSON text to a value: no NaN / Infinity, no duplicate keys; every failure is a GateError."""
    try:
        doc = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
                         object_pairs_hook=_no_duplicate_keys)
    except RecursionError as e:
        raise GateError(["invalid JSON: nested too deeply"]) from e
    except ValueError as e:
        raise GateError([f"invalid JSON: {e}"]) from e
    # The C scanner's own recursion limit differs by platform (Windows raises RecursionError near 1000 levels, Linux
    # CPython 3.13 parses 5000 levels), so the "too deep is unreadable" contract is enforced here, the same everywhere.
    if _nesting_exceeds(doc, MAX_DEPTH + _DOC_FRAME_DEPTH):
        raise GateError(["invalid JSON: nested too deeply"])
    return doc


# A value sits inside the top object, the ``gates`` list and a gate object (3 levels) or ``inputs`` (2 levels), so a
# legal document is at most MAX_DEPTH + 3 levels deep; allow a little slack so a value just over MAX_DEPTH still gets
# the specific "nested deeper than" validation error, and only text far beyond it is called unreadable.
_DOC_FRAME_DEPTH = 8


def _nesting_exceeds(doc: Any, limit: int) -> bool:
    """True if ``doc`` nests lists / dicts deeper than ``limit`` levels. Iterative: never a RecursionError."""
    stack: list[tuple[Any, int]] = [(doc, 1)]
    while stack:
        x, depth = stack.pop()
        if isinstance(x, dict):
            if depth > limit:
                return True
            stack.extend((y, depth + 1) for y in x.values())
        elif isinstance(x, list):
            if depth > limit:
                return True
            stack.extend((y, depth + 1) for y in x)
    return False


def loads(text: str) -> dict:
    return normalize(_parse_json(text))


def read(path: str | Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:   # a ValueError, not an OSError: callers that catch GateError must see it
        raise GateError([f"not valid UTF-8: {e}"]) from e
    return loads(text)


# ---------------------------------------------------------------- studio audit mapping

def from_audit_row(row: Mapping[str, Any], *, report_only: bool = False) -> dict:
    """Map one studio ``audit.Report`` row to a gate.

    Row keys: ``id, check, status, value, threshold, lesson, note`` and the optional ``addon`` tag. Mapping:
    ``check -> name``, ``note -> detail.note`` (only when non-empty), ``addon -> detail.addon``; ``threshold`` and
    ``lesson`` are kept as text. ``value`` is passed through (numpy scalars are converted to Python numbers); a
    non-finite number becomes ``null`` and ``detail.nonfinite`` names it (see ``_plain``).

    ``report_only=True`` is for a tagged add-on row that the audit shows but does not count: the gate keeps its
    value and note, its status becomes ``INFO`` and ``detail.report_only_status`` holds the audit's own status, so
    the row stays visible and cannot move the overall verdict or the exit code.
    """
    thr = row.get("threshold")
    les = row.get("lesson")
    note = row.get("note")
    addon = row.get("addon")
    status = normalize_status(row["status"])      # an unknown status is a GateError even for a report-only row
    detail: dict[str, Any] = {}
    if note:
        detail["note"] = str(note)
    if addon:
        detail["addon"] = str(addon)
    value, nonfinite = _plain_value(row.get("value"))
    if nonfinite:
        detail["nonfinite"] = nonfinite
        if status in (PASS, WARN) and not report_only:     # not measurable: never a pass (as the Rust writer)
            detail["audit_status"] = status
            status = NOTM
    if report_only:
        detail["report_only_status"] = status
        status = INFO
    return make_gate(row["id"], row["check"], status, value, None if thr is None else str(thr),
                     None if les is None else str(les), detail or None)


def from_audit_report(report: Any, *, tool: str = "audit", tool_version: str = "0",
                      inputs: Mapping[str, str] | None = None, addons_mode: str | None = None) -> dict:
    """Build a gate-result/1 document from an ``audit.Report`` (anything with ``.rows``), a row list, or an
    ``audit.json`` dict (rows under ``checks``).

    Add-on rows (tagged ``"addon": "<module>"``) count in the audit verdict only when the audit enforces add-ons.
    The mode is the one recorded in the audit (``audit.json["addons"]["mode"]`` for dict input,
    ``report.enforce_addons`` for an ``audit.Report``). ``addons_mode`` supplies it only when the input records none; an
    argument that disagrees with a recorded mode is a GateError (it could hide an enforced add-on FAIL). Mode ``enforce`` counts the tagged rows; ``report-only`` and
    ``off`` keep them as ``INFO`` gates (see ``from_audit_row``); any other mode is a GateError. With no mode known
    at all (a bare row list, or an ``audit.json`` without an ``addons`` block) tagged rows count, which is the
    stricter reading. With a mode, ``overall`` of the result equals the audit's exit code whenever the audit
    measured at least one counted row.
    """
    stored = None
    rows = getattr(report, "rows", report)
    if hasattr(report, "enforce_addons"):
        stored = "enforce" if report.enforce_addons else "report-only"
    if isinstance(rows, Mapping):  # an audit.json dict: rows live under "checks"
        block = rows.get("addons")
        if block is not None and not isinstance(block, Mapping):
            raise GateError([f"audit.json 'addons' must be an object, got {type(block).__name__}"])
        if block is not None and block.get("mode") is not None:
            stored = block["mode"]
        rows = rows.get("checks")
    if stored is not None and stored not in ADDON_MODES:
        raise GateError([f"unknown add-on mode {stored!r} (expected {'|'.join(ADDON_MODES)})"])
    if addons_mode is not None and stored is not None and addons_mode != stored:
        raise GateError([f"addons_mode {addons_mode!r} conflicts with the mode recorded in the audit ({stored!r})"])
    mode = addons_mode if addons_mode is not None else stored
    if mode is not None and mode not in ADDON_MODES:
        raise GateError([f"unknown add-on mode {mode!r} (expected {'|'.join(ADDON_MODES)})"])
    if not isinstance(rows, (list, tuple)):
        raise GateError(["audit report has no row list (expected .rows, a list, or a dict with 'checks')"])
    try:
        gates_ = [from_audit_row(r, report_only=bool(mode in ("report-only", "off") and r.get("addon")))
                  for r in rows]
    except (KeyError, TypeError, AttributeError) as e:
        raise GateError([f"bad audit row: {e!r}"]) from e
    except RecursionError as e:
        raise GateError(["audit row value is nested too deeply"]) from e
    return validate(make_result(tool, tool_version, gates_, inputs))


def _nonfinite_token(v: float) -> str:
    return "NaN" if v != v else ("Infinity" if v > 0 else "-Infinity")


def _plain_value(v: Any) -> tuple[Any, dict[str, str]]:
    """``_plain`` plus the non-finite numbers found: ``(value, {"value[1]": "NaN"})``. A non-finite number
    becomes ``null`` (the type of ``value`` does not change) and ``detail.nonfinite`` records where it was."""
    found: dict[str, str] = {}
    return _plain(v, "value", found), found


def _plain(v: Any, path: str = "value", found: dict[str, str] | None = None) -> Any:
    """numpy scalars/arrays and tuples to plain JSON types, without importing numpy."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, tuple):
        v = list(v)
    if isinstance(v, list):
        return [_plain(x, f"{path}[{i}]", found) for i, x in enumerate(v)]
    if isinstance(v, dict):
        return {str(k): _plain(x, f"{path}.{k}", found) for k, x in v.items()}
    if isinstance(v, float) and not math.isfinite(v):
        if found is not None:
            found[path] = _nonfinite_token(v)
        return None                                  # strict JSON has no NaN; the token goes to detail.nonfinite
    return v


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    """``python -m render_qa.gates validate FILE [--strict] [--legacy]``: exit 0 valid, 1 invalid, 3 unreadable
    (missing file, not UTF-8, not strict JSON, nested too deeply), 2 usage error (argparse)."""
    ap = argparse.ArgumentParser(prog="python -m render_qa.gates", description="gate-result/1 tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check one gate-result/1 file")
    v.add_argument("file")
    v.add_argument("--strict", action="store_true", help="inputs are sha256 hex and names are printable ASCII")
    v.add_argument("--legacy", action="store_true", help="also accept the legacy status words (read form)")
    args = ap.parse_args(argv)
    try:
        text = Path(args.file).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        print(f"unreadable: not valid UTF-8: {e}", file=sys.stderr)
        return EXIT_IO
    except OSError as e:
        print(f"unreadable: {e}", file=sys.stderr)
        return EXIT_IO
    try:
        doc = _parse_json(text)
    except GateError as e:
        print(f"unreadable: {e}", file=sys.stderr)
        return EXIT_IO
    try:
        if args.legacy:
            doc = normalize(doc)
        errs = validation_errors(doc, strict=args.strict)
    except GateError as e:
        errs = e.errors
    if errs:
        for e in errs:
            print(f"invalid: {e}", file=sys.stderr)
        return EXIT_FAIL
    print("valid")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
