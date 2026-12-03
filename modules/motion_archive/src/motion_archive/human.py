"""Human confirmation of decisions (``human-confirmation/1``) and the ``human-choice/1`` mark.

Decision events (``plan-approve``, ``choice``, ``select``, and a ``retract`` aimed at one of them) carry a
``confirmation`` object. There is no signing and no key handling anywhere in this module. Two modes:

``terminal`` (default)
    ``{"schema": "human-confirmation/1", "mode": "terminal", "typed": "<text>"}``. The text was typed by
    hand on a real console. ``terminal_confirmation`` refuses to produce it when stdin or stdout is not a
    real console, and the writer accepts only confirmations produced in the same process. ``typed`` must equal what the decision expects (see ``expected_typed``).

``log``
    ``{"schema": "human-confirmation/1", "mode": "log", "quote": "<verbatim>", "quote_at": "<as written>"}``.
    Human confirmation quotes are English, printable ASCII; non-ASCII quotes are rejected (this supersedes the
    earlier verbatim-quote wording). The quote and its timestamp are verified verbatim against a file the user chose (``decisions init`` or
    ``config set human-choice.log-file``). There is no default file name: an unset file is an error.

Honest limits: terminal mode cannot prove that a person (and not a script with a pseudo terminal) typed,
and log mode is a self-check against a file the user controls. Neither is anti-tamper.
"""
from __future__ import annotations

import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Mapping

from .errors import ArchiveError, ConfigError, UsageError, GateFailure

CONF_SCHEMA = "human-confirmation/1"
MARK_SCHEMA = "human-choice/1"
MODES = ("terminal", "log")
DECISION_EVENTS = ("plan-approve", "choice", "select")
QUOTE_MAX = 1000
QUOTE_AT_MAX = 40
TYPED_MAX = 64
WINDOW_LINES = 40

UNSET_MESSAGE = ("human-choice.log-file is not set: log mode needs a decisions file chosen by the user. "
                 "Run `motion-archive decisions init <path>` or `motion-archive config set human-choice.log-file <path>`.")


class ConfirmationRefused(UsageError):
    """No valid human confirmation could be produced (non-interactive call, unset log file, quote not found)."""


class QuoteRefused(ConfirmationRefused):
    """A decisions-file quote does not confirm this decision (a fragment, another number, an older line, another
    preview). It is a failed check, not a usage error: exit 1, nothing written."""

    code = 1


# ---------------------------------------------------------------- expected typed text

def expected_typed(event: Mapping[str, Any], *, preview_candidates: list | None = None,
                   target_event_id: str | None = None) -> str | None:
    """What a person types to confirm ``event`` in terminal mode, or ``None`` when it cannot be derived.

    select        position (1-based) of the chosen id in the preview's candidate list
    choice        ``0`` for ``stop``, else the number of candidates to generate
    plan-approve  the first 8 characters of ``plan_sha256``; when the decision names ``weak_ok`` or ``drop`` ids,
                  ``-`` and 8 hex characters of their digest are added, so the typed text binds the whole decision
    retract       the first 8 characters of the target event id
    """
    kind = event.get("event")
    if kind == "select":
        c = preview_candidates
        if not c or event.get("chosen") not in c:
            return None
        return str(c.index(event["chosen"]) + 1)
    if kind == "choice":
        if event.get("answer") == "stop":
            return "0"
        n = event.get("n")
        return str(n) if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else None
    if kind == "plan-approve":
        p = event.get("plan_sha256")
        if not (isinstance(p, str) and len(p) >= 8):
            return None
        wo, dr = _plan_lists(event)
        return p[:8] + (("-" + _lists_digest(wo, dr)) if (wo or dr) else "")
    if kind == "retract":
        t = target_event_id if target_event_id is not None else event.get("target_event")
        return t[:8] if isinstance(t, str) and len(t) >= 8 else None
    return None


def _plan_lists(event: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    return (sorted({str(x) for x in event.get("weak_ok") or []}), sorted({str(x) for x in event.get("drop") or []}))


def _lists_digest(weak_ok: list[str], drop: list[str], k: int = 8) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps({"weak_ok": weak_ok, "drop": drop}, sort_keys=True,
                                     separators=(",", ":")).encode("ascii")).hexdigest()[:k]


# ---------------------------------------------------------------- structure

_ASCII_RE = re.compile(r"[ -~]+")


def validate_confirmation(conf: Any) -> list[str]:
    """Structural problems of a confirmation object. Messages never contain the user's text."""
    if not isinstance(conf, Mapping):
        return ["confirmation is missing or not an object"]
    errs: list[str] = []
    if conf.get("schema") != CONF_SCHEMA:
        errs.append("confirmation.schema is wrong")
    mode = conf.get("mode")
    if mode not in MODES:
        errs.append("confirmation.mode must be 'terminal' or 'log'")
        return errs
    allowed = {"schema", "mode"} | ({"typed", "quote"} if mode == "terminal" else {"quote", "quote_at"})
    for k in conf:
        if k not in allowed:
            errs.append(f"confirmation has a key not allowed in {mode} mode: {k}")
    if mode == "terminal":
        t = conf.get("typed")
        if not isinstance(t, str) or not t or len(t) > TYPED_MAX or t != t.strip() or not _ASCII_RE.fullmatch(t):
            errs.append("confirmation.typed must be a short non-empty printable ASCII string")
        if "quote" in conf and not (isinstance(conf["quote"], str) and conf["quote"] and len(conf["quote"]) <= QUOTE_MAX
                                    and _ASCII_RE.fullmatch(conf["quote"])):
            errs.append("confirmation.quote must be English, printable ASCII (non-ASCII quotes are rejected)")
    else:
        q, at = conf.get("quote"), conf.get("quote_at")
        if not isinstance(q, str) or not q.strip() or len(q) > QUOTE_MAX:
            errs.append(f"confirmation.quote must be a non-empty string of at most {QUOTE_MAX} characters")
        elif not _ASCII_RE.fullmatch(q):
            errs.append("confirmation.quote must be English, printable ASCII (non-ASCII quotes are rejected)")
        if not isinstance(at, str) or not at.strip() or len(at) > QUOTE_AT_MAX or "\n" in at:
            errs.append(f"confirmation.quote_at must be a short one-line string")
    return errs


def check_typed(conf: Mapping[str, Any], expected: str | None) -> bool:
    return conf.get("mode") == "terminal" and expected is not None and conf.get("typed") == expected


# ---------------------------------------------------------------- log mode

def verify_quote(log_text: str, quote: str, quote_at: str, window: int = WINDOW_LINES) -> tuple[bool, str]:
    """Is ``quote`` verbatim in ``log_text`` and does ``quote_at`` appear verbatim on the quote's first line
    or on one of the ``window`` lines before it? Returns ``(ok, reason)``; the reason never repeats text."""
    text = log_text.replace("\r\n", "\n").replace("\r", "\n")
    if not quote or not quote_at:
        return False, "empty quote or timestamp"
    lines = text.split("\n")
    starts = []
    pos = 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    found = False
    i = text.find(quote)
    while i != -1:
        found = True
        # first line of the match
        lq = max(k for k, s in enumerate(starts) if s <= i)
        for lt in range(max(0, lq - window), lq + 1):
            if quote_at in lines[lt]:
                return True, "found"
        i = text.find(quote, i + 1)
    return False, ("timestamp not found near the quote" if found else "quote not found in the file")


_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{1,2}[.:]\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{4}[ T]\d{1,2}[.:]\d{2}")
QUOTE_MIN = 8


def _has_token(text: str, token: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])", text) is not None


def log_binding_problems(event: Mapping[str, Any], conf: Mapping[str, Any], expected: str | None,
                         preview: Mapping[str, Any] | None = None, root: Mapping[str, Any] | None = None) -> list[str]:
    """A log quote must be one whole decision row of the decisions file that names the decision field by field
    (see the row grammar below). ``preview`` is the event the decision is based on (a select: its preview; a
    choice: its basis; a retract: its direct target); ``root`` is, for a retract, the decision at the end of the
    chain of targets."""
    out: list[str] = []
    kind = event.get("event")
    if kind == "select":
        return select_row_problems(event, conf, expected, preview)
    q, at = conf.get("quote", ""), conf.get("quote_at", "")
    if not _TS_RE.search(at):
        out.append("confirmation.quote_at must look like a timestamp (for example 2026-12-01 10:00)")
    if len(q.strip()) < QUOTE_MIN:
        out.append(f"confirmation.quote must have at least {QUOTE_MIN} characters")
    if kind in ("choice", "retract", "plan-approve"):
        out.extend(decision_row_problems(event, conf, preview, root))
    else:
        out.append("this event is not a decision that a quote can confirm")
    return out


# ---------------------------------------------------------------- select rows (decisions-file mode)
#
# In log mode a ``select`` is confirmed by ONE whole line of the person's decisions file, written after the person
# watched the grid. The decision itself is a field of that line, never free text:
#
#     <YYYY-MM-DD HH:MM> select <N> preview <12 hex> grid <12 hex> video <V> slot <S> [; free text]
#
# ``<12 hex>`` after ``preview`` is the prefix of the preview event id and after ``grid`` the prefix of the grid
# file hash that the person watched. The number, the preview, the grid, the video and the slot are parsed from the
# fields; a fragment of a line, a line that names another number, an older line or a line that was written for
# another (for example reordered) preview confirms nothing. The ``preview`` command prints the row to copy.

SELECT_ROW_RE = re.compile(
    r"(?P<at>\d{4}-\d{2}-\d{2} \d{2}:\d{2}) select (?P<n>\d{1,3}) motion (?P<motion>[0-9a-f]{12,64}) preview (?P<pv>[0-9a-f]{12,64}) grid (?P<grid>[0-9a-f]{12,64}) "
    r"video (?P<video>\S+) slot (?P<slot>\S+)(?: ?; ?.*)?")
CR, LF = chr(13), chr(10)
CRLF = CR + LF
ROW_HEX = 12                  # hex characters of an id or hash named in a row (48 bits; a prefix of 12 to 64 is read)
_AT_SLACK_HOURS = 14          # a written local time may be this far from UTC


def motion_prefix(candidate_id: str) -> str:
    """The 12 hex characters of a motion id that are drawn into its grid cell and written into a select row."""
    return candidate_id[2:2 + ROW_HEX] if candidate_id.startswith("m_") else candidate_id[:ROW_HEX]


def select_row_template(number: int, preview_id: str, grid_sha256: str, video: str, slot: str, candidate_id: str) -> str:
    return (f"select {number} motion {motion_prefix(candidate_id)} preview {preview_id[:ROW_HEX]} "
            f"grid {grid_sha256[:ROW_HEX]} video {video} slot {slot}")


def parse_select_row(quote: str) -> dict | None:
    """The fields of a select row, or ``None`` when the text is not exactly one such row."""
    m = SELECT_ROW_RE.fullmatch(quote.strip())
    if m is None:
        return None
    d = m.groupdict()
    d["n"] = int(d["n"])
    return d


def verify_decision_line(log_text: str, quote: str, quote_at: str) -> tuple[bool, str]:
    """Is ``quote`` exactly one whole line of the decisions file (not a part of a line) that starts with ``quote_at``?"""
    if not quote or not quote_at:
        return False, "empty quote or timestamp"
    text = log_text.replace(CRLF, LF).replace(CR, LF)
    q = quote.strip()
    if not q.startswith(quote_at):
        return False, "the timestamp is not the start of the quoted line"
    if q in (ln.strip() for ln in text.split(LF)):
        return True, "found"
    return False, "the quote is not a whole line of the decisions file"


def verify_log_confirmation(log_text: str, event: Mapping[str, Any], conf: Mapping[str, Any]) -> tuple[bool, str]:
    """Check a log confirmation against the file: every decision (select, choice, plan-approve, retract) needs one
    whole row of the decisions file, not a part of a line."""
    return verify_decision_line(log_text, conf["quote"], conf["quote_at"])


def _row_at_utc(at: str):
    import datetime as _dt
    return _dt.datetime.strptime(at, "%Y-%m-%d %H:%M")


def select_row_problems(event: Mapping[str, Any], conf: Mapping[str, Any], expected: str | None,
                        preview: Mapping[str, Any] | None) -> list[str]:
    """What a select row must say to confirm exactly this event."""
    import datetime as _dt
    out: list[str] = []
    row = parse_select_row(conf.get("quote", ""))
    if row is None:
        return ["the quote is not a decision row: '<date time> select N motion <12 hex> preview <12 hex> grid <12 hex> video V slot S'"]
    if row["at"] != conf.get("quote_at"):
        out.append("the timestamp of the row is not quote_at")
    if expected is None:
        out.append("the expected answer of this decision cannot be derived")
    elif str(row["n"]) != expected:
        out.append("the row names another candidate number than the one selected")
    if (row["video"], row["slot"]) != (event.get("video"), event.get("slot")):
        out.append("the row names another video or slot")
    if not str(event.get("preview", "")).startswith(row["pv"]):
        out.append("the row was written for another preview")
    # the motion id the person SAW drawn in the cell must be the candidate recorded at that cell number
    cands = preview.get("candidates") if preview is not None else None
    if not isinstance(cands, list) or not 1 <= row["n"] <= len(cands):
        out.append("the motion named in the row cannot be checked against the preview")
    else:
        rec = str(cands[row["n"] - 1])
        rec_hex = rec[2:] if rec.startswith("m_") else rec
        if not rec_hex.startswith(row["motion"]):
            out.append("the row names another motion than the candidate recorded at that cell number")
        if str(event.get("chosen", "")) != rec:
            out.append("the selected candidate is not the one recorded at that cell number")
    if preview is not None:
        if not str(preview.get("grid_sha256", "")).startswith(row["grid"]):
            out.append("the row names another grid than the one of the preview")
        try:
            at = _row_at_utc(row["at"])
            pt = _dt.datetime.strptime(preview["created_utc"], "%Y-%m-%dT%H:%M:%SZ")
            if at < pt - _dt.timedelta(hours=_AT_SLACK_HOURS):
                out.append("the row is older than the preview it confirms")
        except (ValueError, KeyError, TypeError):
            out.append("the row time or the preview time cannot be read")
    return out


# ---------------------------------------------------------------- choose, retract and approve rows
#
#     <YYYY-MM-DD HH:MM> choose generate <N> video <V> slot <S> [; free text]
#     <YYYY-MM-DD HH:MM> choose stop video <V> slot <S> [; free text]
#     <YYYY-MM-DD HH:MM> retract <12 hex of the event id> [video <V> slot <S>] [; free text]
#     <YYYY-MM-DD HH:MM> approve plan <12 hex of the plan id> [code <8 hex>] [; free text]
#
# ``video``/``slot`` follow ``retract`` exactly when the retracted decision has them (a select or a choice), and
# ``code`` follows ``approve`` exactly when the approval names weak_ok or drop ids (the code printed by the tool).

_AT = r"(?P<at>\d{4}-\d{2}-\d{2} \d{2}:\d{2}) "
_TAIL = r"(?: ?; ?.*)?"
_VS = r"video (?P<video>\S+) slot (?P<slot>\S+)"
CHOOSE_ROW_RE = re.compile(_AT + r"(?P<verb>choose) (?P<answer>generate|stop)(?: (?P<n>\d{1,3}))? basis (?P<basis>[0-9a-f]{12,64}) "
                           + _VS + _TAIL)
RETRACT_ROW_RE = re.compile(_AT + r"(?P<verb>retract) (?P<id>[0-9a-f]{12,64})(?: " + _VS + r")?" + _TAIL)
APPROVE_ROW_RE = re.compile(_AT + r"(?P<verb>approve) plan (?P<plan>[0-9a-f]{12,64})(?: code (?P<code>[0-9a-f]{12}))?" + _TAIL)


def choose_row_template(answer: str, n: int | None, video: str, slot: str, basis_id: str) -> str:
    return (f"choose {answer}" + (f" {n}" if answer == "generate" else "")
            + f" basis {basis_id[:ROW_HEX]} video {video} slot {slot}")


def retract_row_template(target_id: str, root: Mapping[str, Any] | None) -> str:
    vs = f" video {root['video']} slot {root['slot']}" if root and "video" in root and "slot" in root else ""
    return f"retract {target_id[:ROW_HEX]}{vs}"


def approve_row_template(plan_sha256: str, weak_ok: list[str], drop: list[str]) -> str:
    wo, dr = _plan_lists({"weak_ok": weak_ok, "drop": drop})
    return f"approve plan {plan_sha256[:ROW_HEX]}" + (f" code {_lists_digest(wo, dr, ROW_HEX)}" if (wo or dr) else "")


def parse_decision_row(quote: str) -> dict | None:
    """The fields of a choose, retract or approve row, or ``None`` when the text is not exactly one such row."""
    for rx in (CHOOSE_ROW_RE, RETRACT_ROW_RE, APPROVE_ROW_RE):
        m = rx.fullmatch(quote.strip())
        if m is not None:
            return m.groupdict()
    return None


def _row_older_than(row_at: str, created_utc: Any) -> bool | None:
    """True when the row is older than ``created_utc`` (a UTC stamp) by more than the slack; None when unreadable."""
    import datetime as _dt
    try:
        at = _row_at_utc(row_at)
        t = _dt.datetime.strptime(created_utc, "%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, TypeError):
        return None
    return at < t - _dt.timedelta(hours=_AT_SLACK_HOURS)


def decision_row_problems(event: Mapping[str, Any], conf: Mapping[str, Any], ref: Mapping[str, Any] | None,
                          root: Mapping[str, Any] | None) -> list[str]:
    """What a choose, retract or approve row must say to confirm exactly this event. ``ref`` is the event the
    decision rests on (choice: its basis, retract: its target); the row may not be older than it."""
    kind = event.get("event")
    row = parse_decision_row(conf.get("quote", ""))
    shape = {"choice": "'<date time> choose generate N basis <12 hex> video V slot S' or '<date time> choose stop basis <12 hex> video V slot S'",
             "retract": "'<date time> retract <12 hex> [video V slot S]'",
             "plan-approve": "'<date time> approve plan <12 hex> [code <12 hex>]'"}[kind]
    if row is None:
        return [f"the quote is not a decision row: {shape}"]
    out: list[str] = []
    if row["at"] != conf.get("quote_at"):
        out.append("the timestamp of the row is not quote_at")
    want_verb = {"choice": "choose", "retract": "retract", "plan-approve": "approve"}[kind]
    if row["verb"] != want_verb:
        return out + [f"the row is not a {want_verb} row"]
    if kind == "choice":
        if row["answer"] != event.get("answer"):
            out.append("the row names another answer")
        want_n = str(event.get("n")) if event.get("answer") == "generate" else None
        if row["n"] != want_n:
            out.append("the row names another count")
        if (row["video"], row["slot"]) != (event.get("video"), event.get("slot")):
            out.append("the row names another video or slot")
        if not str((event.get("basis") or {}).get("event_id", "")).startswith(row["basis"]):
            out.append("the row names another event as its basis")
    elif kind == "retract":
        if not str(event.get("target_event", "")).startswith(row["id"]):
            out.append("the row names another event than the one retracted")
        want_vs = (root["video"], root["slot"]) if root and "video" in root and "slot" in root else (None, None)
        if (row["video"], row["slot"]) != want_vs:
            out.append("the row names another video or slot than the retracted decision, or leaves it out")
    else:
        if not str(event.get("plan_sha256", "")).startswith(row["plan"]):
            out.append("the row names another plan")
        wo, dr = _plan_lists(event)
        want_code = _lists_digest(wo, dr, ROW_HEX) if (wo or dr) else None
        if row["code"] != want_code:
            lists = f"weak_ok [{', '.join(wo)}] drop [{', '.join(dr)}]"
            out.append(f"the row must carry the decision code 'code {want_code}' for {lists}" if want_code else
                       "the row carries a decision code but the approval names no weak_ok or drop ids")
    if ref is not None and kind != "plan-approve":
        old = _row_older_than(row["at"], ref.get("created_utc"))
        if old is None:
            out.append("the row time or the time of the event it rests on cannot be read")
        elif old:
            out.append("the row is older than the event it rests on")
    return out


def precheck_row(event: Mapping[str, Any], conf: Mapping[str, Any], ref: Mapping[str, Any] | None = None,
                 root: Mapping[str, Any] | None = None) -> None:
    """Refuse (exit 1, nothing written) a choose, retract or approve row that does not confirm exactly ``event``."""
    probs = decision_row_problems(event, conf, ref, root)
    if probs:
        raise QuoteRefused("log confirmation refused: " + "; ".join(probs[:3]))


def english_statement(event: Mapping[str, Any], typed: str) -> str:
    """The English sentence the tool records for a terminal confirmation. It is generated here from the event
    fields, never from what the person typed beyond the confirming input itself, so the catalog only ever
    holds English ASCII whatever language the person works in."""
    kind = event.get("event")
    head = "Confirmed at an interactive terminal: "
    if kind == "select":
        body = f"candidate {event.get('chosen')} selected for video {event.get('video')}, slot {event.get('slot')}"
    elif kind == "choice":
        body = f"answer {event.get('answer')} (n={event.get('n')}) given for video {event.get('video')}, slot {event.get('slot')}"
    elif kind == "plan-approve":
        wo, dr = _plan_lists(event)
        body = f"plan {str(event.get('plan_sha256'))[:8]} approved"
        for label, items in (("weak links accepted", wo), ("candidates dropped", dr)):
            if items:
                more = f" and {len(items) - 20} more" if len(items) > 20 else ""
                body += f"; {label}: " + ", ".join(items[:20]) + more
        if wo or dr:
            body += f"; decision code {_lists_digest(wo, dr)}"
    elif kind == "retract":
        body = f"retraction of event {str(event.get('target_event'))[:8]} confirmed"
    else:
        body = f"{kind} confirmed"
    return f"{head}{body}; confirming input: {typed}."


def normalize_typed(text: str) -> str:
    """Digits typed in another script (Arabic-Indic, fullwidth, ...) become ASCII digits; nothing else changes
    except Unicode compatibility folding. The original characters are never stored."""
    t = unicodedata.normalize("NFKC", text).strip()
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() and not c.isascii() else c for c in t)


def read_log_file(path: Path | None) -> str:
    if path is None:
        raise ConfirmationRefused(UNSET_MESSAGE)
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        raise ConfirmationRefused("the configured decisions file cannot be read") from None


def log_confirmation(quote: str, quote_at: str, log_file: Path | None, *, whole_line: bool = True) -> dict:
    """Build a log-mode confirmation after verifying it against the user's decisions file. ``whole_line`` is the
    rule of a select: the quote must be one whole line of the file (a failed check is a ``QuoteRefused``)."""
    conf = {"schema": CONF_SCHEMA, "mode": "log", "quote": quote, "quote_at": quote_at}
    errs = validate_confirmation(conf)
    if errs:
        raise ConfirmationRefused("; ".join(errs))
    text = read_log_file(log_file)
    if whole_line:
        ok, reason = verify_decision_line(text, quote, quote_at)
        if not ok:
            raise QuoteRefused(f"log confirmation refused: {reason}")
        return conf
    ok, reason = verify_quote(text, quote, quote_at)
    if not ok:
        raise ConfirmationRefused(f"log confirmation refused: {reason}")
    return conf


# ---------------------------------------------------------------- terminal mode
#
# A terminal confirmation can only be produced by ``terminal_confirmation`` / ``prompt_terminal`` after a real
# console check. Each one produced in this process is recorded; ``Archive.commit`` accepts a terminal
# confirmation only if it was produced here and consumes it (single use). A hand-built dict, a stream that
# merely answers ``isatty()`` and a call from a process without a console are all refused at the writer.
# Confirmations already on disk (for example arriving through a merge) cannot be re-checked for issuance; the
# fold only validates their structure and the typed text (see AR33 notes).

HOOK_ENV = "MOTION_ARCHIVE_TEST_HOOKS"          # test hook: duck-typed streams are accepted when set to "1"
_ISSUED: dict[str, int] = {}


def _key(conf: Mapping[str, Any]) -> str:
    import json
    return json.dumps(dict(conf), sort_keys=True, separators=(",", ":"))


def _real_console(f) -> bool:
    """True only for an actual terminal. On Windows the NUL device answers ``isatty()`` with True, so the
    console mode is queried instead."""
    import os
    try:
        fd = f.fileno()
    except (AttributeError, ValueError, OSError):
        return False
    try:
        if not os.isatty(fd):
            return False
        if sys.platform == "win32":
            import ctypes
            import msvcrt
            mode = ctypes.c_uint32()
            return bool(ctypes.windll.kernel32.GetConsoleMode(msvcrt.get_osfhandle(fd), ctypes.byref(mode)))
        return True
    except (OSError, ValueError, AttributeError):
        return False


def _interactive(stdin, stdout) -> bool:
    # Test hook. It is honoured only in a process that has imported pytest, so an environment variable set in an
    # agent's shell changes nothing. Honest limit: code that runs inside this process can still import pytest and
    # set the variable; a process that can do that can also monkeypatch the console check. See docs/MOTION_WORKFLOW.md.
    if os.environ.get(HOOK_ENV) == "1" and "pytest" in sys.modules and _isatty(stdin) and _isatty(stdout):
        return True
    return _real_console(stdin) and _real_console(stdout)


def terminal_confirmation(typed: str, *, stdin=None, stdout=None) -> dict:
    """Build a terminal-mode confirmation. Refused unless stdin and stdout are real terminals."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    if not _interactive(stdin, stdout):
        raise ConfirmationRefused("terminal confirmation needs an interactive terminal (stdin and stdout)")
    conf = {"schema": CONF_SCHEMA, "mode": "terminal", "typed": normalize_typed(typed)}
    errs = validate_confirmation(conf)
    if errs:
        raise ConfirmationRefused("; ".join(errs))
    _ISSUED[_key(conf)] = _ISSUED.get(_key(conf), 0) + 1
    return conf


def consume_issued(conf: Mapping[str, Any]) -> bool:
    """Writer side: was this exact terminal confirmation produced by this process? Single use."""
    k = _key({x: conf[x] for x in ("schema", "mode", "typed") if x in conf})     # the tool-added quote is not part of it
    n = _ISSUED.get(k, 0)
    if n <= 0:
        return False
    if n == 1:
        del _ISSUED[k]
    else:
        _ISSUED[k] = n - 1
    return True


def _isatty(f) -> bool:
    try:
        return bool(f.isatty())
    except (AttributeError, ValueError):
        return False


def prompt_terminal(prompt: str, *, stdin=None, stdout=None) -> dict:
    """Ask on the terminal and return a terminal confirmation of what was typed."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    if not _interactive(stdin, stdout):
        raise ConfirmationRefused("terminal confirmation needs an interactive terminal (stdin and stdout)")
    stdout.write(prompt)
    stdout.flush()
    return terminal_confirmation(stdin.readline().strip(), stdin=stdin, stdout=stdout)


# ---------------------------------------------------------------- the mark

def build_mark(select_event: Mapping[str, Any], preview_event: Mapping[str, Any], *,
               total: int | None = None, enabled: bool = True) -> dict | None:
    """``human-choice/1`` mark for the motion chosen by ``select_event``. ``None`` when disabled.

    Fields: ``chosen`` (true), ``mode``, ``decision_id`` (the ``select`` event id, stable), ``at`` (UTC),
    ``candidate {number, shown, total}`` and ``motion``. No personal data: no name, no quote, no path."""
    if not enabled:
        return None
    conf = select_event.get("confirmation")
    cands = list(preview_event.get("candidates", []))
    chosen = select_event.get("chosen")
    if not isinstance(conf, Mapping) or conf.get("mode") not in MODES or chosen not in cands:
        raise UsageError("cannot build a human-choice mark from this select event")
    return {"schema": MARK_SCHEMA, "chosen": True, "mode": conf["mode"],
            "decision_id": select_event["event_id"], "at": select_event["created_utc"],
            "candidate": {"number": cands.index(chosen) + 1, "shown": len(cands), "total": total},
            "motion": chosen}


_MARK_KEYS = {"schema", "chosen", "mode", "decision_id", "at", "candidate", "motion"}


def validate_mark(mark: Any) -> list[str]:
    from .ids import HEX64_RE, ENTRY_ID_RE, UTC_RE
    if not isinstance(mark, Mapping):
        return ["mark is not an object"]
    errs = []
    if set(mark) != _MARK_KEYS:
        errs.append("mark keys are not exactly the human-choice/1 keys")
    if mark.get("schema") != MARK_SCHEMA:
        errs.append("mark.schema is wrong")
    if mark.get("chosen") is not True:
        errs.append("mark.chosen must be true")
    if mark.get("mode") not in MODES:
        errs.append("mark.mode is wrong")
    if not (isinstance(mark.get("decision_id"), str) and HEX64_RE.fullmatch(mark["decision_id"])):
        errs.append("mark.decision_id must be an event id")
    if not (isinstance(mark.get("at"), str) and UTC_RE.fullmatch(mark["at"])):
        errs.append("mark.at must be a UTC timestamp")
    if not (isinstance(mark.get("motion"), str) and ENTRY_ID_RE.fullmatch(mark["motion"])):
        errs.append("mark.motion must be an entry id")
    c = mark.get("candidate")
    if not (isinstance(c, Mapping) and set(c) == {"number", "shown", "total"}
            and all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("number", "shown"))
            and (c["total"] is None or isinstance(c["total"], int)) and 1 <= c["number"] <= c["shown"]):
        errs.append("mark.candidate is wrong")
    return errs


def strip_mark(meta: Mapping[str, Any]) -> dict:
    """Remove the ``human-choice`` entry from a metadata dictionary (container tags, glTF extras, sidecars)."""
    return {k: v for k, v in meta.items() if k != "human-choice"}
