"""Human confirmation of decisions (``human-confirmation/1``) and the ``human-choice/1`` mark.

Decision events (``plan-approve``, ``choice``, ``select``, and a ``retract`` aimed at one of them) carry a
``confirmation`` object. There is no signing and no key handling anywhere in this module. Two modes:

``terminal`` (default)
    ``{"schema": "human-confirmation/1", "mode": "terminal", "typed": "<text>"}``. The text was typed by
    hand on a real TTY. ``terminal_confirmation`` refuses to produce it when stdin or stdout is not a
    terminal. ``typed`` must equal what the decision expects (see ``expected_typed``).

``log``
    ``{"schema": "human-confirmation/1", "mode": "log", "quote": "<verbatim>", "quote_at": "<as written>"}``.
    The quote and its timestamp are verified verbatim against a file the user chose (``decisions init`` or
    ``config set human-choice.log-file``). There is no default file name: an unset file is an error.

Honest limits: terminal mode cannot prove that a person (and not a script with a pseudo terminal) typed,
and log mode is a self-check against a file the user controls. Neither is anti-tamper.
"""
from __future__ import annotations

import re
import sys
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


# ---------------------------------------------------------------- expected typed text

def expected_typed(event: Mapping[str, Any], *, preview_candidates: list | None = None,
                   target_event_id: str | None = None) -> str | None:
    """What a person types to confirm ``event`` in terminal mode, or ``None`` when it cannot be derived.

    select        position (1-based) of the chosen id in the preview's candidate list
    choice        ``0`` for ``stop``, else the number of candidates to generate
    plan-approve  the first 8 characters of ``plan_sha256``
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
        return p[:8] if isinstance(p, str) and len(p) >= 8 else None
    if kind == "retract":
        t = target_event_id if target_event_id is not None else event.get("target_event")
        return t[:8] if isinstance(t, str) and len(t) >= 8 else None
    return None


# ---------------------------------------------------------------- structure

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
    allowed = {"schema", "mode"} | ({"typed"} if mode == "terminal" else {"quote", "quote_at"})
    for k in conf:
        if k not in allowed:
            errs.append(f"confirmation has a key not allowed in {mode} mode: {k}")
    if mode == "terminal":
        t = conf.get("typed")
        if not isinstance(t, str) or not t or len(t) > TYPED_MAX or t != t.strip():
            errs.append("confirmation.typed must be a short non-empty string")
    else:
        q, at = conf.get("quote"), conf.get("quote_at")
        if not isinstance(q, str) or not q.strip() or len(q) > QUOTE_MAX:
            errs.append(f"confirmation.quote must be a non-empty string of at most {QUOTE_MAX} characters")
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


def read_log_file(path: Path | None) -> str:
    if path is None:
        raise ConfirmationRefused(UNSET_MESSAGE)
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        raise ConfirmationRefused("the configured decisions file cannot be read") from None


def log_confirmation(quote: str, quote_at: str, log_file: Path | None) -> dict:
    """Build a log-mode confirmation after verifying it against the user's decisions file."""
    text = read_log_file(log_file)
    ok, reason = verify_quote(text, quote, quote_at)
    if not ok:
        raise ConfirmationRefused(f"log confirmation refused: {reason}")
    conf = {"schema": CONF_SCHEMA, "mode": "log", "quote": quote, "quote_at": quote_at}
    errs = validate_confirmation(conf)
    if errs:
        raise ConfirmationRefused("; ".join(errs))
    return conf


# ---------------------------------------------------------------- terminal mode

def terminal_confirmation(typed: str, *, stdin=None, stdout=None) -> dict:
    """Build a terminal-mode confirmation. Refused unless stdin and stdout are real terminals."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    if not (_isatty(stdin) and _isatty(stdout)):
        raise ConfirmationRefused("terminal confirmation needs an interactive terminal (stdin and stdout)")
    conf = {"schema": CONF_SCHEMA, "mode": "terminal", "typed": typed.strip()}
    errs = validate_confirmation(conf)
    if errs:
        raise ConfirmationRefused("; ".join(errs))
    return conf


def _isatty(f) -> bool:
    try:
        return bool(f.isatty())
    except (AttributeError, ValueError):
        return False


def prompt_terminal(prompt: str, *, stdin=None, stdout=None) -> dict:
    """Ask on the terminal and return a terminal confirmation of what was typed."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    if not (_isatty(stdin) and _isatty(stdout)):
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
