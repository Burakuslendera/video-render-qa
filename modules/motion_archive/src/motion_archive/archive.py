"""The archive object: configuration + store + writer lock + append-only catalog."""
from __future__ import annotations

import datetime as _dt
import os
import secrets
from pathlib import Path
from typing import Any, Mapping

from . import __version__, catalog, human
from .config import Config
from .errors import ArchiveError, CatalogError, GateFailure, LintFailure, UsageError
from .ids import canonical_line, event_id, iter_strings, new_nonce
from .lint import Rules, require_clean
from .lock import DEFAULT_WAIT_S, WriterLock
from .schema import LINE_MAX, validate_event
from .store import Store, crash_point, replace_with_retry


class Archive:
    def __init__(self, cfg: Config, rules: Rules | None = None):
        self.cfg = cfg
        lint_cfg = cfg.section("lint")
        self.rules = rules or Rules.load(
            base=cfg.base, leak_guard_config=lint_cfg.get("leak_guard_config", ""),
            forbidden_words_file=lint_cfg.get("forbidden_words_file", ""),
            private_patterns=lint_cfg.get("private_patterns", "required"),
            archive_root=cfg.data["archive"]["root"])
        self.store = Store(cfg.objects_dir, self.rules)

    # ------------------------------------------------------------------ plumbing
    def lock(self, wait_s: float = DEFAULT_WAIT_S) -> WriterLock:
        return WriterLock(self.cfg.archive_dir / ".lock", wait_s)

    @staticmethod
    def now() -> str:
        fixed = os.environ.get("MOTION_ARCHIVE_TEST_NOW")
        if fixed:
            from .ids import UTC_RE
            if not UTC_RE.fullmatch(fixed):
                raise UsageError("MOTION_ARCHIVE_TEST_NOW must look like 2026-01-31T12:00:00Z")
            return fixed
        return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def writer_id(self) -> str:
        p = self.cfg.archive_dir / ".writer_id"
        try:
            v = p.read_text(encoding="ascii").strip()
            if len(v) == 16:
                return v
        except OSError:
            pass
        v = secrets.token_hex(8)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v + "\n", encoding="ascii")
        return v

    def part_path(self, created_utc: str) -> Path:
        return self.cfg.catalog_dir / f"{created_utc[:7]}.jsonl"

    def fold(self) -> catalog.Fold:
        return catalog.fold(catalog.load_strict(self.cfg.catalog_dir))

    # ------------------------------------------------------------------ writing
    def build_event(self, kind: str, fields: Mapping[str, Any]) -> dict:
        ev = {"schema": "archive-event/1", "event": kind, "event_id": "", "nonce": new_nonce(),
              "created_utc": self.now(),
              "writer": {"tool": "motion-archive", "version": __version__, "writer_id": self.writer_id()}}
        ev.update(fields)
        ev["event_id"] = event_id(ev)
        return ev

    def check_decision(self, ev: dict, existing: list[dict]) -> None:
        """A decision event is written only with a valid human confirmation in the configured mode."""
        kind = ev["event"]
        decision = kind in human.DECISION_EVENTS
        if kind == "retract":
            tgt = next((e for e in existing if e["event_id"] == ev["target_event"]), None)
            decision = tgt is not None and catalog.needs_confirmation({e["event_id"]: e for e in existing}, tgt["event_id"])
        if not decision:
            return
        f = catalog.fold(existing + [ev])
        probs = f.problems.get(ev["event_id"], [])
        if probs:                                           # a quote that does not confirm this decision is a failed check: exit 1
            conf_ = ev.get("confirmation")
            cls = human.QuoteRefused if isinstance(conf_, dict) and conf_.get("mode") == "log" else human.ConfirmationRefused
            raise cls("decision refused: " + "; ".join(probs[:4]))
        conf = ev["confirmation"]
        if conf["mode"] != self.cfg.human_mode:
            raise human.ConfirmationRefused("decision refused: confirmation mode differs from the configured mode")
        if conf["mode"] == "terminal" and not human.consume_issued(conf):
            raise human.ConfirmationRefused(
                "decision refused: a terminal confirmation must be produced by an interactive terminal in this process")
        if conf["mode"] == "log":
            before = catalog.fold(existing).problems        # judged without the new event: a same-second event that
            for other in existing:                          # sorts earlier must not turn the first use into "reused"
                oc = other.get("confirmation")
                if other["event_id"] in before:             # an event that is itself invalid takes no row away from a person
                    continue
                if isinstance(oc, dict) and oc.get("mode") == "log" and (oc.get("quote"), oc.get("quote_at")) == (conf["quote"], conf["quote_at"]):
                    raise human.QuoteRefused("decision refused: this quote and timestamp already confirm another decision")
            text = human.read_log_file(self.cfg.log_file)
            ok, reason = human.verify_log_confirmation(text, ev, conf)
            if not ok:
                raise human.QuoteRefused(f"decision refused: {reason}")

    def prepare(self, kind: str, fields: Mapping[str, Any]) -> dict:
        """Build, schema-check and lint an event without writing anything."""
        fields = dict(fields)
        c = fields.get("confirmation")
        if isinstance(c, Mapping) and c.get("mode") == "terminal" and "quote" not in c and isinstance(c.get("typed"), str):
            fields["confirmation"] = {**c, "quote": human.english_statement({"event": kind, **fields}, c["typed"])}
        ev = self.build_event(kind, fields)
        errs = validate_event(ev)
        if errs:
            raise UsageError("event does not match the schema: " + "; ".join(errs[:4]))
        if len(canonical_line(ev)) > LINE_MAX:
            raise UsageError("event line is longer than 64 KiB")
        conf = ev.get("confirmation")
        if isinstance(conf, Mapping):
            cerrs = human.validate_confirmation(conf)       # before lint: say plainly what is wrong (e.g. a non-ASCII quote)
            if cerrs:
                raise human.ConfirmationRefused("confirmation refused: " + "; ".join(cerrs[:3]))
        require_clean(self.rules.check_json(ev, "catalog line", virtual_path=f"{self.rules.archive_root}/catalog/x.jsonl"))
        return ev

    def _validate(self, ev: dict) -> None:
        """Schema, event_id, size, confirmation structure, lint and ASCII of one prepared event; nothing is written."""
        if not WriterLock.is_held(self.cfg.archive_dir / ".lock"):
            raise ArchiveError("the archive writer lock is not held; wrap writes in `with archive.lock():`")
        schema_errs = validate_event(ev)
        if schema_errs:
            raise UsageError("event does not match the schema: " + "; ".join(schema_errs[:4]))
        if event_id(ev) != ev["event_id"]:
            raise UsageError("event_id does not match the canonical event")
        line = canonical_line(ev)
        if len(line) > LINE_MAX:
            raise UsageError("event line is longer than 64 KiB")
        conf = ev.get("confirmation")
        if isinstance(conf, Mapping):
            conf_errs = human.validate_confirmation(conf)
            if conf_errs:
                raise human.ConfirmationRefused("confirmation refused: " + "; ".join(conf_errs[:3]))
        violations = self.rules.check_json(ev, "catalog line", virtual_path=f"{self.rules.archive_root}/catalog/x.jsonl")
        require_clean(violations)
        if any(not s.isascii() for _p, s, _k in iter_strings(ev)):
            raise LintFailure([("non-ASCII text", "catalog line")])

    def _write_part(self, part: Path, old: bytes, lines: bytes) -> None:
        part.parent.mkdir(parents=True, exist_ok=True)
        tmp = part.parent / f".{part.name}.{secrets.token_hex(4)}.partial"
        with open(tmp, "wb") as f:
            f.write(old + lines)          # old bytes are copied, never re-serialised
            f.flush()
            os.fsync(f.fileno())
        crash_point("before_replace")
        replace_with_retry(tmp, part)
        crash_point("after_replace")

    def commit(self, ev: dict) -> dict:
        """Append a prepared event, validating schema, event_id, lint and ASCII as a last guard.

        The caller must hold the writer lock (checked). Nothing is written on any failure.
        """
        self._validate(ev)
        line = canonical_line(ev)
        kind = ev["event"]
        part = self.part_path(ev["created_utc"])
        old = part.read_bytes() if part.exists() else b""
        for n, raw in enumerate(catalog.split_lines(old), 1):
            if catalog.parse_line(raw)[0] is None:
                raise GateFailure(f"catalog part {part.name} has a malformed line {n}; nothing was written")
        if kind in human.DECISION_EVENTS or kind == "retract":
            self.check_decision(ev, catalog.load_strict(self.cfg.catalog_dir))
        self._write_part(part, old, line)
        return ev

    def commit_many(self, evs: list[dict]) -> list[dict]:
        """Append several prepared events in ONE file replace, so a crash leaves all of them or none. Each event is
        validated and every decision is checked against the archive plus the events before it. Events that fall into
        different monthly parts (a month boundary inside one call) are written one by one, in order."""
        if len(evs) == 1:
            return [self.commit(evs[0])]
        parts = {self.part_path(e["created_utc"]) for e in evs}
        if len(parts) != 1:
            return [self.commit(e) for e in evs]
        for e in evs:
            self._validate(e)
        part = next(iter(parts))
        old = part.read_bytes() if part.exists() else b""
        for n, raw in enumerate(catalog.split_lines(old), 1):
            if catalog.parse_line(raw)[0] is None:
                raise GateFailure(f"catalog part {part.name} has a malformed line {n}; nothing was written")
        existing = catalog.load_strict(self.cfg.catalog_dir)
        for e in evs:
            if e["event"] in human.DECISION_EVENTS or e["event"] == "retract":
                self.check_decision(e, existing)
            existing = existing + [e]
        self._write_part(part, old, b"".join(canonical_line(e) for e in evs))
        return evs

    def append(self, kind: str, fields: Mapping[str, Any]) -> dict:
        return self.commit(self.prepare(kind, fields))

    def clean_partials(self) -> None:
        """Only ``*.partial`` files are removed, and only by a writer that holds the lock."""
        self.store.clean_partials()
        if self.cfg.catalog_dir.is_dir():
            for p in self.cfg.catalog_dir.glob("*.partial"):
                try:
                    p.unlink()
                except OSError:
                    pass
