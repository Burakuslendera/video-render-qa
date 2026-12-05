"""The human-choice workflow (A6): ``candidates``, the choice point (``select`` / ``choose``) and ``suitability``.

Rules that this module never bends:

* Nothing here picks a motion. ``select`` and ``choose`` write a decision event only with a valid human
  confirmation (``human.py``): a real terminal on which the person types the answer, or a quote that is found
  verbatim in the decisions file the person configured. A call without either raises ``ConfirmationRefused``
  (exit 2) before anything is written. There is no flag, setting or environment variable that skips this.
* Ranking only orders the list. It never removes a candidate (except one this video and slot already rejected,
  unless ``include_rejected``) and never adds one: too few candidates are reported, never padded.
* Everything is append-only; a rejection or an "unsuitable" note hides nothing for good.
* There is no signing and no key handling.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from . import catalog, human
from .archive import Archive
from .errors import GateFailure, UsageError
from .ids import HEX64_RE

RANKING_RULE = "ar-rank/1: suitable-here, not-unsuitable-here, fewer-fail, more-prior-use, duration-fit, id"
CONTEXT_KEYS = ("sport", "scene", "camera", "setting", "style")
REASONS = ("context_mismatch", "camera", "player", "setting", "quality", "other")
NOTE_MAX = 200
_ASCII_RE = re.compile(r"[ -~]*")
CHOICE_POINT = "owner decides: run 'motion-archive select ...' or 'motion-archive choose ...'"


def max_per_round(arc: Archive) -> int:
    return int(arc.cfg.section("workflow").get("max_per_round", 5))


def min_candidates(arc: Archive) -> int:
    return int(arc.cfg.section("workflow").get("min_candidates", 3))


def check_text(value: str, what: str) -> str:
    """Notes and reasons are English printable ASCII, at most 200 characters (lint also runs at the writer)."""
    if not isinstance(value, str) or len(value) > NOTE_MAX or not _ASCII_RE.fullmatch(value):
        raise UsageError(f"{what} must be English printable ASCII of at most {NOTE_MAX} characters")
    return value


# ---------------------------------------------------------------- candidates

@dataclass
class Row:
    number: int
    id: str
    alias: str
    duration: str                     # "2.4s" or "-"
    gates: str                        # "P5 W1 F0"
    fails: int
    prior_videos: list
    suitable_here: bool
    unsuitable_here: bool
    unsuitable_elsewhere: int
    rejected_here: bool
    deferred: bool
    kind: str = "motion"

    def line(self) -> str:
        used = f"used: {len(self.prior_videos)} video" + ("" if len(self.prior_videos) == 1 else "s")
        here = "yes" if self.unsuitable_here else "no"
        flag = " (rejected here before)" if self.rejected_here else ""
        return "\t".join([str(self.number), self.id, self.alias, f"dur {self.duration}", f"gates {self.gates}", used,
                          f"unsuitable here: {here} / elsewhere: {self.unsuitable_elsewhere}" + flag])


@dataclass
class CandidateList:
    video: str
    slot: str
    context: dict
    rows: list
    event: dict | None
    excluded_rejected: list = field(default_factory=list)

    @property
    def ids(self) -> list:
        return [r.id for r in self.rows]


def parse_context(arc: Archive, pairs: Sequence[str] | None) -> dict:
    ctx: dict = {}
    for kv in pairs or []:
        k, sep, v = kv.partition("=")
        if not sep or k not in CONTEXT_KEYS:
            raise UsageError("--context must be key=value with a key of: " + ", ".join(CONTEXT_KEYS))
        if v not in arc.cfg.context_vocab(k):
            raise UsageError(f"the context value for {k} is not in the configured vocabulary")
        ctx[k] = v
    return ctx


def _duration(st: catalog.EntryState) -> str:
    l1 = st.latest["entry"]["layers"].get("L1")
    if not l1:
        return "-"
    ticks = int(l1["tick_count"])
    tenths = (ticks * 10 + 300) // 600                      # integer arithmetic, rate 600 Hz, rounded to 0.1 s
    return f"{tenths // 10}.{tenths % 10}s"


def _gate_counts(st: catalog.EntryState) -> tuple[str, int]:
    c = {"PASS": 0, "WARN": 0, "FAIL": 0, "NOTM": 0}
    for g in st.gates.values():
        v = g.get("verdict", g.get("status"))
        if v in c:
            c[v] += 1
    txt = f"P{c['PASS']} W{c['WARN']} F{c['FAIL']}" + (f" N{c['NOTM']}" if c["NOTM"] else "")
    return txt, c["FAIL"] + c["NOTM"]


def rejected_ids(f: catalog.Fold, video: str, slot: str) -> set:
    """Ids rejected by the newest effective ``select`` of this video and slot. A retracted or unconfirmed select
    is not effective, so its rejections do not count."""
    sels = [e for e in f.effective_events("select") if (e["video"], e["slot"]) == (video, slot)]
    if not sels:
        return set()
    newest = sels[-1]
    return {r["id"] for r in newest["rejected"]}


def _suit_state(st: catalog.EntryState, video: str, slot: str) -> tuple[str | None, int]:
    here = [e for e in st.suitability if (e["context"].get("video"), e["context"].get("slot")) == (video, slot)]
    here.sort(key=catalog.sort_key)
    elsewhere = sum(1 for e in st.suitability if e["verdict"] == "unsuitable"
                    and (e["context"].get("video"), e["context"].get("slot")) != (video, slot))
    return (here[-1]["verdict"] if here else None), elsewhere


def list_candidates(arc: Archive, video: str, slot: str, context: dict, *, limit: int | None = None,
                    include_rejected: bool = False, duration_s: str | None = None, record: bool = True,
                    lock_wait: float = 60.0) -> CandidateList:
    """Narrow by context, rank and list; write one ``candidates`` event (it records, it binds nothing).

    Never pads: the list holds only archived motions that match. ``limit`` above ``max_per_round`` is a usage error."""
    top = max_per_round(arc)
    n = top if limit is None else limit
    if not isinstance(n, int) or n < 1 or n > top:
        raise UsageError(f"--limit must be between 1 and {top} ([workflow] max_per_round)")
    f = arc.fold()
    rej = rejected_ids(f, video, slot)
    want_s = None
    if duration_s is not None:
        try:
            want_s = int(round(float(duration_s) * 600))
        except ValueError:
            raise UsageError("--duration must be a number of seconds") from None
    pool = []
    excluded = []
    for st in sorted(f.entries.values(), key=lambda s: s.id):
        if st.kind not in ("motion", "reference") or st.status != "active" or not st.observations:
            continue
        if not st.latest["entry"]["layers"].get("L1"):
            continue
        if any(st.context.get(k) != v for k, v in context.items()):
            continue
        if st.id in rej and not include_rejected:
            excluded.append(st.id)
            continue
        verdict, elsewhere = _suit_state(st, video, slot)
        gtxt, fails = _gate_counts(st)
        prior = sorted({f.events[e]["video"] for e in st.selected_in if e in f.effective})
        ticks = int(st.latest["entry"]["layers"]["L1"]["tick_count"])
        fit = abs(ticks - want_s) if want_s is not None else 0
        alias = sorted(st.aliases)[0] if st.aliases else "-"
        row = Row(0, st.id, alias, _duration(st), gtxt, fails, prior, verdict == "suitable", verdict == "unsuitable",
                  elsewhere, st.id in rej, st.latest["entry"]["objects"] == "deferred", st.kind)
        key = (0 if verdict == "suitable" else (2 if verdict == "unsuitable" else 1), fails, -len(prior), fit, st.id)
        pool.append((key, row))
    pool.sort(key=lambda kr: kr[0])
    rows = [r for _k, r in pool[:n]]
    for i, r in enumerate(rows, 1):
        r.number = i
    ev = None
    if record:
        with arc.lock(lock_wait):
            arc.clean_partials()
            ev = arc.append("candidates", {"video": video, "slot": slot, "context": dict(context),
                                           "listed": [r.id for r in rows], "ranking_rule": RANKING_RULE})
    return CandidateList(video, slot, dict(context), rows, ev, excluded)


# ---------------------------------------------------------------- helpers over the fold

def newest(events: list[dict]) -> dict | None:
    return sorted(events, key=catalog.sort_key)[-1] if events else None


def effective_for(f: catalog.Fold, kind: str, video: str, slot: str) -> list[dict]:
    return [e for e in f.effective_events(kind) if (e["video"], e["slot"]) == (video, slot)]


def find_by_prefix(f: catalog.Fold, ref: str, kind: str) -> dict:
    if HEX64_RE.fullmatch(ref):
        ev = f.events.get(ref)
    else:
        hits = [e for i, e in f.events.items() if len(ref) >= 8 and i.startswith(ref)]
        if len(hits) > 1:
            raise UsageError("the event reference is ambiguous")
        ev = hits[0] if hits else None
    if ev is None or ev["event"] != kind:
        raise UsageError(f"the reference is not a {kind} event")
    return ev


def resolve_preview(f: catalog.Fold, video: str, slot: str, ref: str | None) -> dict:
    """The preview a decision rests on. ``select`` always needs one; an unknown or ineffective preview is a usage error."""
    if ref:
        ev = find_by_prefix(f, ref, "preview")
        if (ev["video"], ev["slot"]) != (video, slot):
            raise UsageError("the preview is for another video or slot")
        if ev["event_id"] not in f.effective:
            raise UsageError("the preview event is not effective")
        return ev
    ev = newest(effective_for(f, "preview", video, slot))
    if ev is None:
        raise UsageError("select needs a recorded preview of this video and slot; run 'motion-archive preview' first")
    return ev


def show_list(f: catalog.Fold, pv: dict, out) -> None:
    for i, cid in enumerate(pv["candidates"], 1):
        st = f.entries.get(cid)
        alias = sorted(st.aliases)[0] if st and st.aliases else "-"
        out.say(f"{i}\t{cid}\t{alias}")


# ---------------------------------------------------------------- decisions

def _confirmation(arc: Archive, kind_fields: dict, *, prompt_text: str, quote: str | None, quote_at: str | None,
                  stdin, stdout, preview_candidates: list | None = None, whole_line: bool = True,
                  row_hint: str | None = None) -> tuple[dict, str]:
    """Produce the confirmation of one decision in the configured mode. Returns ``(confirmation, typed_or_quote)``.

    Terminal mode: the person types the answer on a real terminal (``human.prompt_terminal`` refuses anything else).
    Log mode: the quote must be in the person's decisions file. Nothing is written by this function."""
    if arc.cfg.human_mode == "log":
        if not quote or not quote_at:
            raise human.ConfirmationRefused("log mode needs --quote and --quote-at: one whole row of the decisions file"
                                            + (f", '<date time> {row_hint}'" if row_hint else ""))
        return human.log_confirmation(quote, quote_at, arc.cfg.log_file, whole_line=whole_line), quote
    conf = human.prompt_terminal(prompt_text, stdin=stdin, stdout=stdout)
    return conf, conf["typed"]


def _grid_name(pv: dict) -> str:
    return f"preview_{pv['grid_sha256'][:16]}.mp4"


def _require_verified(pv: dict) -> None:
    """A preview recorded without a verified cell order (AR34 NOTM) cannot be the basis of a select: exit 1."""
    if pv.get("order_verified") is not True:
        raise GateFailure("the preview was recorded without a verified cell order (AR34 NOTM: the images were too alike "
                          "and the drawn numbers were not verified); make a preview with a verified order before selecting")


def _require_grid_matches(arc: Archive, pv: dict) -> None:
    """Nothing is asked and nothing is written when the grid the person watched does not match the preview event:
    the cell order, the drawn numbers and the motion id drawn in each cell are measured on the local grid (exit 1)."""
    from . import preview as _preview
    status, why = _preview.grid_status_for_choice(arc, pv["event_id"])
    if status == "FAIL":
        raise GateFailure("the grid of this preview does not match its event (AR34 FAIL: " + why + "); "
                          "nothing was written. Make a new preview")
    if status == "NOTM":
        raise GateFailure("the grid of this preview cannot be measured here (AR34 NOTM: " + why + "); nothing was "
                          "written. The grid is local only: select on the machine that holds it")


def _select_conflict(f: catalog.Fold, video: str, slot: str) -> None:
    cur = effective_for(f, "select", video, slot)
    if cur:
        raise UsageError(f"video {video}, slot {slot} already has an effective select ({cur[0]['event_id'][:8]}); "
                         "a second select is refused: retract the first one with 'motion-archive retract' (needs a "
                         "human confirmation) and select again")


def _pick_preview_terminal(f: catalog.Fold, video: str, slot: str, ref: str | None) -> dict:
    """The preview a terminal select rests on. With several effective previews the person must name one: the
    newest is not a safe default (two previews can share a second)."""
    if ref is None:
        eff = effective_for(f, "preview", video, slot)
        if len(eff) > 1:
            names = ", ".join(e["event_id"][:8] for e in sorted(eff, key=lambda e: (e["created_utc"], e["event_id"])))
            raise UsageError("several effective previews exist for this video and slot; name the one you watched "
                             f"with --preview (ids: {names})")
    return resolve_preview(f, video, slot, ref)


def _pick_preview_log(f: catalog.Fold, video: str, slot: str, ref: str | None, row: dict) -> dict:
    """The preview a decision row was written for: named by the row, or by --preview (which must agree)."""
    if ref:
        pv = resolve_preview(f, video, slot, ref)
        if not pv["event_id"].startswith(row["pv"]):
            raise human.QuoteRefused("the row was written for another preview than the one named by --preview")
        return pv
    hits = [e for e in effective_for(f, "preview", video, slot) if e["event_id"].startswith(row["pv"])]
    if len(hits) != 1:
        raise human.QuoteRefused("no effective preview of this video and slot matches the preview named in the row")
    return hits[0]


def _precheck_log_select(arc: Archive, ev: dict) -> None:
    """Refuse with exit 1 before anything is written when the quote does not confirm this select."""
    existing = catalog.load_strict(arc.cfg.catalog_dir)
    probs = catalog.fold(existing + [ev]).problems.get(ev["event_id"], [])
    if probs:
        raise human.QuoteRefused("the quote does not confirm this decision: " + "; ".join(probs[:3]))
    text = human.read_log_file(arc.cfg.log_file)
    ok, reason = human.verify_log_confirmation(text, ev, ev["confirmation"])
    if not ok:
        raise human.QuoteRefused(f"the quote does not confirm this decision: {reason}")


def record_select(arc: Archive, video: str, slot: str, *, preview_ref: str | None, number: int | None, why: str,
                  reject_reason: str, note: str | None, quote: str | None, quote_at: str | None, stdin, stdout,
                  out, lock_wait: float = 60.0) -> dict:
    """The choice point: the person picks one candidate of a recorded preview. Writes ``select`` and the
    ``suitability`` notes (one ``unsuitable`` per rejected candidate, one ``suitable`` with the reason for the choice)
    in ONE file replace.

    Terminal mode: the number is typed on a real terminal, after the preview id and the grid file are shown.
    Log mode: the number, the preview, the grid, the video and the slot are fields of one decisions-file row; the
    row is the only source of the number (``--number`` may only repeat it)."""
    why = check_text(why, "--why")
    if not why.strip():
        raise UsageError("--why is required: the reason for the choice is recorded")
    if reject_reason not in REASONS:
        raise UsageError("--reject-reason must be one of: " + ", ".join(REASONS))
    note = check_text(note, "--note") if note else None
    f = arc.fold()
    _select_conflict(f, video, slot)
    if arc.cfg.human_mode == "terminal":
        import sys as _sys
        if not human._interactive(_sys.stdin if stdin is None else stdin,
                                  _sys.stdout if stdout is None else stdout):      # a non-interactive call is a usage refusal before any grid measuring
            raise human.ConfirmationRefused("terminal confirmation needs an interactive terminal (stdin and stdout)")
        pv = _pick_preview_terminal(f, video, slot, preview_ref)
        _require_verified(pv)
        _require_grid_matches(arc, pv)
        cands = list(pv["candidates"])
        n = len(cands)
        out.say(f"preview {pv['event_id'][:8]}  grid {_grid_name(pv)}  (sha256 {pv['grid_sha256'][:8]})")
        from . import preview as _preview
        out.say(f"checked copy of the grid: {_preview.pending_home(arc) / _grid_name(pv)} (watch this one; a copy made with --out is not measured)")
        show_list(f, pv, out)
        _c, typed = _confirmation(arc, {}, prompt_text=(f"Type the number of the candidate to use in preview "
                                                        f"{pv['event_id'][:8]} (grid {_grid_name(pv)}) (1-{n}): "),
                                  quote=None, quote_at=None, stdin=stdin, stdout=stdout)
        conf = _c
        t = human.normalize_typed(typed)
        if not re.fullmatch(r"[0-9]{1,3}", t) or not 1 <= int(t) <= n:
            raise UsageError(f"the typed text is not a candidate number between 1 and {n}")
        picked = int(t)
        if number is not None and number != picked:
            raise UsageError("the typed number differs from --number; nothing was written")
    else:
        if not quote or not quote_at:
            raise human.ConfirmationRefused("log mode needs --quote and --quote-at (the whole decision row of the decisions file)")
        row = human.parse_select_row(quote)
        if row is None:
            raise human.QuoteRefused("the quote is not a decision row: '<date time> select N motion <12 hex> preview <12 hex> grid <12 hex> "
                                     "video V slot S' (the number is read from the row, never from free text)")
        pv = _pick_preview_log(f, video, slot, preview_ref, row)
        _require_verified(pv)
        _require_grid_matches(arc, pv)
        cands = list(pv["candidates"])
        n = len(cands)
        picked = row["n"]
        if number is not None and number != picked:
            raise human.QuoteRefused("--number differs from the number written in the decision row; nothing was written")
        if not 1 <= picked <= n:
            raise human.QuoteRefused(f"the row names candidate {picked} but the preview shows {n}")
        conf, _q = _confirmation(arc, {}, prompt_text="", quote=quote, quote_at=quote_at, stdin=stdin, stdout=stdout,
                                 whole_line=True)
    chosen = cands[picked - 1]
    rejected = [{"id": c, "reason": reject_reason, **({"note": note} if note else {})} for c in cands if c != chosen]
    with arc.lock(lock_wait):
        arc.clean_partials()
        sel_ev = arc.prepare("select", {"video": video, "slot": slot, "preview": pv["event_id"], "chosen": chosen,
                                        "rejected": rejected, "confirmation": dict(conf)})
        if conf["mode"] == "log":
            _precheck_log_select(arc, sel_ev)
        ctx = {"video": video, "slot": slot}
        note_evs = [arc.prepare("suitability", {"target": chosen, "context": ctx, "verdict": "suitable", "reason": "other",
                                                "note": why})]
        for r in rejected:
            fields = {"target": r["id"], "context": ctx, "verdict": "unsuitable", "reason": r["reason"]}
            if "note" in r:
                fields["note"] = r["note"]
            note_evs.append(arc.prepare("suitability", fields))
        arc.commit_many([sel_ev] + note_evs)
    return {"select": sel_ev, "number": picked, "total": n, "suitability": [e["event_id"] for e in note_evs]}


def record_choice(arc: Archive, video: str, slot: str, answer: str, n: int | None, *, basis_ref: str | None,
                  quote: str | None, quote_at: str | None, stdin, stdout, out, lock_wait: float = 60.0) -> dict:
    """``choose generate N`` / ``choose stop``. The basis is a recorded preview, or an empty ``candidates`` listing
    (an archive with nothing to show can still ask for candidates to be generated)."""
    if answer not in ("generate", "stop"):
        raise UsageError("the answer must be generate or stop")
    top = max_per_round(arc)
    if answer == "generate":
        if n is None or not 1 <= n <= top:
            raise UsageError(f"generate needs a count between 1 and {top} ([workflow] max_per_round)")
    else:
        if n not in (None, 0):
            raise UsageError("stop takes no count")
        n = 0
    f = arc.fold()
    if basis_ref:
        base = f.events.get(basis_ref) or next((e for i, e in f.events.items() if len(basis_ref) >= 8 and i.startswith(basis_ref)), None)
        if base is None or base["event"] not in ("preview", "candidates"):
            raise UsageError("--basis must name a preview or an empty candidates event")
    else:
        base = newest(effective_for(f, "preview", video, slot))
        if base is None:
            empties = [e for e in effective_for(f, "candidates", video, slot) if e["listed"] == []]
            base = newest(empties)
        if base is None:
            raise UsageError("there is no recorded preview or empty candidates listing for this video and slot")
    if (base["video"], base["slot"]) != (video, slot):
        raise UsageError("the basis is for another video or slot")
    if base["event"] == "candidates" and base["listed"] != []:
        raise UsageError("a candidates listing that is not empty cannot be a basis; preview it first")
    if base["event_id"] not in f.effective:
        raise UsageError("the basis event is not effective")
    expected = "0" if answer == "stop" else str(n)
    text = (f"Type {expected} to confirm: answer {answer}" + (f" {n} new candidate(s)" if answer == "generate" else "")
            + f" for video {video}, slot {slot}: ")
    conf, _t = _confirmation(arc, {}, prompt_text=text, quote=quote, quote_at=quote_at, stdin=stdin, stdout=stdout,
                             row_hint=human.choose_row_template(answer, n, video, slot, base["event_id"]))
    if conf["mode"] == "log":
        human.precheck_row({"event": "choice", "video": video, "slot": slot, "answer": answer, "n": n,
                            "basis": {"kind": base["event"], "event_id": base["event_id"]}}, conf, base)
    with arc.lock(lock_wait):
        arc.clean_partials()
        ev = arc.append("choice", {"video": video, "slot": slot,
                                   "basis": {"kind": base["event"], "event_id": base["event_id"]},
                                   "answer": answer, "n": n, "confirmation": dict(conf)})
    return ev


def record_suitability(arc: Archive, ref: str, video: str, slot: str, verdict: str, reason: str, note: str | None,
                       context: dict, *, lock_wait: float = 60.0) -> dict:
    """A note that one motion does or does not fit a video and slot. It decides nothing and deletes nothing."""
    if verdict not in ("suitable", "unsuitable"):
        raise UsageError("the verdict must be suitable or unsuitable")
    if reason not in REASONS:
        raise UsageError("the reason must be one of: " + ", ".join(REASONS))
    f = arc.fold()
    try:
        st = f.resolve(ref)
    except catalog.AmbiguousRef:
        raise UsageError("the reference matches several entries; use an id") from None
    if st is None:
        raise GateFailure("no such entry")
    fields: dict[str, Any] = {"target": st.id, "context": {"video": video, "slot": slot, **context},
                              "verdict": verdict, "reason": reason}
    if note:
        fields["note"] = check_text(note, "--note")
    with arc.lock(lock_wait):
        arc.clean_partials()
        return arc.append("suitability", fields)
