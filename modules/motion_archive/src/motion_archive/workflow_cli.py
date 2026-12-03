"""Command line of the human-choice workflow: ``slot``, ``candidates``, ``preview``, ``select``, ``choose``,
``suitability``. There is no ``--auto`` / ``--yes`` or any other way to let code decide: the decision commands
refuse unless a person confirms (terminal mode: types the answer on a real terminal; log mode: a quote that is in
the decisions file). Unknown flags are usage errors (exit 2)."""
from __future__ import annotations

import json
from pathlib import Path

from render_qa import gates as rq_gates

from . import exportcmd, human, preview as pv, workflow as wf
from .errors import EXIT_FAIL, EXIT_OK


def _decision_opts(sp):
    sp.add_argument("--quote", help="log mode: the person's words in English, found verbatim in the decisions file "
                                    "(every decision needs the WHOLE decision row: '<date time> select|choose|retract|approve ...', see the "
                                    "output of 'preview' and the refusal message of the command)")
    sp.add_argument("--quote-at", help="log mode: the timestamp written next to the quote in the decisions file "
                                       "(the date and time at the start of the row)")


def _preview_opts(sp):
    sp.add_argument("--camera", help="camera profile from [preview.cameras] (default: [preview] default_camera)")
    sp.add_argument("--out", help="folder for the grid video (default: <archive>/.pending/previews, git-ignored)")
    sp.add_argument("--show-failed", action="store_true", help="show candidates whose export gates failed, marked red")
    sp.add_argument("--lock", metavar="DIR", help="GPU lock folder (opt-in; else RENDER_QA_GPU_LOCK or paths.gpu_lock)")
    sp.add_argument("--lock-max-wait", type=float, default=exportcmd.DEFAULT_LOCK_MAX_WAIT_S)
    sp.add_argument("--blender-exe")
    sp.add_argument("--mjbx-bin")
    sp.add_argument("--timeout", type=float, default=900.0)
    sp.add_argument("--json", help="write the gate-result/1 document here")


def add_parsers(sub, lockopt) -> None:
    sp = sub.add_parser("candidates", help="list ranked candidates for a slot; selects nothing")
    lockopt(sp)
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("--context", action="append")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--include-rejected", action="store_true")
    sp.add_argument("--duration", help="wanted length in seconds (orders by fit; never filters)")
    sp = sub.add_parser("preview", help="one numbered same-camera grid video of 1 to 5 candidates")
    lockopt(sp)
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("--ids", nargs="+", help="entry ids or aliases (default: the last candidates listing)")
    sp.add_argument("--from-generate", action="store_true", help="the candidates shown by the last generate event")
    sp.add_argument("--recheck", metavar="EVENT", help="re-measure AR34 of an existing preview event (no render)")
    _preview_opts(sp)
    sp = sub.add_parser("slot", help="candidates, then preview, then stop at the choice point")
    lockopt(sp)
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("--context", action="append")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--duration")
    _preview_opts(sp)
    sp = sub.add_parser("select", help="the person picks one candidate of a recorded preview (needs a human confirmation)")
    lockopt(sp)
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("--preview", help="preview event id (terminal mode: required when several previews are effective; "
                                         "log mode: the row names it)")
    sp.add_argument("--number", type=int, help="optional check: must equal the number typed (terminal mode) or written in the decision row (log mode)")
    sp.add_argument("--why", required=True, help="the reason for the choice (English, up to 200 characters)")
    sp.add_argument("--reject-reason", default="other", help="reason recorded for every other candidate")
    sp.add_argument("--note", help="note recorded for every other candidate")
    _decision_opts(sp)
    sp = sub.add_parser("choose", help="the person asks for new candidates or stops (needs a human confirmation)")
    lockopt(sp)
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("answer", choices=["generate", "stop"])
    sp.add_argument("n", nargs="?", type=int)
    sp.add_argument("--basis", help="preview or empty candidates event id (default: newest)")
    _decision_opts(sp)
    sp = sub.add_parser("suitability", help="note that a motion does or does not fit a video and slot (deletes nothing)")
    lockopt(sp)
    sp.add_argument("target")
    sp.add_argument("video")
    sp.add_argument("slot")
    sp.add_argument("--verdict", required=True, choices=["suitable", "unsuitable"])
    sp.add_argument("--reason", required=True)
    sp.add_argument("--note")
    sp.add_argument("--context", action="append")


def _print_candidates(res: wf.CandidateList, out) -> None:
    out.say("number\tid\talias\tduration\tgates\tprior use\tsuitability")
    for r in res.rows:
        out.say(r.line())
    if res.excluded_rejected:
        out.say(f"hidden: {len(res.excluded_rejected)} candidate(s) rejected for this video and slot (--include-rejected shows them)")


def cmd_candidates(args, out, open_archive) -> int:
    arc = open_archive(args)
    ctx = wf.parse_context(arc, args.context)
    res = wf.list_candidates(arc, args.video, args.slot, ctx, limit=args.limit, include_rejected=args.include_rejected,
                             duration_s=args.duration, lock_wait=args.lock_wait)
    if not res.rows:
        out.say("none found")
        out.say(f"candidates event {res.event['event_id'][:12]}")
        out.say("the person decides: 'motion-archive choose VIDEO SLOT generate N --basis " + res.event["event_id"]
                + "' or 'motion-archive choose VIDEO SLOT stop'")
        return EXIT_FAIL
    _print_candidates(res, out)
    out.say(wf.CHOICE_POINT)
    return EXIT_OK


def _run_preview(args, arc, out, refs, from_generate) -> int:
    res = pv.run_preview(arc, args.video, args.slot, refs=refs, from_generate=from_generate, camera=args.camera,
                         out_dir=args.out, show_failed=args.show_failed, lock=args.lock,
                         lock_max_wait=args.lock_max_wait, blender=args.blender_exe, mjbx_bin=args.mjbx_bin,
                         timeout=args.timeout, lock_wait=args.lock_wait)
    if args.json:
        rq_gates.write(args.json, res.doc)
    for g in res.doc["gates"]:
        out.say(f"{g['id']} {g['status']:5} {g['name']}" + ("" if g.get("value") is None else f"  [{g['value']}]"))
    for c in res.cells:
        out.say(f"cell {c.number}\t{c.id}\t{c.status}")
    for c in res.dropped:
        out.say(f"not shown\t{c.id}\t{c.status}\t{c.reason}")
    for n in res.notes:
        out.say(n)
    if res.dropped and res.cells:
        out.say(f"ask the person first: {len(res.dropped)} candidate(s) could not be shown; nothing was filled in")
    if res.grid is not None:
        out.say(f"grid {res.grid.name}  lock {res.lock_mode}  blender runs {res.blender_runs}  ffmpeg builds {res.ffmpeg_builds}")
    if res.event is not None:
        out.say(f"preview event {res.event['event_id'][:12]}")
        out.say("decisions-file mode: after watching the grid, the person writes ONE line like this (date and time first), "
                "then runs 'motion-archive select' with that whole line as --quote:")
        for k, c in enumerate(res.cells, 1):
            out.say("  <YYYY-MM-DD HH:MM> " + human.select_row_template(k, res.event["event_id"], res.event["grid_sha256"],
                                                                      res.event["video"], res.event["slot"], c.id))
        out.say("the 12 hex characters after 'motion' are the id drawn in the top right corner of the cell: copy what you see there")
    return res.exit_code


def cmd_preview(args, out, open_archive) -> int:
    arc = open_archive(args)
    if args.recheck:
        g = pv.recheck(arc, args.recheck)
        doc = rq_gates.make_result(pv.TOOL, "1", [g], {})
        if args.json:
            rq_gates.write(args.json, doc)
        out.say(f"{g['id']} {g['status']:5} {g['name']}")
        return rq_gates.exit_code(doc)
    return _run_preview(args, arc, out, args.ids, args.from_generate)


def cmd_slot(args, out, open_archive) -> int:
    arc = open_archive(args)
    ctx = wf.parse_context(arc, args.context)
    res = wf.list_candidates(arc, args.video, args.slot, ctx, limit=args.limit, duration_s=args.duration,
                             lock_wait=args.lock_wait)
    if not res.rows:
        out.say("none found")
        out.say(f"candidates event {res.event['event_id']}")
        out.say("owner decides: run 'motion-archive choose " + f"{args.video} {args.slot} generate N --basis {res.event['event_id']}"
                + "' or 'motion-archive choose " + f"{args.video} {args.slot} stop'")
        return EXIT_FAIL
    _print_candidates(res, out)
    code = _run_preview(args, arc, out, res.ids, False)
    low = wf.min_candidates(arc)
    if len(res.rows) < low:
        out.say(f"few candidates ({len(res.rows)} of {low}); you may generate more with 'motion-archive choose ... generate N'")
    out.say(wf.CHOICE_POINT)
    return code


def cmd_select(args, out, open_archive, stdin, stdout) -> int:
    arc = open_archive(args)
    r = wf.record_select(arc, args.video, args.slot, preview_ref=args.preview, number=args.number, why=args.why,
                         reject_reason=args.reject_reason, note=args.note, quote=args.quote, quote_at=args.quote_at,
                         stdin=stdin, stdout=stdout, out=out, lock_wait=args.lock_wait)
    sel = r["select"]
    out.say(f"selected candidate {r['number']} of {r['total']}: {sel['chosen']}  (mode {sel['confirmation']['mode']}, "
            f"select event {sel['event_id'][:12]}, {len(r['suitability'])} suitability note(s))")
    return EXIT_OK


def cmd_choose(args, out, open_archive, stdin, stdout) -> int:
    arc = open_archive(args)
    ev = wf.record_choice(arc, args.video, args.slot, args.answer, args.n, basis_ref=args.basis, quote=args.quote,
                          quote_at=args.quote_at, stdin=stdin, stdout=stdout, out=out, lock_wait=args.lock_wait)
    out.say(f"recorded answer {ev['answer']} (n={ev['n']}), mode {ev['confirmation']['mode']}, choice event {ev['event_id'][:12]}")
    if ev["answer"] == "generate":
        out.say(f"next: 'motion-archive generate --choice {ev['event_id']}'")
    return EXIT_OK


def cmd_suitability(args, out, open_archive) -> int:
    arc = open_archive(args)
    ctx = wf.parse_context(arc, args.context)
    ev = wf.record_suitability(arc, args.target, args.video, args.slot, args.verdict, args.reason, args.note, ctx,
                               lock_wait=args.lock_wait)
    out.say(f"{ev['verdict']} noted for {ev['target']} (event {ev['event_id'][:12]}); nothing was deleted")
    return EXIT_OK
