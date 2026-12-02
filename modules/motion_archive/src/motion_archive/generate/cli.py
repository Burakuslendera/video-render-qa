"""``motion-archive generate``: run a sweep for a recorded human request, or replay one recorded combination."""
from __future__ import annotations

from pathlib import Path

from render_qa import gates as rq_gates

from ..errors import UsageError
from .sweep import SweepCoverageError
from .run import find_event, generate, load_slot_file, replay


def add_parser(sub) -> None:
    sp = sub.add_parser("generate")
    sp.add_argument("--choice", help="event id (or unique prefix of 8+ characters) of the recorded request")
    sp.add_argument("--sweep-size", type=int)
    sp.add_argument("--generator")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--diversity", choices=("farthest", "kmedoids"))
    sp.add_argument("--slot-file", help="JSON with context, base and hints for the generator")
    sp.add_argument("--replay", metavar="SWEEP_SHA", help="run one recorded combination again")
    sp.add_argument("--index", type=int)
    sp.add_argument("--json", help="write the AR35-AR37 gate-result/1 document here")


def cmd_generate(args, out, open_archive) -> int:
    arc = open_archive(args)
    if args.replay:
        if args.index is None or not args.slot_file:
            raise UsageError("--replay needs --index and --slot-file (the slot the recipe was made from)")
        video, slot_name = _video_slot_of(arc, args.replay)
        slot = load_slot_file(Path(args.slot_file), {"video": video, "slot": slot_name})
        r = replay(arc, args.replay, args.index, slot=slot, generator=args.generator)
        out.say(r.message)
        return 0
    if not args.choice:
        raise UsageError("generate needs --choice EVENT_ID (a recorded human request)")
    fold = arc.fold()
    ev = find_event(fold, args.choice)
    slot = None
    if args.slot_file and ev is not None and ev["event"] == "choice":
        slot = load_slot_file(Path(args.slot_file), ev)
    try:
        res = generate(arc, args.choice, generator=args.generator, sweep_size=args.sweep_size, seed=args.seed,
                       slot=slot, diversity=args.diversity)
    except SweepCoverageError as e:                     # AR35 FAIL is a result too: write it, then exit 4
        if args.json and getattr(e, "gate_doc", None) is not None:
            rq_gates.write(args.json, e.gate_doc)
        raise
    if res.sweep is None:                               # an earlier sweep of this request was finished, none started
        for note in res.notes:
            out.say(note)
        out.say("a person picks; nothing was selected")
        return 0 if res.shown else 1
    if args.json:
        rq_gates.write(args.json, res.sweep.gate_doc)
    s = res.sweep
    out.say(f"sweep {res.sweep_sha256[:12]}: {len(s.rows)} combinations, {s.batches} batch call(s), "
            f"{s.passed} passed the gates")
    for rank, ri in enumerate(s.shortlist, 1):
        out.say(f"{rank}\t{res.shown[rank - 1]}")
    out.say(s.message)
    if s.shortfall:
        out.say(f"ask the person first: {s.shortfall} fewer than requested; nothing was filled in")
    out.say("a person picks; nothing was selected")
    return 0 if res.shown else 1


def _video_slot_of(arc, sweep_sha: str) -> tuple:
    for g in arc.fold().effective_events("generate"):
        if g["sweep_sha256"] == sweep_sha:
            return g["video"], g["slot"]
    raise UsageError("no generate event records this sweep")
