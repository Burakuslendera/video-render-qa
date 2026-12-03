"""Command line: ``motion-archive``. Exit codes are documented in the README.

The decision commands (``select``, ``choose``, ``retract`` of a decision, ``import-legacy approve``) write only with a
valid human confirmation (``human.py``). ``select`` and ``choose`` live in ``workflow_cli.py`` (A6); they have no
automatic mode and refuse a non-interactive call. Nothing here ever picks an archived motion on its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from render_qa import gates as rq_gates

from . import (__version__, catalog, config as cfgmod, decisions, delivery as dlv, human, importer, ops, repo,
               verify as verifymod)
from .adapters import resolve as resolve_adapter
from .addcmd import AddRequest, add_motion
from .archive import Archive
from .generate import cli as gen_cli
from . import workflow_cli as wf_cli
from .errors import (EXIT_FAIL, EXIT_INTERNAL, EXIT_INTERRUPT, EXIT_OK, EXIT_USAGE, ArchiveError, ConfigError,
                     GateFailure, UsageError)
from .lock import DEFAULT_WAIT_S

README_TEXT = """# Motion archive

Append-only, content-addressed archive managed by `motion-archive`.

- `catalog/YYYY-MM.jsonl`: one canonical event per line (plain git, `merge=union`).
- `objects/sha256/aa/bb/<sha256>.<ext>`: content-addressed objects (git-LFS).
- `.lock`, `.writer_id`, `.local.toml`: local state, never committed.

Nothing in this folder is ever deleted or edited in place; corrections are new lines (`retract`, `status`,
`annotate`). An archived motion is never selected automatically: a person confirms every choice.
"""
GITIGNORE_TEXT = ".lock\n.writer_id\n.local.toml\n.pending/\n*.partial\n"


class _Out:
    def __init__(self, stdout, stderr):
        self.o, self.e = stdout, stderr

    def say(self, text=""):
        self.o.write(text + "\n")

    def err(self, text):
        self.e.write(text + "\n")


def _open(args) -> Archive:
    path = cfgmod.discover(getattr(args, "archive", None))
    return Archive(cfgmod.load(path))


def _write_gate_doc(path: str | None, doc: dict, out: _Out) -> int:
    if path:
        rq_gates.write(path, doc)
    for g in doc["gates"]:
        out.say(f"{g['id']} {g['status']:5} {g['name']}" + ("" if g.get("value") is None else f"  [{g['value']}]"))
    return rq_gates.exit_code(doc)


def cmd_init(args, out: _Out) -> int:
    base = Path(args.archive).resolve() if args.archive else Path.cwd().resolve()
    base.mkdir(parents=True, exist_ok=True)
    cpath = base / cfgmod.CONFIG_NAME
    text = cfgmod.render_template(args.name, args.root)
    if cpath.exists():
        if cpath.read_text(encoding="utf-8") != text:
            raise UsageError("motion-archive.toml exists with a different configuration; refusing to overwrite")
    else:
        cpath.write_text(text, encoding="utf-8", newline="\n")
    cfg = cfgmod.load(cpath)
    cfg.catalog_dir.mkdir(parents=True, exist_ok=True)
    cfg.objects_dir.mkdir(parents=True, exist_ok=True)
    readme = cfg.archive_dir / "README.md"
    if not readme.exists():
        readme.write_text(README_TEXT, encoding="utf-8", newline="\n")
    gi = cfg.archive_dir / ".gitignore"
    if not gi.exists():
        gi.write_text(GITIGNORE_TEXT, encoding="ascii", newline="\n")
    ga = base / ".gitattributes"
    want = [f"{args.root}/objects/** filter=lfs diff=lfs merge=lfs -text",
            f"{args.root}/catalog/*.jsonl text eol=lf merge=union"]
    have = ga.read_text(encoding="utf-8").splitlines() if ga.exists() else []
    add = [ln for ln in want if ln not in have]
    if add:
        body = ("\n".join(have) + "\n" if have else "") + "\n".join(add) + "\n"
        ga.write_text(body, encoding="utf-8", newline="\n")
    out.say(f"initialised archive '{args.name}' in {args.root}/")
    from . import gitsetup
    top = repo.toplevel(base)
    if top is None:
        out.say("not inside a git work tree: run 'git init' and 'git lfs install --local --skip-repo', then init again")
        return EXIT_OK
    res = gitsetup.ensure_objects_not_ignored(cfg, top)
    if res["ignored_after"]:
        raise GateFailure("git still ignores archive objects (" + ", ".join(res["ignored_after"]) +
                          "); an ignore rule outside .gitignore wins. Objects would not be committed")
    if res["written"]:
        out.say("added the objects exception to .gitignore (measured with git check-ignore)")
    return EXIT_OK


def _add_request(args) -> AddRequest:
    return AddRequest(
        l1=Path(args.l1), model=Path(args.model), l0=Path(args.l0),
        rig=Path(args.rig) if args.rig else None, events=Path(args.events) if args.events else None,
        run_json=Path(args.run_json) if args.run_json else None,
        provenance=Path(args.provenance) if args.provenance else None,
        extract_parent=args.extract_parent, backend=args.backend, device=args.device, threads=args.threads,
        sources=args.source or [], gates=[Path(g) for g in args.gates or []], title=args.title,
        aliases=args.alias or [], tags=args.tag or [], group=args.group, parents=args.parent or [],
        default_fps=args.default_fps, deferred=args.deferred_objects, deferred_reason=args.deferred_reason)


def cmd_add(args, out: _Out) -> int:
    arc = _open(args)
    res = add_motion(arc, _add_request(args), lock_wait=args.lock_wait)
    out.say(("new" if res.new else "existing") + " " + res.entry_id)
    return EXIT_OK


def cmd_annotate(args, out: _Out) -> int:
    ev = ops.annotate(_open(args), args.target, aliases=args.alias or [], tags=args.tag or [],
                      parents=args.parent or [], lock_wait=args.lock_wait)
    out.say("annotated " + ev["target"])
    return EXIT_OK


def cmd_status(args, out: _Out) -> int:
    ev = ops.set_status(_open(args), args.target, args.set, args.reason, lock_wait=args.lock_wait)
    out.say(f"{ev['status']} {ev['target']}")
    return EXIT_OK


def cmd_retract(args, out: _Out, stdin, stdout) -> int:
    arc = _open(args)
    conf = None
    target = ops.decision_target(arc, args.event)
    if target is not None:
        want = human.expected_typed({"event": "retract"}, target_event_id=target)
        if arc.cfg.human_mode == "log":
            if not args.quote or not args.quote_at:
                root = catalog.decision_root(arc.fold().events, target)
                raise human.ConfirmationRefused("log mode needs --quote and --quote-at: one whole row of the decisions file, "
                                                "'<date time> " + human.retract_row_template(target, root) + "'")
            conf = human.log_confirmation(args.quote, args.quote_at, arc.cfg.log_file)
            human.precheck_row({"event": "retract", "target_event": target}, conf, arc.fold().events.get(target),
                               catalog.decision_root(arc.fold().events, target))
        else:
            conf = human.prompt_terminal(
                f"This retracts a recorded human decision. Type the first 8 characters of the event id ({want}) to confirm: ",
                stdin=stdin, stdout=stdout)
    ev = ops.retract(arc, args.event, args.reason, confirmation=conf, lock_wait=args.lock_wait)
    out.say("retracted " + ev["target_event"])
    return EXIT_OK


def _row(arc: Archive, st) -> list[str]:
    v = ops.entry_view(arc, st)
    row = [v["id"], v["kind"], v["status"], v["quality"], v["group"], ",".join(v["aliases"]) or "-", v["title"]]
    if v["objects"] == "deferred":
        row.append("deferred")          # the objects were not uploaded: this entry is not backed up
    return row


def cmd_ls(args, out: _Out) -> int:
    arc = _open(args)
    f = arc.fold()
    rows = []
    for st in sorted(f.entries.values(), key=lambda s: s.id):
        if args.kind and st.kind != args.kind:
            continue
        if args.status and st.status != args.status:
            continue
        if args.tag and args.tag not in st.tags:
            continue
        rows.append(_row(arc, st))
    for r in rows:
        out.say("\t".join(r))
    return EXIT_OK if rows else EXIT_FAIL


def cmd_search(args, out: _Out) -> int:
    arc = _open(args)
    f = arc.fold()
    ctx = {}
    for kv in args.context or []:
        k, sep, v = kv.partition("=")
        if not sep:
            raise UsageError("--context must be key=value")
        ctx[k] = v
    terms = [t.lower() for t in args.terms]
    rows = []
    for st in sorted(f.entries.values(), key=lambda s: s.id):
        hay = " ".join([st.id, st.latest["entry"]["title"], *st.aliases, *st.tags]).lower()
        if all(t in hay for t in terms) and all(st.context.get(k) == v for k, v in ctx.items()):
            rows.append(_row(arc, st))
    for r in rows:
        out.say("\t".join(r))
    return EXIT_OK if rows else EXIT_FAIL


def cmd_show(args, out: _Out) -> int:
    arc = _open(args)
    f = arc.fold()
    try:
        st = f.resolve(args.ref)
    except catalog.AmbiguousRef as e:
        raise UsageError(f"{len(e.ids)} entries match; use an id: " + ", ".join(e.ids[:5])) from None
    if st is None:
        out.err("no such entry")
        return EXIT_FAIL
    out.say(json.dumps(ops.entry_view(arc, st), indent=2, sort_keys=True))
    return EXIT_OK


def cmd_verify(args, out: _Out) -> int:
    arc = _open(args)
    doc = verifymod.run_verify(arc, quick=args.quick)
    if all(g["status"] == "SKIP" for g in doc["gates"]):
        out.say("nothing to verify")
        if args.json:
            rq_gates.write(args.json, doc)
        return EXIT_FAIL
    return _write_gate_doc(args.json, doc, out)


def cmd_doctor(args, out: _Out) -> int:
    return _write_gate_doc(args.json, repo.doctor(_open(args)), out)


def cmd_sync(args, out: _Out) -> int:
    arc = _open(args)
    res = repo.sync(arc, message=args.message, push=args.push)
    out.say(json.dumps(res, sort_keys=True))
    if res.get("pushed") and (not res.get("remote_lfs_measured") or res.get("lfs_missing_remote")):
        out.err("sync: pushed, but the remote LFS objects are " + ("missing" if res.get("remote_lfs_measured")
                else "not measured") + "; exit 1 (nothing is reported as backed up)")
        return EXIT_FAIL
    return EXIT_OK


def cmd_config(args, out: _Out) -> int:
    arc = _open(args)
    if args.action == "set":
        decisions.config_set(arc.cfg, args.key, args.value)
        out.say("ok")
    else:
        out.say(decisions.config_get(arc.cfg, args.key))
    return EXIT_OK


def cmd_decisions(args, out: _Out) -> int:
    arc = _open(args)
    p = decisions.set_log_file(arc.cfg, args.path, create=args.create)
    out.say("decisions file set; human-choice mode is now 'log' (stored in the git-ignored local file)")
    return EXIT_OK


def cmd_export(args, out: _Out) -> int:
    from . import exportcmd
    if not args.blender:
        raise UsageError("export needs --blender (the only export target of this version)")
    arc = _open(args)
    ref = args.ref
    st = arc.fold().resolve(ref)
    out_path = Path(args.out) if args.out else Path.cwd() / f"{(st.id if st else ref)}.blend"
    res = exportcmd.export_blender(
        arc, ref, out_path, fps=args.fps, obs=args.obs, for_video=args.for_video, slot=args.slot, lock=args.lock,
        lock_max_wait=args.lock_max_wait, blender=args.blender_exe, mjbx_bin=args.mjbx_bin, timeout=args.timeout,
        site=args.site)
    code = _write_gate_doc(args.json, res.doc, out)
    if res.out_path is not None and code == EXIT_OK:
        out.say(f"wrote {res.out_path.name}; receipt {res.receipt_path.name if res.receipt_path else '-'}; "
                f"lock {res.lock_mode}; blender runs {res.blender_runs}")
    return code


def _print_gates(doc: dict, out: _Out) -> None:
    for g in doc["gates"]:
        out.say(f"{g['id']} {g['status']:5} {g['name']}" + ("" if g.get("value") is None else f"  [{g.get('value')}]"))


def cmd_import_plan(args, out: _Out) -> int:
    arc = _open(args)
    adapter = resolve_adapter(args.adapter, arc.cfg)
    res = importer.make_plan(arc, adapter, args.root, [Path(p) for p in args.delivery or []],
                             scan_globs=args.scan or [], expects=args.expect or [], workers=args.workers,
                             lock_wait=args.lock_wait)
    out.say(f"plan {res.sha}")
    out.say("group\tkind\tbytes\tweak\tgates\tcandidate\treason")
    for r in res.rows:
        out.say(f"{r.group}\t{r.kind}\t{r.bytes}\t{r.weak}\t{r.gates or '-'}\t{r.rel_path}\t{r.reason}")
    t = res.doc["totals"]
    out.say(f"used {t['used']}  stable {t['stable']}  excluded {t['excluded']}  bytes {t['bytes']}")
    weak = sorted({w for c in res.doc["candidates"] for w in c["weak"]})
    if weak:
        out.say("weak evidence (the owner approves each one with --weak-ok): " + ", ".join(weak))
    bad = sorted({w for c in res.doc["candidates"] for w in c.get("unapprovable", [])})
    if bad:
        out.say("invalid or unmeasured evidence (cannot be approved; these candidates are never imported): " + ", ".join(bad))
    if res.ar32 is not None:
        out.say(f"AR32 {res.ar32['status']} delivery evidence at plan time (no weak link approved yet)")
    out.say(f"AR38 {res.ar38['status']} originals untouched")
    if args.json:
        rq_gates.write(args.json, rq_gates.make_result("motion-archive import-legacy plan", __version__, [res.ar38]))
    out.say("owner decides: review the table, then run 'motion-archive import-legacy approve --plan " + res.sha + "'")
    return EXIT_OK


def cmd_import_approve(args, out: _Out, stdin, stdout) -> int:
    arc = _open(args)
    wo, dr = sorted(set(args.weak_ok or [])), sorted(set(args.drop or []))
    want = human.expected_typed({"event": "plan-approve", "plan_sha256": args.plan, "weak_ok": wo, "drop": dr})
    if arc.cfg.human_mode == "log":
        if not args.quote or not args.quote_at:
            raise human.ConfirmationRefused("log mode needs --quote and --quote-at: one whole row of the decisions file, "
                                            "'<date time> " + human.approve_row_template(args.plan, wo, dr) + "' (the code binds "
                                            f"weak_ok [{', '.join(wo)}] and drop [{', '.join(dr)}])")
        conf = human.log_confirmation(args.quote, args.quote_at, arc.cfg.log_file)
        human.precheck_row({"event": "plan-approve", "plan_sha256": args.plan, "weak_ok": wo, "drop": dr}, conf)
    else:
        for label, items in (("weak links you accept (--weak-ok)", wo), ("candidates you drop (--drop)", dr)):
            if items:
                out.say(f"{label}: " + ", ".join(items))
        what = "the plan id prefix and the decision code" if (wo or dr) else "the first 8 characters of the plan id"
        conf = human.prompt_terminal(f"Type {what} ({want}) to approve exactly this decision: ",
                                     stdin=stdin, stdout=stdout)
    ev = importer.approve_plan(arc, args.plan, weak_ok=args.weak_ok or [], drop=args.drop or [], confirmation=conf,
                               lock_wait=args.lock_wait)
    out.say("approved " + ev["plan_sha256"])
    return EXIT_OK


def cmd_import_apply(args, out: _Out) -> int:
    arc = _open(args)
    try:
        res = importer.apply_plan(arc, args.plan, lock_wait=args.lock_wait, workers=args.workers)
    except importer.ApplyAbort as e:
        _print_gates(e.result.doc(), out)
        if args.json:
            rq_gates.write(args.json, e.result.doc())
        raise
    doc = res.doc()
    _print_gates(doc, out)
    for ref, entry_ids, flags in res.added:
        out.say(f"imported {ref}: " + ", ".join(f"{i} ({'new' if n else 'existing'})" for i, n in zip(entry_ids, flags)))
    for ref in res.blocked:
        out.say(f"not imported (weak evidence is not approved): {ref}")
    for ref in res.invalid:
        out.say(f"not imported (evidence is invalid or not measured; it cannot be approved): {ref}")
    for ref in res.dropped:
        out.say(f"dropped by the owner: {ref}")
    out.say(json.dumps(res.report, sort_keys=True))
    if args.json:
        rq_gates.write(args.json, doc)
    if args.report:
        Path(args.report).write_text(json.dumps(res.report, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return EXIT_OK if rq_gates.exit_code(doc) == 0 and not res.blocked and not res.invalid else EXIT_FAIL


def cmd_delivery(args, out: _Out) -> int:
    arc = _open(args)
    with arc.lock(args.lock_wait):
        arc.clean_partials()
        if args.dcmd == "add":
            d = dlv.normalise_delivery(arc, Path(args.manifest))
            dlv.add_delivery_event(arc, d, origin="manual", locked=True)
            out.say(f"delivery sha256:{d.sha} recorded; it counts only under a confirmed plan-approve that lists it")
        else:
            d = dlv.derive_delivery(arc, args.video)
            dlv.add_delivery_event(arc, d, origin="derived", locked=True)
            out.say(f"delivery sha256:{d.sha} derived from the confirmed choices of the video")
    return EXIT_OK


def cmd_drill(args, out: _Out) -> int:
    from . import drillcmd
    if args.quick:
        raise UsageError("drill always runs a full verify; --quick does not exist for a drill")
    arc = _open(args)
    doc = drillcmd.run_drill(arc, args.remote, args.id, work=Path(args.work) if args.work else None,
                             blender=args.blender_exe, mjbx_bin=args.mjbx_bin, timeout=args.timeout,
                             lock_wait=args.lock_wait)
    for st in doc["gates"][0]["detail"]["steps"]:
        out.say(f"  {st['step']:15} {st['status']}")
    return _write_gate_doc(args.json, doc, out)


def cmd_stage(args, out: _Out) -> int:
    from . import binding, stagecmd
    arc = _open(args)
    if args.scmd == "archive":
        doc = stagecmd.archive_stage(arc, _add_request(args), lock_wait=args.lock_wait)
    elif args.scmd == "bind":
        export_kw = {"blender": args.blender_exe, "mjbx_bin": args.mjbx_bin, "timeout": args.timeout,
                     "lock": args.lock, "lock_max_wait": args.lock_max_wait}
        doc = binding.bind(arc, args.video, Path(args.out), slots=args.slot, blend=not args.no_blend,
                           export_kw=export_kw)
    else:
        doc = binding.record_render(arc, args.video, Path(args.output), Path(args.run_json),
                                    bind_inputs=Path(args.bind_inputs) if args.bind_inputs else None,
                                    lock_wait=args.lock_wait)
    return _write_gate_doc(args.json, doc, out)


def cmd_gc(args, out: _Out) -> int:
    out.err("gc does not exist: the archive never deletes anything")
    return EXIT_USAGE


def _add_arguments(sp) -> None:
    sp.add_argument("--l1", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--l0", required=True)
    sp.add_argument("--rig")
    sp.add_argument("--events")
    sp.add_argument("--run-json")
    sp.add_argument("--provenance")
    sp.add_argument("--extract-parent")
    sp.add_argument("--backend")
    sp.add_argument("--device")
    sp.add_argument("--threads")
    sp.add_argument("--source", action="append")
    sp.add_argument("--gates", action="append")
    sp.add_argument("--title")
    sp.add_argument("--alias", action="append")
    sp.add_argument("--tag", action="append")
    sp.add_argument("--group", default="new")
    sp.add_argument("--parent", action="append")
    sp.add_argument("--default-fps")
    sp.add_argument("--deferred-objects", action="store_true")
    sp.add_argument("--deferred-reason")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motion-archive", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--archive", help="folder that holds motion-archive.toml (default: $MOTION_ARCHIVE or search upward)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def lockopt(sp):
        sp.add_argument("--lock-wait", type=float, default=DEFAULT_WAIT_S, help="seconds to wait for the writer lock")

    sp = sub.add_parser("init")
    sp.add_argument("--name", required=True)
    sp.add_argument("--root", default="archive")
    sp = sub.add_parser("add")
    lockopt(sp)
    _add_arguments(sp)
    sp = sub.add_parser("annotate")
    lockopt(sp)
    sp.add_argument("--target", required=True)
    sp.add_argument("--alias", action="append")
    sp.add_argument("--tag", action="append")
    sp.add_argument("--parent", action="append")
    sp = sub.add_parser("status")
    lockopt(sp)
    sp.add_argument("--target", required=True)
    sp.add_argument("--set", required=True, choices=["active", "deprecated", "quarantined"])
    sp.add_argument("--reason", required=True)
    sp = sub.add_parser("retract")
    lockopt(sp)
    sp.add_argument("--event", required=True)
    sp.add_argument("--reason", required=True)
    sp.add_argument("--quote")
    sp.add_argument("--quote-at")
    sp = sub.add_parser("ls")
    sp.add_argument("--kind")
    sp.add_argument("--status")
    sp.add_argument("--tag")
    sp = sub.add_parser("search")
    sp.add_argument("terms", nargs="*")
    sp.add_argument("--context", action="append")
    sp = sub.add_parser("show")
    sp.add_argument("ref")
    sp = sub.add_parser("verify")
    sp.add_argument("--quick", action="store_true")
    sp.add_argument("--json")
    sp = sub.add_parser("doctor")
    sp.add_argument("--json")
    sp = sub.add_parser("sync")
    sp.add_argument("--message", default="archive: sync")
    sp.add_argument("--push", action="store_true")
    sp = sub.add_parser("config")
    sp.add_argument("action", choices=["set", "get"])
    sp.add_argument("key")
    sp.add_argument("value", nargs="?")
    sp = sub.add_parser("decisions")
    dsub = sp.add_subparsers(dest="dcmd", required=True)
    di = dsub.add_parser("init")
    di.add_argument("path")
    di.add_argument("--create", action="store_true")
    sp = sub.add_parser("export", help="build a texture-free .blend of an archived motion or take")
    sp.add_argument("ref")
    sp.add_argument("--blender", action="store_true", help="export to Blender (a headless Blender is required)")
    sp.add_argument("--out", help="the .blend to write (default: <entry id>.blend in the current folder)")
    sp.add_argument("--fps", help="frame rate, an integer or N/D (default: [export] default_fps)")
    sp.add_argument("--obs", help="observation id (a prefix is enough) when the observations of the entry disagree")
    sp.add_argument("--for-video", help="bind the export to a video; needs a valid recorded select (AR39)")
    sp.add_argument("--slot", help="the slot of --for-video")
    sp.add_argument("--site", help="MuJoCo site that is read back and verified (default: the first site of the rig)")
    sp.add_argument("--lock", metavar="DIR", help="GPU lock folder (opt-in; else RENDER_QA_GPU_LOCK or paths.gpu_lock)")
    sp.add_argument("--lock-max-wait", type=float, default=600.0, help="seconds to wait for the GPU lock (exit 75)")
    sp.add_argument("--blender-exe", help="Blender executable (else $RENDER_QA_BLENDER, render-qa.toml, PATH)")
    sp.add_argument("--mjbx-bin", help="mjbx-blender executable (else $MJBX_BLENDER_BIN)")
    sp.add_argument("--timeout", type=float, default=240.0, help="seconds before the Blender process tree is ended")
    sp.add_argument("--json", help="write the gate-result/1 document here")
    sp = sub.add_parser("import-legacy")
    isub = sp.add_subparsers(dest="icmd", required=True)
    ip = isub.add_parser("plan")
    lockopt(ip)
    ip.add_argument("--delivery", action="append", help="delivery/1 manifest (repeatable)")
    ip.add_argument("--adapter", required=True)
    ip.add_argument("--root", required=True, help="named root from [roots]")
    ip.add_argument("--scan", action="append", help="glob on the path relative to the root (repeatable)")
    ip.add_argument("--expect", action="append", help="known answer: relative/path:GATE=VERDICT (repeatable)")
    ip.add_argument("--workers", type=int, default=0)
    ip.add_argument("--json")
    ia = isub.add_parser("approve")
    lockopt(ia)
    ia.add_argument("--plan", required=True)
    ia.add_argument("--weak-ok", action="append")
    ia.add_argument("--drop", action="append")
    ia.add_argument("--quote")
    ia.add_argument("--quote-at")
    iy = isub.add_parser("apply")
    lockopt(iy)
    iy.add_argument("--plan", required=True)
    iy.add_argument("--workers", type=int, default=0)
    iy.add_argument("--json")
    iy.add_argument("--report")
    sp = sub.add_parser("delivery")
    dsub2 = sp.add_subparsers(dest="dcmd", required=True)
    da = dsub2.add_parser("add")
    lockopt(da)
    da.add_argument("manifest")
    dd = dsub2.add_parser("derive")
    lockopt(dd)
    dd.add_argument("video")
    sp = sub.add_parser("drill", help="restore the archive from the remote into an empty folder and measure it (AR30)")
    lockopt(sp)
    sp.add_argument("--remote", required=True, help="remote URL or path to clone")
    sp.add_argument("--id", required=True, help="entry id whose export proves the restore (no motion is selected by this)")
    sp.add_argument("--work", help="an empty folder outside the repository (default: a new temporary folder)")
    sp.add_argument("--quick", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--blender-exe")
    sp.add_argument("--mjbx-bin")
    sp.add_argument("--timeout", type=float, default=240.0)
    sp.add_argument("--json")
    sp = sub.add_parser("stage", help="pipeline stages: archive a run, bind a video to its recorded choices, record a render")
    ssub = sp.add_subparsers(dest="scmd", required=True)
    sa = ssub.add_parser("archive")
    lockopt(sa)
    _add_arguments(sa)
    sa.add_argument("--json", help="write the stage receipt (gate-result/1; detail.entry_id)")
    sb = ssub.add_parser("bind")
    sb.add_argument("--video", required=True)
    sb.add_argument("--slot", action="append", help="only these slots (default: every slot with a recorded choice)")
    sb.add_argument("--out", required=True, help="folder that receives the bound files and bind-inputs.json")
    sb.add_argument("--no-blend", action="store_true", help="do not build the .blend (the receipt says SKIP, not PASS)")
    sb.add_argument("--blender-exe")
    sb.add_argument("--mjbx-bin")
    sb.add_argument("--timeout", type=float, default=240.0)
    sb.add_argument("--lock", metavar="DIR")
    sb.add_argument("--lock-max-wait", type=float, default=600.0)
    sb.add_argument("--json")
    sr = ssub.add_parser("render")
    lockopt(sr)
    sr.add_argument("--video", required=True)
    sr.add_argument("--output", required=True, help="the rendered file")
    sr.add_argument("--run-json", required=True, help="the render's run.json; its inputs are compared with the bound choices")
    sr.add_argument("--bind-inputs", help="bind-inputs.json of the bind stage (vouches for the .blend hashes)")
    sr.add_argument("--json")
    gen_cli.add_parser(sub)
    wf_cli.add_parsers(sub, lockopt)
    sub.add_parser("gc")
    return p


def main(argv: Sequence[str] | None = None, *, stdin=None, stdout=None, stderr=None) -> int:
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    out = _Out(stdout, sys.stderr if stderr is None else stderr)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_USAGE
    try:
        if args.cmd == "retract":
            return cmd_retract(args, out, stdin, stdout)
        if args.cmd == "import-legacy":
            if args.icmd == "approve":
                return cmd_import_approve(args, out, stdin, stdout)
            return {"plan": cmd_import_plan, "apply": cmd_import_apply}[args.icmd](args, out)
        if args.cmd == "generate":
            return gen_cli.cmd_generate(args, out, _open)
        if args.cmd in ("select", "choose"):
            return {"select": wf_cli.cmd_select, "choose": wf_cli.cmd_choose}[args.cmd](args, out, _open, stdin, stdout)
        if args.cmd in ("candidates", "preview", "slot", "suitability"):
            return {"candidates": wf_cli.cmd_candidates, "preview": wf_cli.cmd_preview, "slot": wf_cli.cmd_slot,
                    "suitability": wf_cli.cmd_suitability}[args.cmd](args, out, _open)
        if args.cmd == "config" and args.action == "set" and args.value is None:
            raise UsageError("config set needs KEY VALUE")
        fn = {"init": cmd_init, "add": cmd_add, "annotate": cmd_annotate, "status": cmd_status, "ls": cmd_ls,
              "search": cmd_search, "show": cmd_show, "verify": cmd_verify, "doctor": cmd_doctor, "sync": cmd_sync,
              "config": cmd_config, "decisions": cmd_decisions, "delivery": cmd_delivery, "export": cmd_export,
              "drill": cmd_drill, "stage": cmd_stage, "gc": cmd_gc}[args.cmd]
        return fn(args, out)
    except ArchiveError as e:
        out.err(f"error: {e}")
        return e.code
    except KeyboardInterrupt:
        return EXIT_INTERRUPT
    except rq_gates.GateError as e:
        out.err(f"error: {e}")
        return EXIT_USAGE
    except Exception as e:                         # an internal error never prints user text
        out.err(f"internal error: {type(e).__name__}")
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
