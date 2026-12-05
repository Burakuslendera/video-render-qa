"""Binding a video to its recorded human choices, and checking that a render really used them (AR39, AR40).

* ``bind`` (pipeline stage, before the render): for every slot of a video that has a valid, effective, confirmed
  ``select`` it writes the files the render reads (the L1 or take object, and optionally the ``.blend``) and a
  ``bind-inputs/1`` list of their hashes. No recorded choice: exit 1, nothing is written, the render is blocked.
* ``render`` (pipeline stage, after the render): reads the ``inputs`` the render recorded in its ``run.json``,
  compares them with the bound choices (AR40) and only then writes a ``render`` event.
* AR40 also runs inside ``verify`` over every ``render`` event.

Honest limit [T]: AR40 compares the hashes a render DECLARES with the hashes of the chosen motions. It cannot prove
that the renderer read those bytes; that needs the renderer to hash what it opens, which is the studio's side. A
render that records no ``inputs`` at all is NOTM, never a pass.
"""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any, Iterable

from render_qa import gates as rq_gates

from . import __version__, catalog, ids
from .archive import Archive
from .errors import GateFailure, IOFailure, UsageError
from .store import is_pointer

TOOL_BIND = "motion-archive stage bind"
TOOL_RENDER = "motion-archive stage render"
INPUTS_SCHEMA = "bind-inputs/1"


def _g(gid, name, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, name, status, value, threshold, None, detail)


# ------------------------------------------------------------------------------------------------ choices
def valid_selects(f: catalog.Fold, video: str, *, as_of: str | None = None) -> dict[str, dict]:
    """``{slot: select event}``: the newest valid, effective ``select`` of each slot of ``video``.

    ``as_of`` (a ``created_utc``) ignores selects written later, so an old render is judged against the choices
    that stood when it was made."""
    out: dict[str, dict] = {}
    for e in f.effective_events("select"):                   # oldest first
        if e["video"] != video or e["event_id"] in f.problems:
            continue
        if as_of is not None and e["created_utc"] > as_of:
            continue
        out[e["slot"]] = e                                   # the newest of a slot wins
    return out


def chosen_object(st: catalog.EntryState) -> dict | None:
    lay = st.latest["entry"]["layers"]
    return lay.get("L1") or lay.get("L1take")


def expected_sha(st: catalog.EntryState) -> str | None:
    lay = chosen_object(st)
    return ids.ref_hex(lay["object"]) if lay else None


# ------------------------------------------------------------------------------------------------ AR40
def _valid_inputs(inputs: Any) -> list[dict] | None:
    if not isinstance(inputs, list):
        return None
    out = []
    for i in inputs:
        if not (isinstance(i, dict) and isinstance(i.get("id"), str) and isinstance(i.get("sha256"), str)
                and ids.ENTRY_ID_RE.fullmatch(i["id"]) and ids.HEX64_RE.fullmatch(i["sha256"])):
            return None
        out.append({"id": i["id"], "sha256": i["sha256"]})
    return out


BASIS_OPENED = "opened"


def check_inputs(f: catalog.Fold, video: str, inputs: Any, *, extra_ok: dict[str, set[str]] | None = None,
                 as_of: str | None = None, basis: str | None = None) -> tuple[str, dict]:
    """AR40 for one render: ``(status, detail)``.

    NOTM: the render recorded no ``inputs``. FAIL: malformed inputs, no recorded choice for the video, an input
    that is not a bound entry (extra), a bound entry without an input (missing), or a hash that is not the chosen
    object (``extra_ok`` lists further hashes a bind receipt vouches for, per entry id).
    PASS needs ``basis == "opened"``: the renderer says it hashed the bytes it opened. A render that only lists the
    bound files ("declared") ends at WARN: the hashes agree but nothing proves the renderer read those bytes."""
    if inputs is None or (isinstance(inputs, list) and not inputs):
        return "NOTM", {"message": "the render recorded no inputs; nothing can be compared with the bound choices"}
    ins = _valid_inputs(inputs)
    if ins is None:
        return "FAIL", {"message": "render inputs are malformed (each needs an entry id and a sha256)"}
    sels = valid_selects(f, video, as_of=as_of)
    if not sels:
        return "FAIL", {"message": "the video has no valid recorded choice, so no input can be bound",
                        "inputs": len(ins)}
    bound: dict[str, set[str]] = {}
    bad_entry = []
    for slot, e in sorted(sels.items()):
        st = f.entries.get(e["chosen"])
        exp = expected_sha(st) if st is not None else None
        if exp is None:
            bad_entry.append(slot)
            continue
        bound[e["chosen"]] = {exp} | set((extra_ok or {}).get(e["chosen"], set()))
    if bad_entry:
        return "FAIL", {"message": "a chosen entry is missing from the catalog or has no motion object",
                        "slots": sorted(bad_entry)}
    have: dict[str, set[str]] = {}
    for i in ins:
        have.setdefault(i["id"], set()).add(i["sha256"])
    extra = sorted(set(have) - set(bound))
    missing = sorted(set(bound) - set(have))
    wrong = sorted(i for i in have if i in bound and not have[i] <= bound[i])
    no_motion = sorted(i for i in have if i in bound and expected_sha(f.entries[i]) not in have[i])
    problems = {"extra": [x[:14] for x in extra], "missing": [x[:14] for x in missing],
                "wrong_hash": [x[:14] for x in wrong], "chosen_object_not_declared": [x[:14] for x in no_motion]}
    if any(problems.values()):
        return "FAIL", {"bound_entries": len(bound), "inputs": len(ins), **problems}
    if basis != BASIS_OPENED:
        return "WARN", {"bound_entries": len(bound), "inputs": len(ins), "basis": "declared only",
                        "message": "the hashes agree with the bound choices, but the renderer did not record that it "
                                   "hashed the bytes it opened; this proves what was declared, not what was read"}
    return "PASS", {"bound_entries": len(bound), "inputs": len(ins), "basis": BASIS_OPENED}


def ar40_verify_gate(f: catalog.Fold) -> dict:
    """The ``verify`` form of AR40: every effective ``render`` event against the choices that stood at its time."""
    renders = f.effective_events("render")
    if not renders:
        return _g("AR40", "render inputs equal bound entries", "SKIP", detail={"message": "no render event"})
    fails, notm, declared = [], [], []
    for e in renders:
        st, det = check_inputs(f, e["video"], e["inputs"], as_of=e["created_utc"], basis=e.get("inputs_basis"))
        if st == "WARN":
            declared.append(e["event_id"][:12])
        if st == "FAIL":
            fails.append({"event": e["event_id"][:12], **det})
        elif st == "NOTM":
            notm.append(e["event_id"][:12])
    detail = {"renders": len(renders), "failed": fails[:10], "not_measured": notm[:10],
              "declared_only": declared[:10]}
    if fails:
        return _g("AR40", "render inputs equal bound entries", "FAIL", len(fails), "== 0", detail)
    if notm:
        return _g("AR40", "render inputs equal bound entries", "NOTM", len(notm), "== 0", detail)
    if declared:
        return _g("AR40", "render inputs equal bound entries", "WARN", len(declared), "== 0", detail)
    return _g("AR40", "render inputs equal bound entries", "PASS", 0, "== 0", detail)


# ------------------------------------------------------------------------------------------------ files
def _copy_atomic(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{secrets.token_hex(4)}.partial"
    data = src.read_bytes()
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)
    return ids.sha256_bytes(data)


def _grid_refusals(arc: Archive, f: catalog.Fold, sels: list[dict], with_warn: bool = False) -> list[dict]:
    """The previews behind ``sels`` whose local grid does not match the event (FAIL) or cannot be measured here
    (NOTM). AR39 does not PASS for either: a select is only as good as the grid the person watched. With
    ``with_warn`` the previews measured only partly (WARN: order verified by the drawn labels only, another font, a
    missing cell receipt) are listed too, so the caller can carry the warning instead of a bare PASS."""
    from . import preview as _preview
    out = []
    for e in sels:
        status, why = _preview.grid_status_for_choice(arc, e["preview"])
        if status in ("FAIL", "NOTM") or (with_warn and status == "WARN"):
            out.append({"preview": e["preview"][:12], "select": e["event_id"][:12], "status": status, "why": why})
    return out


def bind(arc: Archive, video: str, out_dir: Path, *, slots: Iterable[str] | None = None, blend: bool = True,
         export_kw: dict | None = None) -> dict:
    """The ``bind`` stage. Returns a ``gate-result/1`` document; the caller turns it into an exit code."""
    f = arc.fold()
    sels = valid_selects(f, video)
    want = sorted(set(slots)) if slots else sorted(sels)
    gates: list[dict] = []
    missing = [s for s in want if s not in sels]
    if not sels or missing:
        gates.append(_g("AR39", "binding has a recorded choice", "FAIL", len(missing) or 1, "== 0",
                        {"message": "no recorded human choice for the video" if not sels else
                         "a requested slot has no recorded human choice", "slots": missing}))
        return rq_gates.make_result(TOOL_BIND, __version__, gates)
    grid_all = _grid_refusals(arc, f, [sels[s] for s in want], with_warn=True)
    grid_bad = [b for b in grid_all if b["status"] != "WARN"]
    grid_warn = [b for b in grid_all if b["status"] == "WARN"]
    if grid_bad:                                             # the preview behind a choice must still match its grid
        worst = "FAIL" if any(b["status"] == "FAIL" for b in grid_bad) else "NOTM"
        gates.append(_g("AR39", "binding has a recorded choice", worst, len(grid_bad), "== 0",
                        {"message": "the preview behind a recorded choice does not match its grid (AR34 " + worst + ")",
                         "previews": grid_bad}))
        return rq_gates.make_result(TOOL_BIND, __version__, gates)
    gates.append(_g("AR39", "binding has a recorded choice", "WARN" if grid_warn else "PASS", len(want), None,
                    {"slots": want, "authenticity": "valid, effective, confirmed select; no signature is used",
                     **({"grid_warnings": grid_warn} if grid_warn else {})}))
    out_dir = Path(out_dir)
    inputs: list[dict] = []
    notm: list[str] = []
    for slot in want:
        e = sels[slot]
        st = f.entries.get(e["chosen"])
        obj = chosen_object(st) if st is not None else None
        if obj is None:
            notm.append(f"{slot}: the chosen entry has no motion object")
            continue
        if st.latest["entry"]["objects"] == "deferred":
            notm.append(f"{slot}: objects deferred, not uploaded")
            continue
        src = arc.store.find_ref(obj["object"])
        if src is None:
            notm.append(f"{slot}: object missing")
            continue
        if is_pointer(src.read_bytes()[:1024]) and src.stat().st_size < 1024:
            notm.append(f"{slot}: object is an LFS pointer; run git lfs pull")
            continue
        exp = ids.ref_hex(obj["object"])
        dst = out_dir / f"{e['chosen']}.l1{src.suffix}"
        got = _copy_atomic(src, dst)
        if got != exp:
            gates.append(_g("AS02", "bound files equal the archived objects", "FAIL", None, None,
                            {"slot": slot, "message": "the copied file does not hash to the archived object"}))
            return rq_gates.make_result(TOOL_BIND, __version__, gates)
        inputs.append({"id": e["chosen"], "sha256": got, "role": "l1", "file": dst.name, "slot": slot,
                       "select_event": e["event_id"]})
    if notm:
        gates.append(_g("AS02", "bound files equal the archived objects", "NOTM", len(notm), "== 0", {"problems": notm}))
        return rq_gates.make_result(TOOL_BIND, __version__, gates)
    gates.append(_g("AS02", "bound files equal the archived objects", "PASS", len(inputs), None, {"files": len(inputs)}))
    if not blend:
        gates.append(_g("AS03", "blend written for each bound entry", "SKIP", None, None,
                        {"message": "--no-blend was given; the render reads no .blend from this bind"}))
    else:
        from . import exportcmd
        bad = []
        for slot in want:
            e = sels[slot]
            dst = out_dir / f"{e['chosen']}.blend"
            try:
                res = exportcmd.export_blender(arc, e["chosen"], dst, for_video=video, slot=slot, **(export_kw or {}))
                ov = rq_gates.overall(res.doc)
                if ov in ("PASS", "WARN") and dst.is_file():
                    inputs.append({"id": e["chosen"], "sha256": ids.sha256_file(dst), "role": "blend",
                                   "file": dst.name, "slot": slot, "select_event": e["event_id"]})
                else:
                    bad.append((slot, ov))
            except IOFailure as ex:
                bad.append((slot, "NOTM: " + str(ex)[:100]))
            except GateFailure as ex:
                bad.append((slot, "FAIL: " + str(ex)[:100]))
        if bad:
            st = "FAIL" if any(str(b[1]).startswith("FAIL") for b in bad) else "NOTM"
            gates.append(_g("AS03", "blend written for each bound entry", st, len(bad), "== 0",
                            {"problems": [f"{s}: {v}" for s, v in bad]}))
            return rq_gates.make_result(TOOL_BIND, __version__, gates)
        gates.append(_g("AS03", "blend written for each bound entry", "PASS", len(want), None, {"blends": len(want)}))
    doc = {"schema": INPUTS_SCHEMA, "video": video, "inputs": inputs}
    path = out_dir / "bind-inputs.json"
    body = (json.dumps(doc, sort_keys=True, indent=1) + "\n").encode("utf-8")
    tmp = out_dir / f".bind-inputs.{secrets.token_hex(4)}.partial"
    tmp.write_bytes(body)
    os.replace(tmp, path)
    gates.append(_g("AS04", "bind inputs list written", "PASS", len(inputs), None,
                    {"file": path.name, "sha256": ids.sha256_bytes(body)}))
    return rq_gates.make_result(TOOL_BIND, __version__, gates)


# ------------------------------------------------------------------------------------------------ render record
def read_bind_extra(path: Path | None) -> dict[str, set[str]]:
    """Hashes (besides the L1 object) that a ``bind-inputs/1`` file vouches for, per entry id."""
    if path is None:
        return {}
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise IOFailure("cannot read the bind inputs file") from None
    if not (isinstance(doc, dict) and doc.get("schema") == INPUTS_SCHEMA and isinstance(doc.get("inputs"), list)):
        raise UsageError("the bind inputs file is not bind-inputs/1")
    out: dict[str, set[str]] = {}
    for i in doc["inputs"]:
        if isinstance(i, dict) and i.get("role") == "blend" and isinstance(i.get("id"), str) \
                and isinstance(i.get("sha256"), str) and ids.HEX64_RE.fullmatch(i["sha256"]):
            out.setdefault(i["id"], set()).add(i["sha256"])
    return out


def _l1_rows(f: catalog.Fold, inputs: Any) -> list[dict]:
    """The inputs whose hash is the chosen motion object of that entry (drops vouched ``.blend`` rows)."""
    out = []
    for i in _valid_inputs(inputs) or []:
        st = f.entries.get(i["id"])
        if st is not None and expected_sha(st) == i["sha256"]:
            out.append(i)
    return out


def record_render(arc: Archive, video: str, output: Path, run_json: Path, *, bind_inputs: Path | None = None,
                  lock_wait: float = 60.0) -> dict:
    """The ``render`` stage: compare, and write the ``render`` event only when AR40 passes."""
    try:
        run = json.loads(Path(run_json).read_text(encoding="utf-8-sig"))
    except OSError:
        raise IOFailure("cannot read the render run.json") from None
    except ValueError:
        raise UsageError("the render run.json is not valid JSON") from None
    if not isinstance(run, dict):
        raise UsageError("the render run.json is not an object")
    if not Path(output).is_file():
        raise IOFailure("the render output file does not exist")
    inputs = run.get("inputs")
    extra = read_bind_extra(bind_inputs)
    f = arc.fold()
    basis = run.get("inputs_basis") if run.get("inputs_basis") == BASIS_OPENED else None
    status, detail = check_inputs(f, video, inputs, extra_ok=extra, basis=basis)
    if run.get("error"):
        status, detail = "FAIL", {"message": "the render run.json carries an error; a failed render is not recorded"}
    gates = [_g("AR40", "render inputs equal bound entries", status, None, None, detail)]
    if status in ("PASS", "WARN"):
        digest = run.get("digest")
        # only the chosen L1/take hashes enter the catalog; hashes of bound .blend files are vouched for by the bind
        # list at record time and must not be re-judged by verify, which has no such list
        l1_only = _l1_rows(f, inputs)
        fields = {"video": video, "output_sha256": ids.sha256_file(Path(output)),
                  "inputs": l1_only,
                  "run_digest": digest if isinstance(digest, str) and ids.HEX64_RE.fullmatch(digest) else None}
        if basis:
            fields["inputs_basis"] = basis
        with arc.lock(lock_wait):
            arc.clean_partials()
            ev = arc.append("render", fields)
        gates.append(_g("AS05", "render event recorded", "PASS", None, None, {"event_id": ev["event_id"]}))
    return rq_gates.make_result(TOOL_RENDER, __version__, gates)
