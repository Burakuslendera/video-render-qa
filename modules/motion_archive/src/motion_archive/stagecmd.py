"""The ``archive`` pipeline stage: add a finished run to the archive and say honestly how it went.

Rules (a stage that cannot say PASS says WARN, FAIL or NOTM, never PASS):
* the run's own gate documents (``--gates``) must be given and be PASS or WARN; no document or a failed one: nothing enters;
* AR13 at FAIL: nothing is added; AR13 at WARN: the run enters with ``objects: "deferred"`` (the catalog line is
  written, the objects are not), the stage is WARN, and ``export``/``preview`` report NOTM for the entry until the
  objects are uploaded on a person's say;
* ``add`` is idempotent: the second stage run reports ``existing``.
"""
from __future__ import annotations

from render_qa import gates as rq_gates

from . import __version__, budget, ids
from .addcmd import AddRequest, add_motion
from .archive import Archive
from .errors import UsageError
from .l1_min import load_l1

TOOL = "motion-archive stage archive"


def _g(gid, name, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, name, status, value, threshold, None, detail)


def _already_stored(arc: Archive, req: AddRequest) -> bool:
    """True when the entry of this clip is in the catalog with its objects stored: a re-run must not turn a stored
    entry into a deferred one just because the share grew with the first run."""
    try:
        info = load_l1(req.l1)
        st = arc.fold().entries.get(ids.motion_id(info.digest))
    except Exception:
        return False
    return st is not None and st.latest["entry"]["objects"] == "stored"


def archive_stage(arc: Archive, req: AddRequest, *, lock_wait: float = 60.0) -> dict:
    gates: list[dict] = []
    worst = "PASS"
    for gp in req.gates:
        try:
            doc = rq_gates.read(gp)
        except (rq_gates.GateError, OSError):
            raise UsageError("a --gates document cannot be read as gate-result/1") from None
        ov = rq_gates.overall(doc)
        if ov in ("FAIL", "NOTM"):
            worst = ov if worst != "FAIL" else worst
    if worst != "PASS":
        gates.append(_g("AS00", "the run passed its own gates", worst, None, "PASS or WARN",
                        {"message": "a run that did not pass its gates does not enter the archive"}))
        return rq_gates.make_result(TOOL, __version__, gates)
    if not req.gates:
        gates.append(_g("AS00", "the run passed its own gates", "NOTM", 0, "PASS or WARN",
                        {"message": "no --gates document was given; a run that brought no gate result is not a passed "
                                    "run, so nothing was added"}))
        return rq_gates.make_result(TOOL, __version__, gates)
    gates.append(_g("AS00", "the run passed its own gates", "PASS", len(req.gates)))
    share = budget.measure(arc)
    gates.append(_g("AR13", "repo LFS storage share", share.status, round(share.share, 6),
                    "WARN >= 0.5, FAIL >= 0.9", share.detail()))
    if share.status == "FAIL":
        gates.append(_g("AS01", "run entered the archive", "FAIL", None, None,
                        {"message": "AR13 FAIL: nothing was added; raise the budget or free LFS storage first"}))
        return rq_gates.make_result(TOOL, __version__, gates)
    deferred = req.deferred or (share.status == "WARN" and not _already_stored(arc, req))
    if deferred:
        req.deferred = True
        req.deferred_reason = req.deferred_reason or "lfs storage share at WARN"
    res = add_motion(arc, req, lock_wait=lock_wait)
    detail = {"entry_id": res.entry_id, "result": "new" if res.new else "existing",
              "objects": "deferred" if deferred else "stored"}
    if share.status == "WARN" and not deferred:
        detail["note"] = "AR13 WARN, but the entry already has stored objects; they stay stored"
    if deferred:
        detail["message"] = ("AR13 WARN: the catalog line is written but the objects are deferred; the motion is NOT "
                             "backed up yet, export and preview are not measured for it")
    gates.append(_g("AS01", "run entered the archive", "WARN" if deferred else "PASS", None, None, detail))
    return rq_gates.make_result(TOOL, __version__, gates)
