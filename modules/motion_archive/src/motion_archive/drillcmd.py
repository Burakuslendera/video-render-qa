"""``drill``: restore the archive from the remote the way a stranger would, and measure that it works (AR30).

Steps, all on a fresh clone in an empty folder:
1. ``git clone`` and ``git lfs pull`` (a full pull; there is no partial drill);
2. every event of the local catalog is present in the clone (a backup that lacks local events is not a backup);
3. every LFS pointer of the clone names an object that is now in the LFS store with the declared size (``lfs_bytes``);
4. a FULL ``verify`` of the clone (``--quick`` does not exist for a drill);
5. ``export --blender ID --fps 30000/1001`` of the clone. Without a usable Blender this step is not measured and the
   drill is NOTM, never a pass.

The result is a ``drill/1`` object plus a ``drill`` event in the archive that was drilled. Nothing here selects a
motion for a video: ``--id`` only names the entry whose export proves the restore.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from render_qa import gates as rq_gates

from . import __version__, catalog, config as cfgmod, ids, repo, verify as verifymod
from .archive import Archive
from .errors import ArchiveError, GateFailure, IOFailure, UsageError
from .store import is_pointer

SCHEMA = "drill/1"
TOOL = "motion-archive drill"
DRILL_FPS = "30000/1001"
GH_RE = re.compile(r"(?:github\.com[:/])([A-Za-z0-9._-]+/[A-Za-z0-9._-]+?)(?:\.git)?/?$")


def remote_label(url: str) -> str:
    """``owner/name`` for a GitHub remote, else ``remote-<8 hex>``. A path or a host never enters the catalog."""
    m = GH_RE.search(url)
    if m:
        return m.group(1)
    return "remote-" + ids.sha256_bytes(url.encode("utf-8"))[:8]


def _pointer_oids(top: Path, rel_objects: str) -> dict[str, int]:
    """``{oid: size}`` of every LFS pointer that the clone's HEAD holds under the objects folder."""
    out: dict[str, int] = {}
    for blob, _path in repo._indexed_objects(top, rel_objects):
        data = subprocess.run(["git", "-C", str(top), "cat-file", "blob", blob], capture_output=True).stdout
        if not is_pointer(data):
            raise GateFailure("a committed object is not an LFS pointer")
        m_oid = re.search(rb"^oid sha256:([0-9a-f]{64})$", data, re.M)
        m_sz = re.search(rb"^size (\d+)$", data, re.M)
        if not (m_oid and m_sz):
            raise GateFailure("an LFS pointer is malformed")
        out[m_oid.group(1).decode()] = int(m_sz.group(1))
    return out


def _lfs_store(top: Path) -> dict[str, int]:
    root = top / ".git" / "lfs" / "objects"
    out: dict[str, int] = {}
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file() and re.fullmatch(r"[0-9a-f]{64}", p.name):
                out[p.name] = p.stat().st_size
    return out


def _step(steps: list, name: str, status: str, **detail) -> None:
    steps.append({"step": name, "status": status, **detail})


def run_drill(arc: Archive, remote: str, entry_ref: str, *, work: Path | None = None, blender: str | None = None,
              mjbx_bin: str | None = None, timeout: float = 240.0, lock_wait: float = 60.0, export: bool = True) -> dict:
    """Run the drill and return its gate-result document. Writes the ``drill`` event; raises only on usage errors."""
    from . import exportcmd
    if not remote.strip():
        raise UsageError("drill needs --remote")
    top = repo.toplevel(arc.cfg.base)
    if top is None:
        raise GateFailure("drill: the archive is not inside a git work tree")
    rel_base = arc.cfg.base.resolve().relative_to(top)
    local_events, _probs, _n = catalog.read_all(arc.cfg.catalog_dir)
    local_ids = {e["event_id"] for e in local_events}
    own_tmp = None
    if work is None:
        own_tmp = tempfile.mkdtemp(prefix="ma-drill-")
        work = Path(own_tmp)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise UsageError("drill needs an empty folder")
    try:
        work.relative_to(top)
        raise UsageError("the drill folder must be outside the repository being drilled")
    except ValueError:
        pass
    clone = work / "clone"
    steps: list[dict] = []
    clone_s = 0.0
    lfs_bytes = None
    verify_verdict = None
    receipt_sha = None

    t0 = time.monotonic()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    branch = repo.git(top, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    cl = ["git", "clone", "--quiet", "--no-checkout"] + (["--branch", branch] if branch and branch != "HEAD" else [])
    r = subprocess.run(cl + [remote, str(clone)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        _step(steps, "clone", "FAIL", message="git clone failed")
        return _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait)
    # the filter is set in the clone itself, so the drill does not depend on a global LFS install
    for cmd in (["lfs", "install", "--local", "--skip-repo"], ["checkout", "--quiet"] + ([branch] if branch != "HEAD" else [])):
        c = subprocess.run(["git", "-C", str(clone), *cmd], capture_output=True, text=True, env=env)
        if c.returncode != 0:
            _step(steps, "clone", "FAIL", message="git " + cmd[0] + " failed in the clone")
            return _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait)
    p = subprocess.run(["git", "-C", str(clone), "lfs", "pull"], capture_output=True, text=True, env=env)
    clone_s = time.monotonic() - t0
    if p.returncode != 0:
        _step(steps, "clone", "PASS")
        _step(steps, "lfs_pull", "FAIL", message="git lfs pull failed")
        return _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait)
    _step(steps, "clone", "PASS")
    _step(steps, "lfs_pull", "PASS")

    cfg_path = clone / rel_base / cfgmod.CONFIG_NAME
    if not cfg_path.is_file():
        _step(steps, "config", "FAIL", message="the clone has no motion-archive.toml at the archive location")
        return _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait)
    carc = Archive(cfgmod.load(cfg_path))

    c_events, c_probs, _ = catalog.read_all(carc.cfg.catalog_dir)
    missing = local_ids - {e["event_id"] for e in c_events}
    _step(steps, "events_present", "FAIL" if missing else "PASS", local=len(local_ids), missing=len(missing))

    rel_obj = carc.cfg.objects_dir.resolve().relative_to(clone.resolve()).as_posix()
    try:
        declared = _pointer_oids(clone, rel_obj)
        store = _lfs_store(clone)
        wrong = sorted(o for o, sz in declared.items() if store.get(o) != sz)
        lfs_bytes = sum(store.get(o, 0) for o in declared)
        _step(steps, "lfs_bytes", "FAIL" if wrong else "PASS", objects=len(declared), wrong=len(wrong),
              declared_bytes=sum(declared.values()), restored_bytes=lfs_bytes)
    except GateFailure as e:
        _step(steps, "lfs_bytes", "FAIL", message=str(e)[:120])

    vdoc = verifymod.run_verify(carc, quick=False)
    verify_verdict = rq_gates.overall(vdoc)
    if all(g["status"] == "SKIP" for g in vdoc["gates"]):
        _step(steps, "verify_full", "NOTM", message="nothing to verify")
    else:
        _step(steps, "verify_full", "PASS" if verify_verdict in ("PASS", "WARN") else verify_verdict, verdict=verify_verdict)

    if not export:
        _step(steps, "export", "NOTM", message="export step was not requested; the drill is incomplete")
    else:
        out_blend = work / "drill.blend"
        try:
            res = exportcmd.export_blender(carc, entry_ref, out_blend, fps=DRILL_FPS, blender=blender,
                                           mjbx_bin=mjbx_bin, timeout=timeout)
            ev = rq_gates.overall(res.doc)
            if res.receipt_path is not None and res.receipt_path.is_file():
                receipt_sha = ids.sha256_file(res.receipt_path)
            _step(steps, "export", "PASS" if ev in ("PASS", "WARN") and out_blend.is_file() else ev,
                  verdict=ev)
        except ArchiveError as e:
            kind = "NOTM" if isinstance(e, IOFailure) else "FAIL"
            _step(steps, "export", kind, message=str(e)[:160])
    return _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait)


def _overall(steps: list[dict]) -> str:
    st = [s["status"] for s in steps]
    if any(s == "FAIL" for s in st):
        return "FAIL"
    if any(s != "PASS" for s in st) or len({s["step"] for s in steps}) < 6:
        return "NOTM"
    return "PASS"


def _finish(arc, remote, steps, clone_s, lfs_bytes, verify_verdict, receipt_sha, lock_wait) -> dict:
    verdict = _overall(steps)
    doc = {"schema": SCHEMA, "remote": remote_label(remote), "clone_s": repr(round(clone_s, 3)),
           "lfs_bytes": lfs_bytes if lfs_bytes is not None else 0, "verify": verify_verdict or "NOTM",
           "export_receipt_sha256": receipt_sha, "verdict": verdict, "steps": steps}
    body = (json.dumps(doc, sort_keys=True, indent=1) + "\n").encode("ascii")
    with arc.lock(lock_wait):
        arc.clean_partials()
        sha = arc.store.put(body, "json", label="drill document")
        arc.append("drill", {"result": sha, "verdict": verdict})
    detail = {"remote": doc["remote"], "steps": steps, "lfs_bytes": doc["lfs_bytes"], "drill_object": sha}
    status = {"PASS": "PASS", "FAIL": "FAIL"}.get(verdict, "NOTM")
    gate = rq_gates.make_gate("AR30", "restore drill", status, verdict, "PASS", None, detail)
    return rq_gates.make_result(TOOL, __version__, [gate])
