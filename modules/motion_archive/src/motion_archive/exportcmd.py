"""``export --blender``: one archived motion (or take) -> a texture-free ``.blend``, built and checked in ONE
Blender process under ONE GPU lock acquisition (when a lock is configured).

Flow: resolve the entry and its observation (AR04, AR05, AR17, AR39) -> resample the L1 motion to the requested
rational frame rate and write the ``physanim-clip`` rev 1 intermediate (``intermediate.py``) -> take the GPU lock
once (opt-in; see below) -> start Blender once (``archive_export.py``: empty file, texture-free rig, keys, read-back
through ``export_clip``, measurements) -> gates AR20-AR29 and AR31 from those measurements -> the ``.blend`` moves
to its place only when no gate failed (AR27) -> receipt (a ``gate-result/1`` document).

GPU lock mapping (PR #75, the lock is OFF by default): a lock folder that is configured (``--lock DIR``,
``RENDER_QA_GPU_LOCK`` or ``paths.gpu_lock``) is taken once for the whole export, or honoured when an ancestor holds
it (``held_by_ancestor``); a configured folder that cannot be used exits 3, a lock not acquired within
``lock_max_wait`` exits 75. With nothing configured the export runs unlocked. The mode (``held``, ``inherited``,
``off``) is recorded in the receipt.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from render_qa import gates as rq_gates

from . import __version__, catalog, ids, intermediate
from .archive import Archive
from .errors import EXIT_FAIL, EXIT_OK, GateFailure, IOFailure, LockTimeout, UsageError
from .l1 import L1Invalid, load_l1
from .store import is_pointer, replace_with_retry
from .timebase import Fps, resample

TOOL = "motion-archive export"
FAULT_ENV = "MOTION_ARCHIVE_EXPORT_FAULTS"
SCRIPTS_ENV = "MOTION_ARCHIVE_BLENDER_SCRIPTS"
MJBX_ENV = "MJBX_BLENDER_BIN"
DEFAULT_LOCK_MAX_WAIT_S = 600.0
DEFAULT_TIMEOUT_S = 240.0
ULP_BUDGET = 4.0                       # AR23: 4 ulp of float32
TIME_BUDGET_S = 1e-4                   # AR28
WHITELIST = ("armatures", "objects", "meshes", "actions", "collections", "scenes", "screens", "workspaces",
             "window_managers")
SCRIPT_FILES = {"build_rig": "rig.py", "apply_clip": "apply_clip.py", "export_clip": "export_clip.py",
                "archive_export": "archive_export.py"}
SUPPORT_FILES = {"bridge": "bridge.py", "fcurves": "fcurves.py", "transfer": "transfer.py"}
GATE_NAMES = {
    "AR04": "referenced objects exist", "AR05": "objects materialized", "AR17": "observations agree",
    "AR20": "blender run succeeded", "AR21": "blender fps equals requested fraction",
    "AR22": "frame range equals resampled count", "AR23": "round-trip pose error within float32 budget",
    "AR24": "scene id types on the whitelist", "AR25": "bones equal model joints", "AR26": "events become markers",
    "AR27": "output written atomically", "AR28": "blender time deviation", "AR29": "physanim verify passes",
    "AR31": "no clamped samples", "AR39": "binding has a recorded choice"}
_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)[^\s\"'<>|]*")


def _g(gid, status, value=None, threshold=None, detail=None):
    return rq_gates.make_gate(gid, GATE_NAMES[gid], status, value, threshold, None, detail)


def _clean(text: str, limit: int = 600) -> str:
    """Text for a gate document: no paths, ASCII only, short."""
    t = _PATH_RE.sub("<path>", str(text))
    t = t.encode("ascii", "replace").decode("ascii")
    return t[-limit:]


@dataclass
class ExportResult:
    exit_code: int
    doc: dict
    out_path: Path | None = None
    receipt_path: Path | None = None
    lock_mode: str = "off"
    blender_runs: int = 0
    lock_acquisitions: int = 0
    lock_wait_s: float = 0.0
    work: Path | None = None
    notes: list = field(default_factory=list)


class _NotMeasured(Exception):
    def __init__(self, gate, msg):
        super().__init__(msg)
        self.gate, self.msg = gate, msg


# ------------------------------------------------------------------------------------------------ environment
def blender_scripts_dir() -> Path:
    """The folder of the ``mjbx_blender`` package: ``$MOTION_ARCHIVE_BLENDER_SCRIPTS`` or, in a checkout of the
    engine repository, ``modules/mjbx/blender/mjbx_blender``. There is no other search."""
    v = os.environ.get(SCRIPTS_ENV, "").strip()
    if v:
        p = Path(v)
    else:
        p = None
        for up in Path(__file__).resolve().parents:
            cand = up / "modules" / "mjbx" / "blender" / "mjbx_blender"
            if cand.is_dir():
                p = cand
                break
        if p is None:
            raise IOFailure(f"the Blender scripts were not found: set ${SCRIPTS_ENV} to the mjbx_blender folder")
    if not (p / "archive_export.py").is_file():
        raise IOFailure("the Blender scripts folder has no archive_export.py")
    return p


def script_hashes(folder: Path) -> dict:
    out: dict[str, Any] = {k: ids.sha256_file(folder / f) for k, f in SCRIPT_FILES.items()}
    rp = folder / "render_preview.py"
    out["render_preview"] = ids.sha256_file(rp) if rp.is_file() else None     # the preview renderer (A6)
    out["support"] = {k: ids.sha256_file(folder / f) for k, f in SUPPORT_FILES.items()}
    return out


def engine_info() -> dict:
    """``{commit, dirty}`` of the engine checkout this package runs from; null with a reason outside a checkout."""
    here = Path(__file__).resolve().parent

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None, "reason": "not a git checkout"}
    return {"commit": commit, "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _resolve_tools(blender, mjbx_bin):
    from render_qa import blender_run
    try:
        exe = blender_run.resolve_blender(blender)
    except blender_run.BlenderNotFound as e:
        raise IOFailure(str(e)) from None
    if not exe:
        raise IOFailure("Blender not found: pass --blender, set $RENDER_QA_BLENDER or put blender on PATH")
    mb = mjbx_bin or os.environ.get(MJBX_ENV, "")
    if not mb or not Path(mb).is_file():
        raise IOFailure(f"the mjbx-blender executable was not found: pass --mjbx-bin or set ${MJBX_ENV}")
    return exe, str(mb)


# ------------------------------------------------------------------------------------------------ resolution
def _observation(st: catalog.EntryState, obs: str | None) -> dict:
    cands = st.observations
    if obs:
        m = [o for o in cands if o["event_id"].startswith(obs)]
        if len(m) != 1:
            raise UsageError("--obs does not name exactly one observation of this entry")
        return m[0]
    layers = [(o["entry"]["layers"].get("L0"), o["entry"]["layers"].get("L2")) for o in cands]
    if any(x != layers[0] for x in layers[1:]):
        raise UsageError("AR17: the observations of this entry disagree on L0 or L2; pass --obs with one observation id")
    return cands[-1]


def _read_object(arc: Archive, ref: str, what: str) -> tuple[bytes, Path]:
    p = arc.store.find_ref(ref)
    if p is None:
        raise GateFailure(f"AR04: the {what} object is missing")
    data = p.read_bytes()
    if is_pointer(data):
        raise _NotMeasured("AR05", f"the {what} object is an LFS pointer; run git lfs pull")
    if ids.sha256_bytes(data) != ref[7:]:
        raise GateFailure(f"AR04: the {what} object does not match its name")
    return data, p


def _children_of_take(f: catalog.Fold, take_id: str) -> list[catalog.EntryState]:
    out = []
    for st in f.entries.values():
        if st.kind != "motion" or not st.observations:
            continue
        t = st.latest["entry"].get("take")
        if isinstance(t, dict) and t.get("id") == take_id:
            out.append(st)
    return sorted(out, key=lambda s: (s.latest["entry"]["take"]["label"], s.id))


def _label(s: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_-]", "_", s)
    return out[:40] or "char"


AR39_AUTHENTICITY = ("valid, effective, confirmed select event (terminal or decisions-file confirmation); "
                     "no signature is used, by owner decision of 2026-11-30")


def _check_binding(f: catalog.Fold, st: catalog.EntryState, video: str, slot: str) -> dict | None:
    # one effective select per video and slot: two of them are a conflict, the binding is refused (AR33 FAILs too)
    if sum(1 for e in f.effective_events("select") if (e["video"], e["slot"]) == (video, slot)) > 1:
        return None
    for eid in sorted(st.selected_in):
        e = f.events[eid]
        if e["video"] == video and e["slot"] == slot and eid not in f.problems and eid in f.effective:
            return {"video": video, "slot": slot, "select_event": eid}
    return None


# ------------------------------------------------------------------------------------------------ preparation
def _prepare_character(arc: Archive, st: catalog.EntryState, obs_ev: dict, label: str, work: Path, fps: Fps,
                       site_arg: str | None) -> dict:
    en = obs_ev["entry"]
    lay = en["layers"]
    if not lay.get("L1") or not lay.get("L0"):
        raise GateFailure("AR04: the entry has no L1 motion or no model")
    _l1_bytes, l1_path = _read_object(arc, lay["L1"]["object"], "L1 motion")
    model_bytes, _ = _read_object(arc, lay["L0"]["model"], "model")
    try:
        info = load_l1(l1_path)
    except L1Invalid as e:
        raise UsageError("AR14: " + "; ".join(e.errors[:4])) from None
    rig_derived = False
    if lay.get("L2") and lay["L2"].get("rig"):
        rig_bytes, _ = _read_object(arc, lay["L2"]["rig"], "rig")
        rig = json.loads(rig_bytes)
    else:
        try:
            from physanim.model import dump_rig, load_model
        except ImportError:
            raise IOFailure("the entry has no stored rig and physanim/mujoco is not importable to derive one") from None
        rig = dump_rig(load_model(model_bytes.decode("utf-8")), source="")
        rig_derived = True
    events: list = []
    if lay.get("L2") and lay["L2"].get("events"):
        eb, _ = _read_object(arc, lay["L2"]["events"], "events")
        doc = json.loads(eb)
        events = doc.get("events", []) if isinstance(doc, dict) else doc
    hinges = intermediate.hinges_of(rig)
    if sorted(h["name"] for h in hinges) != sorted(info.joint_names):
        raise UsageError("the rig hinges and the joint names of the L1 clip differ")
    rs = resample(info, fps)
    left, right, named = intermediate.foot_flags(rs.contact_flags, rs.contact_names, rs.frame_count)
    site = site_arg
    if site is None:
        sites = sorted(s["name"] for s in rig.get("sites", []))
        site = sites[0] if sites else None
    arrays = intermediate.build_arrays(rs, rig, flags=(left, right), site=site)
    markers, dropped = intermediate.events_to_markers(events, info.tick_start, fps, rs.frame_count)
    cdir = work / label
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "model.xml").write_bytes(model_bytes)
    rig_path = cdir / "rig.json"
    rig_path.write_text(json.dumps(rig, sort_keys=True), encoding="utf-8", newline="\n")
    clip_path, _ = intermediate.write(cdir / "in" / f"{label}.npz", arrays, name=label, site=site, markers=markers,
                                      meta={"entry": st.id, "fps_num": fps.num, "fps_den": fps.den})
    oor: dict[str, int] = {}
    q = np.asarray(rs.qpos, np.float64)
    for j in rig["joints"]:
        if j.get("type") != "hinge":
            continue
        lo, hi = (float(x) for x in j["range"])
        v = q[:, int(j["qposadr"])]
        c = int(((v < lo - 1e-6) | (v > hi + 1e-6)).sum())
        if c:
            oor[j["name"]] = c
    return {"label": label, "entry_id": st.id, "obs_id": obs_ev["event_id"], "dir": cdir, "rig_path": rig_path,
            "clip_path": clip_path, "model_path": cdir / "model.xml", "n": rs.frame_count, "site": site,
            "hinges": [h["name"] for h in hinges], "markers": markers, "events_total": len(events),
            "events_dropped": dropped, "source_out_of_range": oor, "qpos": np.asarray(rs.qpos, np.float64), "rig_derived": rig_derived,
            "foot_flags_named": named,
            "resample": {"method": rs.method, "max_abs_acc": rs.max_abs_acc, "bound_m": rs.bound_m}}


# ------------------------------------------------------------------------------------------------ gates
def _worst(statuses):
    for s in ("FAIL", "NOTM", "WARN", "PASS", "SKIP"):
        if s in statuses:
            return s
    return "SKIP"


def _not_measured(reason: str, gids) -> list[dict]:
    return [_g(g, "NOTM", None, None, {"message": reason}) for g in gids]


def _load_exported(char_dir: Path, label: str):
    npz = char_dir / "export" / f"{label}.npz"
    js = npz.with_suffix(".json")
    if not npz.is_file():
        return None
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {}
    return arrays, meta


def _array_sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def _verify_physanim(prep: dict, exported, site: str | None) -> dict:
    try:
        from physanim.model import load_model
        from physanim.verify import verify
    except ImportError:
        return {"status": "NOTM", "message": "physanim and mujoco are not importable"}
    arrays, meta = exported
    clip = dict(arrays)
    clip["_meta"] = meta
    m = load_model(prep["model_path"].read_text(encoding="utf-8"))
    rep = verify(m, clip, site=site, keys={"qpos": prep["qpos"].tolist()})
    return {"status": "PASS" if rep["result"] == "PASS" else "FAIL", "checks": rep["checks"],
            "site_world_err_max_mm": rep.get("site_world_err_max_mm"),
            "keys_vs_clip_qpos_max": rep.get("keys_vs_clip_qpos_max"), "missing_joints": rep["missing_joints"],
            "joints_out_of_range": rep["joints_out_of_range"], "format_problems": rep["format_problems"]}


def evaluate(meas: dict | None, preps: list[dict], fps: Fps, *, rc: int | None, timed_out: bool, stderr: str,
             take: bool, materials: str = "none") -> tuple[list[dict], dict]:
    """The AR20-AR29 and AR31 gates (AR27 is decided when the file is placed). Returns ``(gates, readback)``."""
    rest = ["AR21", "AR22", "AR23", "AR24", "AR25", "AR26", "AR28", "AR29", "AR31"]
    gates: list[dict] = []
    if timed_out:
        return [_g("AR20", "NOTM", None, None, {"message": "Blender timed out; the process tree was ended"}),
                *_not_measured("Blender did not finish", rest)], {}
    if rc != 0 or meas is None:
        return [_g("AR20", "FAIL", rc, "== 0", {"stderr_tail": _clean(stderr)}),
                *_not_measured("Blender did not succeed", rest)], {}
    gates.append(_g("AR20", "PASS", 0, "== 0", {"blender": meas.get("blender")}))
    chars = meas["characters"]
    final = meas["final"]
    by_label = {c["label"]: c for c in chars}
    # a take: the delivered (assembled) file is measured again in the same Blender process
    fin = {c["label"]: c for c in final.get("characters", []) if "pose" in c} if take else {}
    bad_fin = [p["label"] for p in preps if take and p["label"] not in fin]
    fchars = [fin[p["label"]] for p in preps if p["label"] in fin]
    # AR21 / AR22 / AR28: the scene of every character, and the final scene of a take
    bad21, bad22, bad28, worst28 = [], [], [], 0.0
    for p in preps:
        c = by_label.get(p["label"])
        if c is None:
            bad22.append({"label": p["label"], "problem": "no measurement"})
            continue
        sc = c["snapshot"]["scene"]
        try:
            got, _approx = Fps.from_blender(sc["fps"], sc["fps_base"])
        except UsageError as e:
            bad21.append({"label": p["label"], "problem": _clean(str(e), 120)})
        else:
            if got != fps:
                bad21.append({"label": p["label"], "read": got.to_str(), "wanted": fps.to_str()})
        span = sc["frame_end"] - sc["frame_start"] + 1
        keys = c["pose"]["key_counts"]
        if span != p["n"] or keys["min"] != p["n"] or keys["max"] != p["n"] or c["export"]["samples"] != p["n"]:
            bad22.append({"label": p["label"], "range": span, "expected": p["n"], "keys": keys,
                          "exported": c["export"]["samples"]})
        if take and p["label"] in fin:
            fk = fin[p["label"]]["pose"]["key_counts"]
            if fk["min"] != p["n"] or fk["max"] != p["n"]:
                bad22.append({"label": p["label"], "problem": "assembled file key count", "keys": fk, "expected": p["n"]})
        steps = sc["frame_end"] - sc["frame_start"]
        dev = abs(steps * float(sc["fps_base"]) / float(sc["fps"]) - steps * fps.den / fps.num)
        worst28 = max(worst28, dev)
        if dev > TIME_BUDGET_S:
            bad28.append({"label": p["label"], "deviation_s": dev})
    if take:
        fs = final["scene"]
        try:
            got, _a = Fps.from_blender(fs["fps"], fs["fps_base"])
            if got != fps:
                bad21.append({"label": "(take scene)", "read": got.to_str(), "wanted": fps.to_str()})
        except UsageError:
            bad21.append({"label": "(take scene)", "problem": "fps_base is not a simple fraction"})
    gates.append(_g("AR21", "FAIL" if bad21 else "PASS", fps.to_str(), f"== {fps.to_str()}", {"bad": bad21}))
    gates.append(_g("AR22", "FAIL" if bad22 else "PASS", len(bad22), "== 0",
                    {"expected": {p["label"]: p["n"] for p in preps}, "bad": bad22}))
    # AR23: F-curve values, matrix_basis, and the pose after the range constraints, against the planned values
    parts = {"fcurve_ulp": 0.0, "basis_eps32": 0.0, "post_eps32": 0.0}
    for c in chars + fchars:
        ps = c["pose"]
        parts["fcurve_ulp"] = max(parts["fcurve_ulp"], ps["fcurve"]["max_ulp"])
        parts["basis_eps32"] = max(parts["basis_eps32"], ps["basis"]["max_eps32"])
        parts["post_eps32"] = max(parts["post_eps32"], ps["post"]["max_eps32"])
    worst = max(parts.values())
    ar23_bad = worst > ULP_BUDGET or bool(bad_fin)
    gates.append(_g("AR23", "FAIL" if ar23_bad else "PASS", round(worst, 3), f"<= {ULP_BUDGET:g} (float32 ulp)",
                    {**{k: round(v, 3) for k, v in parts.items()}, "assembled_file_measured": bool(take and not bad_fin),
                     "assembled_file_missing": bad_fin,
                     "worst_post": [c["pose"]["post"]["worst"] for c in chars][:3]}))
    # AR24: ID types
    counts = {k: v for k, v in final["ids"].items() if k != "all_ids"}
    bad24 = {k: v for k, v in counts.items() if v > 0 and k not in WHITELIST}
    gates.append(_g("AR24", "FAIL" if bad24 else "PASS", sum(bad24.values()), "== 0",
                    {"outside_whitelist": bad24, "armatures": counts.get("armatures"), "materials_mode": materials}))
    # AR25: bones = joints
    bad25 = []
    arms = final["armatures"]
    if len(arms) != len(preps):
        bad25.append({"problem": "armature count", "armatures": len(arms), "characters": len(preps)})
    for p in preps:
        exp = set(p["hinges"]) | {"root"}
        match = [a for a in arms if a["label"] == p["label"]]
        if len(match) != 1:
            bad25.append({"label": p["label"], "problem": "no unique armature"})
            continue
        got = set(match[0]["bones"])
        if got != exp:
            bad25.append({"label": p["label"], "missing": sorted(exp - got), "extra": sorted(got - exp)})
    ball = bool(final.get("has_ball"))
    if take and not ball:
        bad25.append({"problem": "the take has no ball object"})
    gates.append(_g("AR25", "FAIL" if bad25 else "PASS", len(bad25), "== 0",
                    {"characters": len(preps), "bones_expected": {p["label"]: len(p["hinges"]) + 1 for p in preps},
                     "ball": ball if take else None, "bad": bad25}))
    # AR26: events -> markers
    total_ev = sum(p["events_total"] for p in preps)
    if total_ev == 0:
        gates.append(_g("AR26", "SKIP", 0, None, {"message": "the entry has no events"}))
    else:
        want = sorted((f"{p['label']}:{m['name']}" if take else m["name"], m["frame"]) for p in preps for m in p["markers"])
        got = sorted((m["name"], m["frame"]) for m in final["markers"])
        dropped = sum(p["events_dropped"] for p in preps)
        st = "FAIL" if want != got else ("WARN" if dropped else "PASS")
        gates.append(_g("AR26", st, len(got), f"== {len(want)}",
                        {"expected": len(want), "events": total_ev, "dropped_outside_clip": dropped,
                         "missing": [list(x) for x in sorted(set(want) - set(got))][:8],
                         "extra": [list(x) for x in sorted(set(got) - set(want))][:8]}))
    gates.append(_g("AR28", "FAIL" if bad28 else "PASS", f"{worst28:.3g}", f"<= {TIME_BUDGET_S:g} s", {"bad": bad28}))
    # AR29 / AR31 and the read-back hashes
    readback: dict[str, str] = {}
    v_status, v_detail, clamped_total, clamped_detail, unread = [], {}, 0, {}, []
    clamp_eps = max((c["pose"]["clamp"]["max_eps32"] for c in chars + fchars), default=0.0)
    src_oor = {p["label"]: p["source_out_of_range"] for p in preps if p["source_out_of_range"]}
    for p in preps:
        ex = _load_exported(p["dir"], p["label"])
        if ex is None:
            unread.append(p["label"])
            continue
        arrays, meta = ex
        for k in sorted(arrays):
            readback[f"{p['label']}.{k}" if take else k] = _array_sha(arrays[k])
        r = _verify_physanim(p, ex, p["site"])
        v_status.append(r["status"])
        v_detail[p["label"]] = {k: v for k, v in r.items() if k != "status"}
        cs = meta.get("clamped_samples")
        if cs is None:
            unread.append(p["label"])
        else:
            n_cl = sum(int(v) for v in cs.values())
            clamped_total += n_cl
            if n_cl:
                clamped_detail[p["label"]] = cs
    if unread and not v_status:
        gates.append(_g("AR29", "NOTM", None, None, {"message": "no read-back clip was found", "characters": unread}))
        gates.append(_g("AR31", "NOTM", None, None, {"message": "no read-back clip was found"}))
    else:
        if unread:
            v_status.append("NOTM")
        gates.append(_g("AR29", _worst(v_status), len(v_status), "result PASS",
                        {"tolerance_mm": 1.0, "characters": v_detail, "unread": unread}))
        bad31 = bool(clamped_total or src_oor or clamp_eps > ULP_BUDGET)
        gates.append(_g("AR31", "FAIL" if bad31 else ("NOTM" if unread else "PASS"),
                        clamped_total + sum(sum(v.values()) for v in src_oor.values()), "== 0",
                        {"clamped": clamped_detail, "pose_after_constraint_vs_matrix_basis_eps32": round(clamp_eps, 3),
                         "source_out_of_range": src_oor, "unread": unread}))
    return gates, readback


def _doc(gates: list[dict]) -> dict:
    return rq_gates.make_result(TOOL, __version__, sorted(gates, key=lambda g: g["id"]), {})


def _place(built: Path, out: Path) -> str:
    """Copy ``built`` next to ``out`` under a temporary name, check the hash, rename. Returns the sha256."""
    want = ids.sha256_file(built)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{secrets.token_hex(4)}.partial"
    try:
        shutil.copyfile(built, tmp)
        if ids.sha256_file(tmp) != want:
            raise IOFailure("the output changed while it was being copied")
        replace_with_retry(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return want


# ------------------------------------------------------------------------------------------------ run
def export_blender(arc: Archive, ref: str, out_path: str | Path, **kw) -> ExportResult:
    """``export --blender``. Whenever the run does not end with exit 0 (also on usage, I/O and lock errors), an
    earlier output of the same name is renamed to ``.stale`` so that it cannot look current."""
    def stale() -> None:
        o = Path(out_path)
        if o.is_file():
            os.replace(o, str(o) + ".stale")
    try:
        res = _export_blender(arc, ref, out_path, **kw)
    except BaseException:
        stale()
        raise
    if res.exit_code != EXIT_OK:
        stale()
    return res


def _export_blender(arc: Archive, ref: str, out_path: str | Path, *, fps: str | None = None, obs: str | None = None,
                   for_video: str | None = None, slot: str | None = None, lock: str | None = None,
                   lock_max_wait: float = DEFAULT_LOCK_MAX_WAIT_S, blender: str | None = None,
                   mjbx_bin: str | None = None, timeout: float = DEFAULT_TIMEOUT_S, site: str | None = None,
                   work_dir: str | Path | None = None, keep_work: bool = False, materials: str = "none",
                   faults: dict | None = None) -> ExportResult:
    from render_qa import blender_run
    from render_qa.config import LockSetupError
    from render_qa.gpu_lock import gpu_lock, gpu_lock_dir, held_by_ancestor

    if faults and os.environ.get(FAULT_ENV) != "1":
        raise UsageError(f"fault injection is only for the acceptance mutants and needs ${FAULT_ENV}=1")
    if materials not in ("none", "rgba"):
        raise UsageError("materials must be none or rgba")
    if bool(for_video) != bool(slot):
        raise UsageError("--for-video and --slot go together")
    fps_obj = Fps.parse(fps) if fps else Fps.parse(arc.cfg.default_fps)
    f = arc.fold()
    try:
        st = f.resolve(ref)
    except catalog.AmbiguousRef as e:
        raise UsageError(f"{len(e.ids)} entries match; use an id") from None
    if st is None:
        raise GateFailure("no such entry")
    gates: list[dict] = []
    bound: Any = "unbound"
    if for_video:                          # no binding without a recorded choice, and no Blender run either
        bound = _check_binding(f, st, for_video, slot)
        if bound is None:
            gates.append(_g("AR39", "FAIL", 0, ">= 1 valid select",
                            {"video": for_video, "slot": slot, "selected_in": len(st.selected_in)}))
            return ExportResult(EXIT_FAIL, _doc(gates))
        from . import binding as _binding
        gall = _binding._grid_refusals(arc, f, [f.events[bound["select_event"]]], with_warn=True)
        gb = [b for b in gall if b["status"] != "WARN"]
        if gb:                                         # the grid behind the choice does not match its preview event
            worst = "FAIL" if gb[0]["status"] == "FAIL" else "NOTM"
            gates.append(_g("AR39", worst, 1, ">= 1 valid select", {**bound, "previews": gb}))
            return ExportResult(EXIT_FAIL, _doc(gates))
        gates.append(_g("AR39", "WARN" if gall else "PASS", 1, ">= 1 valid select",
                        {**bound, "authenticity": AR39_AUTHENTICITY, **({"grid_warnings": gall} if gall else {})}))
    if st.kind == "take":
        members = _children_of_take(f, st.id)
        if not members:
            raise GateFailure("this take has no extracted motions in the archive")
    elif st.kind in ("motion", "reference"):
        members = [st]
    else:
        raise UsageError("this entry kind cannot be exported")
    out = Path(out_path)
    work_owned = work_dir is None
    work = Path(tempfile.mkdtemp(prefix="motion-export-")) if work_dir is None else Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    preps: list[dict] = []
    try:
        # --- objects, observations, intermediates (no Blender yet) ----------------------------------------
        try:
            labels: set[str] = set()
            for m in members:
                ob = _observation(m, obs if st.kind != "take" else None)
                if m.latest["entry"]["objects"] == "deferred":
                    raise _NotMeasured("AR04", "objects deferred: the motion is in the catalog but its objects were not uploaded")
                label = _label(m.latest["entry"]["take"]["label"] if st.kind == "take" else st.id)
                if label in labels:
                    raise UsageError("two characters of the take share a label")
                labels.add(label)
                preps.append(_prepare_character(arc, m, ob, label, work, fps_obj, site))
        except _NotMeasured as e:
            gates.append(_g(e.gate, "NOTM", None, None, {"message": e.msg}))
            return ExportResult(EXIT_FAIL, _doc(gates))
        except GateFailure as e:
            msg = str(e)
            gid = msg[:4] if re.match(r"AR\d\d:", msg) else "AR04"
            gates.append(_g(gid if gid in GATE_NAMES else "AR04", "FAIL", None, None, {"message": _clean(msg)}))
            return ExportResult(EXIT_FAIL, _doc(gates))
        exe, mbin = _resolve_tools(blender, mjbx_bin)           # cheap checks first: usage errors say 2, not 3
        scripts = blender_scripts_dir()
        gates.append(_g("AR04", "PASS", 0, "== 0", {"objects_read": len(preps)}))
        gates.append(_g("AR05", "PASS", 0, "== 0", {}))
        if len(members[0].observations) > 1 or obs:
            gates.append(_g("AR17", "PASS", 0, "== 0", {"obs": preps[0]["obs_id"][:12]}))
        # --- the one lock, the one Blender process ----------------------------------------------------------
        req = {"schema": "export-request/1", "bin": mbin, "fps": fps_obj.to_dict(), "materials": materials,
               "take": st.kind == "take", "out_blend": str(work / "out.blend"),
               "characters": [{"label": p["label"], "rig": str(p["rig_path"]), "clip": str(p["clip_path"]),
                               "work": str(p["dir"] / "apply"), "export_dir": str(p["dir"] / "export"),
                               "export_work": str(p["dir"] / "export_work"), "site": p["site"]} for p in preps]}
        if faults:
            req["faults"] = faults
        (work / "request.json").write_text(json.dumps(req), encoding="utf-8", newline="\n")
        meas_path = work / "measurements.json"
        try:
            lock_dir = Path(lock) if lock else gpu_lock_dir()
        except LockSetupError as e:
            raise IOFailure(e.message) from None
        inherited = bool(lock_dir is not None and held_by_ancestor(lock_dir))
        res = ExportResult(EXIT_OK, {}, out_path=out)
        t_lock = time.monotonic()
        try:
            with (contextlib.nullcontext(None) if inherited or lock_dir is None
                  else gpu_lock("motion-archive export", wait_s=min(1.0, max(lock_max_wait, 0.05)),
                                max_s=lock_max_wait, lock=lock_dir, required=True)) as lk:
                res.lock_wait_s = round(time.monotonic() - t_lock, 3)
                if lk is not None:
                    res.lock_acquisitions += 1
                res.lock_mode = "held" if lk is not None else ("inherited" if inherited else "off")
                res.blender_runs += 1
                br = blender_run.run_blender(
                    ["-P", str(scripts / "archive_export.py"), "--", str(work / "request.json"), str(meas_path)],
                    blender=exe, timeout=timeout, lock=lk, check_version=False)    # no --version probe: one process
        except LockSetupError as e:
            raise IOFailure(e.message) from None
        except blender_run.BlenderStartError as e:
            raise IOFailure(str(e)) from None
        except SystemExit as e:
            if isinstance(e.code, str):
                raise LockTimeout("the GPU lock was not acquired in time") from None
            raise
        meas = None
        if meas_path.is_file():
            try:
                meas = json.loads(meas_path.read_text(encoding="utf-8"))
            except ValueError:
                meas = None
        g2, readback = evaluate(meas, preps, fps_obj, rc=br.returncode, timed_out=br.timed_out,
                                stderr=br.stderr + br.stdout, take=st.kind == "take", materials=materials)
        for g in g2:
            if g["id"] == "AR20":
                g["detail"] = {**g["detail"], "lock": {"mode": res.lock_mode, "acquisitions": res.lock_acquisitions},
                               "blender_runs": res.blender_runs, "duration_s": round(br.duration_s, 2)}
        gates.extend(g2)
        built = work / "out.blend"
        blocked = [g for g in gates if g["status"] in ("FAIL", "NOTM")]
        blend_sha = None
        if not blocked and built.is_file():
            blend_sha = _place(built, out)
        if blend_sha is None:
            if out.is_file():                          # an earlier output must not look current
                os.replace(out, str(out) + ".stale")
            msg = ("Blender reported success but wrote no file" if not blocked
                   else "no output was written because a gate did not pass")
            gates.append(_g("AR27", "FAIL" if not blocked else "NOTM", None, None, {"message": msg}))
        else:
            ok = out.is_file() and out.stat().st_size > 0 and ids.sha256_file(out) == blend_sha
            receipt = {"entry_id": st.id, "obs_id": preps[0]["obs_id"], "fps": fps_obj.to_dict(),
                       "blend_sha256": blend_sha, "blender_version": (meas or {}).get("blender"),
                       "scripts": script_hashes(scripts), "engine": engine_info(), "readback_sha256": readback,
                       "resample": {p["label"]: p["resample"] for p in preps}, "bound": bound,
                       "observations": {p["label"]: {"entry_id": m.id, "obs_id": p["obs_id"]}
                                        for m, p in zip(members, preps)},
                       "lock": {"mode": res.lock_mode, "acquisitions": res.lock_acquisitions},
                       "lock_wait_s": res.lock_wait_s, "blender_runs": res.blender_runs, "characters": [p["label"] for p in preps],
                       "rig_derived": {p["label"]: p["rig_derived"] for p in preps},
                       "foot_flags_assigned": {p["label"]: p["foot_flags_named"] for p in preps}}
            if st.kind == "take":
                receipt["ball"] = "empty object; the ball track is not exported"
            gates.append(_g("AR27", "PASS" if ok else "FAIL", int(out.stat().st_size) if out.is_file() else 0,
                            "exists, non-empty, sha256 equals the receipt", receipt))
            if not ok and out.is_file():
                os.replace(out, str(out) + ".stale")
        res.doc = _doc(gates)
        res.exit_code = rq_gates.exit_code(res.doc)
        if res.exit_code == EXIT_OK:
            rp = Path(str(out) + ".receipt.json")
            rq_gates.write(rp, res.doc)
            res.receipt_path = rp
        return res
    finally:
        if work_owned and not keep_work:
            shutil.rmtree(work, ignore_errors=True)
