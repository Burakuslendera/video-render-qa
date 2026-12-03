"""Reference backend switch ``PHYSANIM_REF_BACKEND`` and the shadow comparison (package D9, milestones M1-M2).

The old Python reference code (natural / not-a-knot cubic spline, ``spline.py`` here and ``Reference`` in the studio)
stays the only active output. This module lets the Rust sampler ``mjbx-sample`` run next to it on the same inputs and
writes a comparison report. It never changes what the old code returns.

``PHYSANIM_REF_BACKEND``

* unset, ``""`` or ``"py"``: the old code only. No Rust import, no subprocess, no extra cost (the callers test the
  string and do nothing else). This is the default and it does not change in M1-M2.
* ``"shadow"``: the old code is the output; the Rust sampler runs on copies of the inputs and a report is written.
  A missing binary, a timeout or a ``SampleError`` is an explicit ``NOTM`` / ``FAIL`` row, never a silent pass.
* ``"rust"``: opt-in A/B diagnosis, for scratch output only (``PHYSANIM_REF_SHADOW_OUT`` names the scratch folder).
  What a caller does with it is the caller's business; here it is the same comparison.
* any other value: ``ValueError`` at once (there is no silent fallback).

``PHYSANIM_REF_TANGENT`` is explicit whenever the backend is not ``py``: one of ``bessel``, ``pchip``, ``akima``,
``qvel`` (needs recorded key velocities), a comma list, or ``all`` (= ``bessel,pchip,akima``). Every rule is
reported separately.

``MJBX_BIN`` names the ``mjbx`` executable (``mjbx sample``). There is no search of ``PATH`` and no default. The
call goes through one function, :func:`call_sample`; the planned PyO3 wheel (package D6) replaces only that function.

Report: ``shadow-ref/1`` (this module) holding one ``gate-result/1`` document per tangent rule. Ids ``SH01``-``SH11``.
Nothing that was not measured is a pass: a gate that could not be measured is ``NOTM``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENV_BACKEND = "PHYSANIM_REF_BACKEND"
ENV_TANGENT = "PHYSANIM_REF_TANGENT"
ENV_OUT = "PHYSANIM_REF_SHADOW_OUT"
ENV_BIN = "MJBX_BIN"

MODES = ("py", "shadow", "rust")
RULES = ("bessel", "pchip", "akima", "qvel")
ALL_RULES = ("bessel", "pchip", "akima")      # what ``all`` expands to (qvel needs recorded velocities)

SCHEMA = "gate-result/1"
REPORT_SCHEMA = "shadow-ref/1"
TOOL = "physanim.ref_backend"
TOOL_VERSION = "0.1.0"
PASS, FAIL, WARN, SKIP, NOTM, INFO = "PASS", "FAIL", "WARN", "SKIP", "NOTM", "INFO"

RATE_HZ = 600
DT = 1.0 / RATE_HZ
DT_TOL = 1e-12
UNIT_TOL = 1e-6                 # |norm - 1| of a quaternion (Reference600.UNIT_TOL)
KEY_POS_TOL = 1e-12             # m
KEY_ANG_TOL = 1e-12             # rad (hinges and root rotation at a key)
C0_TOL = 1e-12                  # mjbx-sample tests/properties.rs
C1_TOL = 1e-9
SPAN_TOL = 1e-12
WARN_ROOT_POS_MM = 15.0         # provisional [T]
WARN_ROOT_QUAT_DEG = 2.0
WARN_HINGE_DEG = 3.0
KINK_DV_LIMIT = 0.3             # m/s, kinks.DV_FAIL_ABOVE
KINK_SPIKE_LIMIT = 0.5          # m/s, kinks.SPIKE_FAIL_ABOVE
CLI_MS_LIMIT = 500.0            # one process start per clip
SELF_COMPARE_EPS = 1e-9         # mm / deg: agreement this close on a curved clip means the same curve, not two methods
UNBOUNDED = 1.0e9               # stands for a hinge without a range (JSON has no infinity; 1e9 rad never clamps)
SAMPLE_TIMEOUT_S = 300.0


class RustUnavailable(RuntimeError):
    """The Rust sampler could not be run at all (no binary, cannot start, timeout, I/O or internal error)."""


class SampleFailed(RuntimeError):
    """The Rust sampler ran and refused the request (``SampleError``) or the request is not valid JSON for it."""


# ------------------------------------------------------------------------------------------- environment

def _env(environ):
    return os.environ if environ is None else environ


def backend_mode(environ=None) -> str:
    """``py`` (unset, empty or ``py``), ``shadow`` or ``rust``. Anything else is a ``ValueError``."""
    v = _env(environ).get(ENV_BACKEND)
    if v is None or v == "" or v == "py":
        return "py"
    if v in ("shadow", "rust"):
        return v
    raise ValueError(f"{ENV_BACKEND}={v!r} is not one of 'py' (or unset), 'shadow', 'rust'; there is no fallback")


def tangent_rules(environ=None, mode: str | None = None) -> list[str]:
    """The tangent rules to run, from ``PHYSANIM_REF_TANGENT`` (required, no default). ``rust`` takes exactly one."""
    mode = backend_mode(environ) if mode is None else mode
    v = _env(environ).get(ENV_TANGENT)
    if v is None or v.strip() == "":
        raise ValueError(f"{ENV_TANGENT} must be set explicitly when {ENV_BACKEND} is {mode!r} "
                         f"(one of {', '.join(RULES)}, a comma list, or 'all')")
    names = list(ALL_RULES) if v.strip() == "all" else [s.strip() for s in v.split(",")]
    for s in names:
        if s not in RULES:
            raise ValueError(f"{ENV_TANGENT}: unknown tangent rule {s!r} (known: {', '.join(RULES)}, all)")
    if len(set(names)) != len(names):
        raise ValueError(f"{ENV_TANGENT}: a rule is listed twice: {v!r}")
    if mode == "rust" and len(names) != 1:
        raise ValueError(f"{ENV_TANGENT}: the 'rust' backend takes exactly one rule, got {v!r}")
    return names


def scratch_out(environ=None, required: bool = False) -> Path | None:
    """The scratch folder ``PHYSANIM_REF_SHADOW_OUT`` (created on demand by the writer), or ``None``."""
    v = _env(environ).get(ENV_OUT)
    if v is None or v == "":
        if required:
            raise ValueError(f"{ENV_OUT} must name a scratch folder for this backend mode")
        return None
    return Path(v)


# ------------------------------------------------------------------------------------------- calling the sampler

def call_sample(request: dict, *, environ=None, timeout_s: float = SAMPLE_TIMEOUT_S, run=subprocess.run):
    """Run ``mjbx sample`` on ``request`` (a ``SampleRequest`` as a dict). Returns ``(sampled_dict, wall_seconds)``.

    The only place that talks to the Rust sampler: the PyO3 wheel of package D6 replaces this function.
    Raises :class:`RustUnavailable` (no ``MJBX_BIN``, not a file, cannot start, timeout, exit code other than 0 / 1)
    or :class:`SampleFailed` (exit code 1: the sampler refused the request; its message is the exception text)."""
    exe = _env(environ).get(ENV_BIN)
    if not exe:
        raise RustUnavailable(f"{ENV_BIN} is not set (no mjbx executable to run)")
    if not Path(exe).is_file():
        raise RustUnavailable(f"{ENV_BIN} does not name a file: {exe}")
    with tempfile.TemporaryDirectory(prefix="physanim-ref-") as tmp:
        req_path, out_path = Path(tmp) / "request.json", Path(tmp) / "sampled.json"
        req_path.write_text(json.dumps(request), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t = time.perf_counter()
        try:
            p = run([exe, "sample", str(req_path), "--out", str(out_path)], capture_output=True, text=True,
                    timeout=timeout_s, creationflags=flags, check=False)
        except subprocess.TimeoutExpired as e:
            raise RustUnavailable(f"mjbx sample timed out after {timeout_s} s") from e
        except OSError as e:
            raise RustUnavailable(f"cannot start {exe}: {e}") from e
        wall = time.perf_counter() - t
        if p.returncode == 1:
            raise SampleFailed((p.stderr or "").strip() or "mjbx sample exited with 1")
        if p.returncode != 0:
            raise RustUnavailable(f"mjbx sample exited with {p.returncode}: {(p.stderr or '').strip()}")
        try:
            doc = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise RustUnavailable(f"mjbx sample wrote no readable result: {e}") from e
    return doc, wall


# ------------------------------------------------------------------------------------------- request building

def _matrix(a) -> dict:
    a = np.ascontiguousarray(a, dtype=np.float64)
    return {"rows": int(a.shape[0]), "cols": int(a.shape[1]), "data": [float(x) for x in a.ravel()]}


def finite_joint_range(ranges) -> tuple[list, list[int]]:
    """``(joint_range, unbounded)``: ``[lo, hi]`` per hinge with an infinite bound replaced by ``+-UNBOUNDED``, and the
    indices of the hinges that had one. One unbounded hinge never turns the whole list into ``None``."""
    out, unb = [], []
    for i, (lo, hi) in enumerate(ranges):
        lo, hi = float(lo), float(hi)
        if math.isnan(lo) or math.isnan(hi):
            raise ValueError(f"hinge {i}: range has a NaN bound")
        if not (math.isfinite(lo) and math.isfinite(hi)):
            unb.append(i)
        out.append([max(lo, -UNBOUNDED), min(hi, UNBOUNDED)])
    return out, unb


def build_request(*, key_t, key_q, t0: float, n: int, tangent: str, contact_flags, contact_names, joint_names,
                  joint_range=None, legs: str = "unknown", ranges: str = "unknown", pad_pre: float = 0.0,
                  pad_post: float = 0.0, sim_time_of_clip_zero_s: float = 0.0, clip: str | None = None,
                  key_v=None, qvel_fc_limit: bool = False, strict_spans=None) -> dict:
    """A ``SampleRequest`` dict (JSON-able) built from copies of the arrays."""
    flags = np.asarray(contact_flags, dtype=bool)
    meta = {"joint_names": [str(s) for s in joint_names], "model_profile": {"legs": str(legs), "ranges": str(ranges)},
            "model_digest": None, "clip_sha256": None, "pad_s": {"pre": float(pad_pre), "post": float(pad_post)},
            "sim_time_of_clip_zero_s": float(sim_time_of_clip_zero_s)}
    if clip is not None:
        meta["clip"] = str(clip)
    req = {"t0": float(t0), "n": int(n), "key_t": [float(x) for x in np.asarray(key_t, float)],
           "key_q": _matrix(key_q), "tangent": str(tangent), "qvel_fc_limit": bool(qvel_fc_limit),
           "contact_flags": {"rows": int(flags.shape[0]), "cols": int(flags.shape[1]),
                             "data": [bool(x) for x in flags.ravel()]},
           "contact_names": [str(s) for s in contact_names], "meta": meta}
    if key_v is not None:
        req["key_v"] = _matrix(key_v)
    if joint_range is not None:
        req["joint_range"] = [[float(lo), float(hi)] for lo, hi in joint_range]
    if strict_spans:
        req["strict_spans"] = [{"label": str(s["label"]), "k0": int(s["k0"]), "q": _matrix(s["q"]),
                                **({"channels": [int(c) for c in s["channels"]]} if s.get("channels") is not None
                                   else {})} for s in strict_spans]
    return req


def grid_samples(key_t, t0: float) -> int:
    """Samples of the 600 Hz grid from ``t0`` that lie inside the keys (the Rust sampler never extrapolates)."""
    span = float(key_t[-1]) - float(t0)
    return int(math.floor(span * RATE_HZ + 1e-6)) + 1


# ------------------------------------------------------------------------------------------- legacy side

@dataclass
class Legacy:
    """What the old code produced (arrays are never modified here): ``q`` after the joint clamp, ``q_free`` before
    it (or ``None``), velocities and accelerations as the old code returns them, and the clamp mask (n, nv) of the
    old code (``None`` when unknown)."""
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    q_free: np.ndarray | None = None
    clamped: np.ndarray | None = None


def digest(*arrays) -> str:
    """sha256 over shape, dtype and bytes of every array (inputs-untouched proof)."""
    h = hashlib.sha256()
    for a in arrays:
        if a is None:
            h.update(b"none;")
            continue
        a = np.ascontiguousarray(a)
        h.update(f"{a.shape}|{a.dtype};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- measuring

def gate(gid, name, status, value=None, threshold=None, lesson=None, detail=None) -> dict:
    return {"id": gid, "name": name, "status": status, "value": value, "threshold": threshold, "lesson": lesson,
            "detail": dict(detail) if detail else {}}


def overall(doc) -> str:
    """FAIL > NOTM > WARN > PASS; SKIP / INFO do not count; nothing counted is NOTM (as ``render_qa.gates``)."""
    st = [g.get("status") for g in doc.get("gates", [])]
    if FAIL in st:
        return FAIL
    if NOTM in st or not any(s in (PASS, WARN) for s in st):
        return NOTM
    return WARN if WARN in st else PASS


def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=1)


def quat_angle(a, b) -> np.ndarray:
    """Geodesic angle (rad, 0..pi) between unit quaternions row by row; ``q`` and ``-q`` are the same rotation."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    rel = _qmul(a * np.array([1.0, -1.0, -1.0, -1.0]), b)
    return 2.0 * np.arctan2(np.linalg.norm(rel[:, 1:], axis=1), np.abs(rel[:, 0]))


def _stats(x) -> dict:
    x = np.asarray(x, float)
    if x.size == 0:
        return {"max": None, "p95": None, "rms": None, "n": 0}
    return {"max": float(x.max()), "p95": float(np.percentile(x, 95)), "rms": float(np.sqrt(np.mean(x * x))),
            "n": int(x.size)}


def _mat(m) -> np.ndarray:
    return np.asarray(m["data"], dtype=np.float64).reshape(m["rows"], m["cols"])


def _flags(m) -> np.ndarray:
    return np.asarray(m["data"], dtype=bool).reshape(m["rows"], m["cols"])


def rust_arrays(doc: dict) -> dict:
    """The arrays of a ``Sampled`` document as numpy arrays (raises ``KeyError`` / ``ValueError`` when malformed)."""
    return {"q": _mat(doc["q"]), "qvel": _mat(doc["qvel"]), "qacc": _mat(doc["qacc"]),
            "clamped": _flags(doc["clamped"]), "contact_flags": _flags(doc["contact_flags"]),
            "key_mask": np.asarray(doc["key_mask"], bool), "strict_mask": np.asarray(doc["strict_mask"], bool)}


def _g_valid(R: dict, doc: dict, n_r: int, nq: int) -> dict:
    name = "Rust output is a valid Reference600 (finite, unit quaternions, hemisphere)"
    thr = "0 violations; |norm-1| <= 1e-6; consecutive quaternion dot >= 0"
    q, v, a = R["q"], R["qvel"], R["qacc"]
    bad = []
    if q.shape != (n_r, nq) or v.shape != (n_r, nq - 1) or a.shape != (n_r, nq - 1):
        return gate("SH02", name, FAIL, None, thr, detail={"violations": [
            f"shape q {q.shape} qvel {v.shape} qacc {a.shape} for n={n_r} nq={nq}"]})
    for nm, arr in (("q", q), ("qvel", v), ("qacc", a)):
        nbad = int((~np.isfinite(arr)).sum())
        if nbad:
            bad.append(f"{nm}: {nbad} non-finite values")
    nrm = np.linalg.norm(q[:, 3:7], axis=1)
    if not np.isfinite(nrm).all() or float(np.abs(nrm - 1.0).max()) > UNIT_TOL:
        bad.append(f"quaternion norm deviates by {float(np.nanmax(np.abs(nrm - 1.0))) if np.isfinite(nrm).any() else None}")
    dots = (q[1:, 3:7] * q[:-1, 3:7]).sum(axis=1)
    nneg = int((~(dots >= 0.0)).sum())           # NaN counts as a violation
    if nneg:
        bad.append(f"hemisphere: {nneg} consecutive quaternion pairs with dot < 0 (first at sample {int(np.argmax(~(dots >= 0.0)))})")
    try:
        from .reference import Reference600, ReferenceError
        ref = Reference600(t0=float(doc["t0"]), q=q, qvel=v, qacc=a, contact_flags=R["contact_flags"],
                           contact_names=tuple(doc["contact_names"]), events=[dict(e) for e in doc["events"]],
                           meta=doc["meta"], clamped=R["clamped"], key_mask=R["key_mask"],
                           strict_mask=R["strict_mask"])
        try:
            ref.validate()
        except ReferenceError as e:
            bad.append(f"Reference600.validate: {e}")
    except ImportError as e:      # pragma: no cover - physanim itself always has reference.py
        bad.append(f"Reference600 unavailable: {e}")
    return gate("SH02", name, FAIL if bad else PASS, len(bad), thr, detail={"violations": bad})


def _g_keys(R: dict, req: dict, n_r: int) -> dict:
    name = "key nodes reproduced (position, hinges, root rotation)"
    thr = "pos <= 1e-12 m; hinge <= 1e-12 rad; rotation <= 1e-12 rad"
    kt = np.asarray(req["key_t"], float)
    kq = _mat(req["key_q"])
    idx = np.rint((kt - req["t0"]) * RATE_HZ).astype(int)
    on = (idx >= 0) & (idx < n_r) & (np.abs(req["t0"] + idx / RATE_HZ - kt) <= 1e-9)
    if not on.any():
        return gate("SH03", name, NOTM, None, thr, detail={"reason": "no key lies on the 600 Hz grid"})
    k, rows = idx[on], kq[on]
    q = R["q"][k]
    exp = rows.copy()
    jr = req.get("joint_range")
    if jr is not None:
        exp[:, 7:] = np.clip(exp[:, 7:], np.array(jr)[:, 0], np.array(jr)[:, 1])
    pos = float(np.abs(q[:, :3] - exp[:, :3]).max())
    hing = float(np.abs(q[:, 7:] - exp[:, 7:]).max()) if q.shape[1] > 7 else 0.0
    rot = float(quat_angle(q[:, 3:7], exp[:, 3:7]).max())
    vals = (pos, hing, rot)
    if not all(math.isfinite(x) for x in vals):
        return gate("SH03", name, FAIL, None, thr, detail={"reason": "non-finite difference at a key"})
    ok = pos <= KEY_POS_TOL and hing <= KEY_ANG_TOL and rot <= KEY_ANG_TOL
    return gate("SH03", name, PASS if ok else FAIL, max(vals), thr,
                detail={"pos_m": pos, "hinge_rad": hing, "rot_rad": rot, "keys_checked": int(on.sum())})


def _g_continuity(doc: dict) -> dict:
    name = "continuity of the Rust curve at knots (C0 / C1)"
    thr = "c0 <= 1e-12; c1 <= 1e-9"
    rep = doc.get("report", {})
    items = (("c0_max_jump", C0_TOL), ("c0_max_jump_quat_rad", C0_TOL), ("c1_max_jump", C1_TOL),
             ("c1_max_jump_angular", C1_TOL))
    vals = {k: rep.get(k) for k, _ in items}
    missing = [k for k, _ in items if vals[k] is None]
    over = [k for k, lim in items if vals[k] is not None and not (float(vals[k]) <= lim)]
    nonfin = [k for k, _ in items if vals[k] is not None and not math.isfinite(float(vals[k]))]
    worst = max((float(vals[k]) for k, _ in items if vals[k] is not None and math.isfinite(float(vals[k]))),
                default=None)
    detail = {"values": vals, "not_measured": missing, "over": over,
              "junctions_scalar": rep.get("junctions_scalar"), "junctions_angular": rep.get("junctions_angular")}
    if over or nonfin:
        return gate("SH04", name, FAIL, worst, thr, detail=detail)
    if missing:
        return gate("SH04", name, NOTM, worst, thr, detail=detail)
    return gate("SH04", name, PASS, worst, thr, detail=detail)


def _g_spans(R: dict, req: dict, doc: dict, rigid_spans_present: bool) -> dict:
    name = "strict spans copied exactly (C24 side)"
    thr = "max_dev <= 1e-12; rotation <= 1e-12 rad"
    spans = req.get("strict_spans") or []
    if not spans:
        if rigid_spans_present:
            return gate("SH05", name, NOTM, None, thr,
                        detail={"reason": "the clip has rigid spans but none were sent to the sampler"})
        return gate("SH05", name, SKIP, None, thr, detail={"reason": "no rigid spans in this clip"})
    worst, rows = 0.0, []
    for s in spans:
        sq = _mat(s["q"])
        k0, ln = int(s["k0"]), sq.shape[0]
        ch = s.get("channels")
        ch = list(range(sq.shape[1])) if ch is None else list(ch)
        out = R["q"][k0:k0 + ln]
        if out.shape[0] != ln:
            rows.append({"label": s["label"], "dev": None, "reason": "span leaves the output"})
            worst = float("inf")
            continue
        scal = [c for c in ch if not 3 <= c < 7]
        dev = float(np.abs(out[:, scal] - sq[:, scal]).max()) if scal else 0.0
        rot = float(quat_angle(out[:, 3:7], sq[:, 3:7]).max()) if all(c in ch for c in range(3, 7)) else 0.0
        rows.append({"label": s["label"], "max_dev": dev, "max_dev_quat_rad": rot})
        worst = max(worst, dev, rot)
    # the sampler's own report must agree with what the output shows
    rep = {r["label"]: r for r in doc.get("report", {}).get("spans", [])}
    for r in rows:
        rr = rep.get(r["label"])
        if rr is None:
            r["report_missing"] = True
            worst = float("inf")
    ok = math.isfinite(worst) and worst <= SPAN_TOL
    return gate("SH05", name, PASS if ok else FAIL, worst if math.isfinite(worst) else None, thr,
                detail={"spans": rows})


def _g_curves(R: dict, legacy: Legacy, req: dict, n_r: int) -> dict:
    name = "curve difference Rust vs old code (mid-frame samples)"
    thr = (f"observation: root pos > {WARN_ROOT_POS_MM} mm, rotation > {WARN_ROOT_QUAT_DEG} deg, "
           f"hinge q > {WARN_HINGE_DEG} deg -> WARN")
    if legacy.clamped is None:
        return gate("SH06", name, NOTM, None, thr, detail={"reason": "the old code's clamp mask is unknown"})
    q, v, a = R["q"], R["qvel"], R["qacc"]
    lq, lv, la = legacy.q[:n_r], legacy.v[:n_r], legacy.a[:n_r]
    if q.shape != lq.shape or v.shape != lv.shape:
        return gate("SH06", name, FAIL, None, thr, detail={"reason": f"shape {q.shape} vs {lq.shape}"})
    if not (np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(a).all()):
        return gate("SH06", name, FAIL, None, thr, detail={"reason": "non-finite Rust output"})
    pos = np.linalg.norm(q[:, :3] - lq[:, :3], axis=1) * 1000.0
    rot = np.degrees(quat_angle(q[:, 3:7], lq[:, 3:7]))
    hq = np.degrees(np.abs(q[:, 7:] - lq[:, 7:])) if q.shape[1] > 7 else np.zeros((n_r, 0))
    lc = np.asarray(legacy.clamped)[:n_r][:, 6:]
    rc = R["clamped"][:, 6:]
    free = ~(lc | rc)
    hv = np.where(free, np.abs(v[:, 6:] - lv[:, 6:]), np.nan)
    ha = np.where(free, np.abs(a[:, 6:] - la[:, 6:]), np.nan)
    rows = {"root_pos_mm": _stats(pos), "root_quat_deg": _stats(rot), "hinge_q_deg": _stats(hq.ravel()),
            "hinge_v_rad_s_unclamped": _stats(hv[~np.isnan(hv)]), "hinge_a_rad_s2_unclamped": _stats(ha[~np.isnan(ha)]),
            "root_v_lin_m_s": _stats(np.linalg.norm(v[:, :3] - lv[:, :3], axis=1)),
            "root_v_ang_rad_s": _stats(np.linalg.norm(v[:, 3:6] - lv[:, 3:6], axis=1)),
            "samples": int(n_r), "clamped_slice_samples": int((~free).sum())}
    detail = {"table": rows}
    if hq.size:
        j = np.unravel_index(int(np.argmax(hq)), hq.shape)
        detail["hinge_q_peak"] = {"sample": int(j[0]), "hinge": int(j[1])}
    detail["root_pos_peak_sample"] = int(np.argmax(pos))
    # a comparison of the old code with itself would read 0 everywhere: a clip with real curvature must differ
    kq = _mat(req["key_q"])
    curved = kq.shape[0] >= 4 and bool((np.ptp(kq, axis=0) > 0).any())
    worst_all = max(float(pos.max()), float(rot.max()), float(hq.max()) if hq.size else 0.0)
    if curved and worst_all < SELF_COMPARE_EPS:
        detail["reason"] = "identical to the old code on a curved clip: self-comparison suspected"
        return gate("SH06", name, FAIL, 0.0, thr, detail=detail)
    warn = (rows["root_pos_mm"]["max"] > WARN_ROOT_POS_MM or rows["root_quat_deg"]["max"] > WARN_ROOT_QUAT_DEG
            or (hq.size > 0 and rows["hinge_q_deg"]["max"] > WARN_HINGE_DEG))
    detail["over"] = [k for k, bad in (("root_pos_mm", rows["root_pos_mm"]["max"] > WARN_ROOT_POS_MM),
                                       ("root_quat_deg", rows["root_quat_deg"]["max"] > WARN_ROOT_QUAT_DEG),
                                       ("hinge_q_deg", hq.size > 0 and rows["hinge_q_deg"]["max"] > WARN_HINGE_DEG))
                      if bad]
    return gate("SH06", name, WARN if warn else PASS, rows["root_pos_mm"]["max"], thr, detail=detail)


def _g_clamp(R: dict, legacy: Legacy, req: dict, n_r: int) -> dict:
    name = "joint clamp rule zero_clamped"
    thr = "Rust qvel/qacc == 0 where clamped; root never clamped"
    jr = req.get("joint_range")
    if jr is None:
        return gate("SH07", name, NOTM, None, thr, detail={"reason": "no joint range was given"})
    c, v, a, q = R["clamped"], R["qvel"], R["qacc"], R["q"]
    bad = []
    if c[:, :6].any():
        bad.append("a root dof is flagged clamped")
    if (v[c] != 0.0).any() or (a[c] != 0.0).any():
        bad.append("nonzero velocity or acceleration where clamped")
    lo, hi = np.array(jr)[:, 0], np.array(jr)[:, 1]
    outside = (q[:, 7:] < lo - 1e-12) | (q[:, 7:] > hi + 1e-12)
    if outside.any():
        bad.append("a hinge position lies outside its range")
    rc = c[:, 6:].sum(axis=0)
    detail = {"violations": bad, "rust_clamped_counts": [int(x) for x in rc]}
    if legacy.clamped is not None:
        lc = np.asarray(legacy.clamped)[:n_r][:, 6:].sum(axis=0)
        detail["legacy_clamped_counts"] = [int(x) for x in lc]
        detail["count_differs"] = [int(i) for i in np.flatnonzero(rc != lc)]
    status = FAIL if bad else (WARN if detail.get("count_differs") else PASS)
    return gate("SH07", name, status, len(bad), thr, detail=detail)


def _g_kink(R: dict, legacy: Legacy, flags, model, n_r: int, t0: float) -> dict:
    name = "CoM acceleration kink at flight edges (C35 metric), Rust vs old code"
    thr = f"FAIL when Rust dv > {KINK_DV_LIMIT} m/s or spike > {KINK_SPIKE_LIMIT} m/s and the old code is below them"
    if model is None:
        return gate("SH08", name, NOTM, None, thr, detail={"reason": "no MuJoCo model was given"})
    try:
        from . import kinks as K
        fl = np.asarray(flags, bool)[:n_r]
        kr = K.com_accel_kink_from_q(model, R["q"], fl, t0=t0)
        kl = K.com_accel_kink_from_q(model, legacy.q[:n_r], fl, t0=t0)
    except Exception as e:                      # KinkError, mujoco errors: not measurable
        return gate("SH08", name, NOTM, None, thr, detail={"reason": f"{type(e).__name__}: {e}"})
    def terms(k):
        return {t: (k.terms.get(t) or {}).get("value") for t in ("accel", "dv", "spike")}
    detail = {"rust": {"status": kr.status, "terms": terms(kr), "failed": kr.failed},
              "legacy": {"status": kl.status, "terms": terms(kl), "failed": kl.failed}}
    if kr.status == "NOTM" or kl.status == "NOTM":
        return gate("SH08", name, NOTM, kr.value, thr, detail=detail)
    if kr.status == "SKIP" and kl.status == "SKIP":
        return gate("SH08", name, SKIP, None, thr, detail=detail)
    regress = [t for t in ("dv", "spike") if t in kr.failed and t not in kl.failed]
    detail["regressions"] = regress
    if regress:
        return gate("SH08", name, FAIL, kr.value, thr, detail=detail)
    return gate("SH08", name, WARN if kr.failed else PASS, kr.value, thr, detail=detail)


def _g_time(py_wall_s, rust_wall_s) -> dict:
    name = "cost: old code vs Rust call (one process start per clip)"
    thr = f"<= {CLI_MS_LIMIT:.0f} ms per clip through the CLI"
    if rust_wall_s is None:
        return gate("SH10", name, NOTM, None, thr, detail={"reason": "the Rust call was not timed"})
    ms = rust_wall_s * 1000.0
    detail = {"rust_ms": ms, "old_code_ms": None if py_wall_s is None else py_wall_s * 1000.0}
    return gate("SH10", name, PASS if ms <= CLI_MS_LIMIT else WARN, ms, thr, detail=detail)


def _all_notm(reason: str, ids=None) -> list[dict]:
    ids = ids or ("SH02", "SH03", "SH04", "SH05", "SH06", "SH07", "SH08", "SH10")
    return [gate(i, f"not measured ({i})", NOTM, None, None, detail={"reason": reason}) for i in ids]


def compare_rule(*, rule: str, req: dict, doc: dict | None, error: Exception | None, legacy: Legacy, flags,
                 model=None, wall_s=None, py_wall_s=None, rigid_spans_present: bool = False) -> dict:
    """The ``gate-result/1`` document of one tangent rule. ``doc`` is the Rust ``Sampled`` dict, or ``None`` with the
    exception that stopped the call (``RustUnavailable`` gives NOTM rows, ``SampleFailed`` and anything else FAIL)."""
    name = f"Rust sampler ran and is not the old code (rule {rule})"
    nq = len(req["key_q"]["data"]) // req["key_q"]["rows"]
    n_r = int(req["n"])
    gates: list[dict] = []
    if doc is None:
        if isinstance(error, RustUnavailable):
            gates.append(gate("SH01", name, NOTM, None, "mjbx sample returns a result", detail={"reason": str(error)}))
            gates += _all_notm("no Rust output: " + str(error))
        else:
            gates.append(gate("SH01", name, FAIL, None, "mjbx sample returns a result",
                              detail={"reason": f"{type(error).__name__}: {error}" if error else "no result"}))
            gates += _all_notm("the sampler refused the request")
        return _doc(gates, rule)
    meta = doc.get("meta", {}) if isinstance(doc, dict) else {}
    src_ok = meta.get("source") == "mjbx-sample" and str(meta.get("spline", "")).startswith("hermite_")
    if not src_ok or meta.get("spline") != f"hermite_{rule}+kks":
        gates.append(gate("SH01", name, FAIL, None, "meta.source == mjbx-sample and meta.spline == hermite_<rule>+kks",
                          detail={"source": meta.get("source"), "spline": meta.get("spline")}))
        gates += _all_notm("the result does not come from mjbx-sample with this rule")
        return _doc(gates, rule)
    try:
        R = rust_arrays(doc)
    except (KeyError, ValueError, TypeError) as e:
        gates.append(gate("SH01", name, FAIL, None, "readable Sampled document", detail={"reason": f"{type(e).__name__}: {e}"}))
        gates += _all_notm("the Rust result is not readable")
        return _doc(gates, rule)
    gates.append(gate("SH01", name, PASS, None, "meta.source == mjbx-sample and meta.spline == hermite_<rule>+kks",
                      detail={"source": meta["source"], "spline": meta["spline"]}))
    gates.append(_g_valid(R, doc, n_r, nq))
    if gates[-1]["status"] == FAIL and R["q"].shape != (n_r, nq):
        gates += _all_notm("the Rust arrays have the wrong shape", ("SH03", "SH04", "SH05", "SH06", "SH07", "SH08"))
        gates.append(_g_time(py_wall_s, wall_s))
        return _doc(gates, rule)
    gates.append(_g_keys(R, req, n_r))
    gates.append(_g_continuity(doc))
    gates.append(_g_spans(R, req, doc, rigid_spans_present))
    gates.append(_g_curves(R, legacy, req, n_r))
    gates.append(_g_clamp(R, legacy, req, n_r))
    gates.append(_g_kink(R, legacy, flags, model, n_r, float(req["t0"])))
    gates.append(_g_time(py_wall_s, wall_s))
    return _doc(gates, rule)


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    return x


def _doc(gates: list[dict], rule: str) -> dict:
    return _json_safe({"schema": SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "inputs": {},
                       "gates": gates})


# ------------------------------------------------------------------------------------------- orchestration

def shadow_run(*, mode: str = "shadow", rules=None, environ=None, legacy: Legacy, key_t, key_q, t0: float,
               contact_flags, contact_names, joint_names, joint_range=None, legs: str = "unknown",
               ranges: str = "unknown", pad_s=(0.0, 0.0), sim_time_of_clip_zero_s: float = 0.0, dt: float = DT,
               model=None, rigid_spans_present: bool = False, py_wall_s=None, clip: str | None = None,
               key_v=None, strict_spans=None, call=call_sample, context: dict | None = None) -> dict:
    """Run the Rust sampler on copies of the old code's inputs and compare. Returns the ``shadow-ref/1`` report.

    The old code's arrays (``legacy`` and the inputs) are digested before and after; any change is gate ``SH11``
    FAIL. A grid that is not 600 Hz is NOTM (the sampler is 600 Hz only). Failures of the Rust side become gate rows,
    they are not raised; a wrong ``PHYSANIM_REF_*`` setting is a ``ValueError`` (as everywhere in this module)."""
    if mode not in ("shadow", "rust"):
        raise ValueError(f"shadow_run needs mode 'shadow' or 'rust', got {mode!r}")
    rules = tangent_rules(environ, mode) if rules is None else list(rules)
    if not rules or any(r not in RULES for r in rules):
        raise ValueError(f"unknown tangent rules {rules!r} (known: {', '.join(RULES)})")
    watched = (legacy.q, legacy.v, legacy.a, legacy.q_free, legacy.clamped, key_t, key_q, contact_flags, key_v)
    d_before = digest(*watched)
    key_t_c, key_q_c = copy.deepcopy(np.asarray(key_t, float)), copy.deepcopy(np.asarray(key_q, float))
    flags_c = copy.deepcopy(np.asarray(contact_flags, bool))
    kv_c = None if key_v is None else copy.deepcopy(np.asarray(key_v, float))
    report: dict = {"schema": REPORT_SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "mode": mode,
                    "default_output": "old Python code (unchanged)", "tangent_rules": list(rules),
                    "dt": float(dt), "context": dict(context or {}), "rules": {}}
    notm_reason = None
    if abs(float(dt) - DT) > DT_TOL:
        notm_reason = f"dt {dt!r} is not 1/600 s: the Rust sampler is 600 Hz only"
    elif key_t_c.size < 2:
        notm_reason = "fewer than two keys"
    n_r = 0
    if notm_reason is None:
        n_r = min(grid_samples(key_t_c, t0), legacy.q.shape[0])
        report["samples"] = {"old_code": int(legacy.q.shape[0]), "compared": int(n_r)}
        if n_r < 2:
            notm_reason = "grid shorter than two samples"
    for rule in rules:
        if notm_reason is not None:
            report["rules"][rule] = _doc([gate("SH01", "Rust sampler ran", NOTM, None, None,
                                               detail={"reason": notm_reason})] + _all_notm(notm_reason), rule)
            continue
        if rule == "qvel" and kv_c is None:
            msg = "tangent rule qvel needs recorded key velocities and none were given"
            report["rules"][rule] = _doc([gate("SH01", "Rust sampler ran", NOTM, None, None, detail={"reason": msg})]
                                         + _all_notm(msg), rule)
            continue
        req = build_request(key_t=key_t_c, key_q=key_q_c, t0=t0, n=n_r, tangent=rule, contact_flags=flags_c[:n_r],
                            contact_names=contact_names, joint_names=joint_names, joint_range=joint_range, legs=legs,
                            ranges=ranges, pad_pre=pad_s[0], pad_post=pad_s[1],
                            sim_time_of_clip_zero_s=sim_time_of_clip_zero_s, clip=clip, key_v=kv_c,
                            qvel_fc_limit=False, strict_spans=strict_spans)
        doc = err = wall = None
        try:
            doc, wall = call(req, environ=environ)
        except (RustUnavailable, SampleFailed) as e:
            err = e
        except Exception as e:                           # anything else is not a pass either
            err = e
        report["rules"][rule] = compare_rule(rule=rule, req=req, doc=doc, error=err, legacy=legacy, flags=flags_c,
                                             model=model, wall_s=wall, py_wall_s=py_wall_s,
                                             rigid_spans_present=rigid_spans_present)
    d_after = digest(*watched)
    report["inputs_unchanged"] = bool(d_before == d_after)
    report["inputs_sha256"] = {"before": d_before, "after": d_after}
    statuses = [overall(d) for d in report["rules"].values()]
    st = FAIL if (FAIL in statuses or not report["inputs_unchanged"]) else (
        NOTM if NOTM in statuses or not statuses else (WARN if WARN in statuses else PASS))
    report["overall"] = st
    report["isolation_gate"] = gate("SH11", "old code's arrays untouched by the shadow run", PASS if report["inputs_unchanged"] else FAIL,
                                    None, "sha256 before == after", detail={"before": d_before, "after": d_after})
    return _json_safe(report)


def not_measured_report(mode: str, rules, reason: str, context: dict | None = None) -> dict:
    """A ``shadow-ref/1`` report in which nothing was measured (every rule NOTM) for a stated reason."""
    return _json_safe({"schema": REPORT_SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "mode": mode,
                       "default_output": "old Python code (unchanged)", "tangent_rules": list(rules),
                       "context": dict(context or {}), "overall": NOTM, "inputs_unchanged": True,
                       "rules": {r: _doc([gate("SH01", "Rust sampler ran", NOTM, None, None, detail={"reason": reason})]
                                         + _all_notm(reason), r) for r in rules}})


def write_report(report: dict, path) -> Path:
    """Write ``report`` as strict ASCII JSON (atomic: temp file, then rename)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return p


def standard_layout(hinge_qpos, hinge_dof) -> bool:
    """True when the hinges are at qpos 7.. and dof 6.. in order (what the Rust sampler assumes)."""
    return (list(hinge_qpos) == list(range(7, 7 + len(hinge_qpos)))
            and list(hinge_dof) == list(range(6, 6 + len(hinge_dof))))
