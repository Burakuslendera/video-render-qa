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
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENV_BACKEND = "PHYSANIM_REF_BACKEND"
ENV_TANGENT = "PHYSANIM_REF_TANGENT"
ENV_OUT = "PHYSANIM_REF_SHADOW_OUT"
ENV_BIN = "MJBX_BIN"
ENV_TIMEOUT = "PHYSANIM_REF_TIMEOUT_S"
ENV_BUDGET = "PHYSANIM_REF_BUDGET_S"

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
# threshold-source: M (float64 grid-timestep equality tolerance against 1/600 s)
DT_TOL = 1e-12
# threshold-source: M (unit-quaternion norm tolerance matching Reference600.UNIT_TOL)
UNIT_TOL = 1e-6                 # |norm - 1| of a quaternion (Reference600.UNIT_TOL)
# threshold-source: M (float64 key-node position reproduction tolerance in metres)
KEY_POS_TOL = 1e-12             # m
# threshold-source: M (float64 key-node hinge and root rotation reproduction tolerance in radians)
KEY_ANG_TOL = 1e-12             # rad (hinges and root rotation at a key)
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; knot C0 continuity tolerance, mirrors the mjbx-sample property tests)
C0_TOL = 1e-12                  # mjbx-sample tests/properties.rs
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; knot C1 continuity tolerance, mirrors the mjbx-sample property tests)
C1_TOL = 1e-9
# threshold-source: M (float64 strict-span exact-copy tolerance for C24)
SPAN_TOL = 1e-12
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] shadow observation WARN limit for root position diff)
WARN_ROOT_POS_MM = 15.0         # provisional [T]
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] shadow observation WARN limit for root rotation diff)
WARN_ROOT_QUAT_DEG = 2.0
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] shadow observation WARN limit for hinge angle diff)
WARN_HINGE_DEG = 3.0
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] mirrors kinks.DV_FAIL_ABOVE for SH08 regression gate)
KINK_DV_LIMIT = 0.3             # m/s, kinks.DV_FAIL_ABOVE
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] mirrors kinks.SPIKE_FAIL_ABOVE for SH08 regression gate)
KINK_SPIKE_LIMIT = 0.5          # m/s, kinks.SPIKE_FAIL_ABOVE
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; operational per-clip CLI latency WARN budget for SH10)
CLI_MS_LIMIT = 500.0            # one process start per clip
# threshold-source: M (numerical floor to detect identical-curve self-comparison on curved clips)
SELF_COMPARE_EPS = 1e-9         # mm / deg: agreement this close on a curved clip means the same curve, not two methods
UNBOUNDED = 1.0e9               # stands for a hinge without a range (JSON has no infinity; 1e9 rad never clamps)
# Timeout of ONE mjbx call, and the total budget of one shadow run (all rules). Basis [D]: a call took 74-190 ms on an
# idle machine, 1.2-1.6 s with other heavy jobs running, and the worst single call seen was 5.5 s; 10 s is about 2x that
# worst case and ~50x the idle cost. A shadow run may never hang the real run for minutes (the audit measured 900 s of
# worst-case waiting with the earlier 300 s x 3 rules): the budget below caps all rules together. Both are settable.
# threshold-source: M (measured 2x worst-case single mjbx call of 5.5 s under load)
SAMPLE_TIMEOUT_S = 10.0
# threshold-source: M (caps total shadow-run wall time across 3 rules at 3x SAMPLE_TIMEOUT_S)
SAMPLE_BUDGET_S = 30.0
# threshold-source: M (SH03 contract: 100% of keys must lie on 600 Hz grid for full coverage)
MIN_KEY_COVERAGE = 1.0          # every key must lie on the 600 Hz grid to be checkable (see _g_keys)
# SH09 (derivative consistency), see _g_derivs: floors are relative round-off allowances, the rest follows from the
# local size of the next derivative (the central-difference truncation error), with the safety factors named below.
# threshold-source: M (SH09 finite-difference relative float64 round-off floor)
DERIV_FLOOR = 1e-9
# threshold-source: M (SH09 truncation-error safety factor on central-difference dt^2/6 |q'''|)
DERIV_V_SAFETY = 4.0            # x dt^2/6 * |third derivative of q| (the stencil may straddle a knot where it jumps)
# threshold-source: M (SH09 2x margin on dt/4 |jump of q''| at C1 knots)
DERIV_KNOT_FACTOR = 0.5         # x dt x local range of q'' (at a knot the error is dt/4 |jump of q''|, doubled)
# threshold-source: M (SH09 coarse acceleration fallback factor on local central-difference range)
DERIV_A_SAFETY = 2.0            # x local range of the central-difference acceleration (qacc is piecewise linear)
# threshold-source: M (minimum sample count for SH09 five-point stencil with boundary margins)
DERIV_MIN_SAMPLES = 10
# threshold-source: M (float64 sample-grid snap epsilon for knot alignment in SH09)
KNOT_EPS = 1e-9                 # samples: a knot this close to a grid sample is "on" it (key times are grid-exact to ~1e-12)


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


def _positive_seconds(environ, name: str, default: float) -> float:
    v = _env(environ).get(name)
    if v is None or str(v).strip() == "":
        return default
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"{name}={v!r} is not a number of seconds") from None
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name}={v!r} must be a positive finite number of seconds")
    return x


def sample_timeout(environ=None) -> float:
    """Seconds one ``mjbx sample`` call may take (``PHYSANIM_REF_TIMEOUT_S``, default :data:`SAMPLE_TIMEOUT_S`)."""
    return _positive_seconds(environ, ENV_TIMEOUT, SAMPLE_TIMEOUT_S)


def sample_budget(environ=None) -> float:
    """Seconds all calls of one shadow run may take together (``PHYSANIM_REF_BUDGET_S``, default 30)."""
    return _positive_seconds(environ, ENV_BUDGET, SAMPLE_BUDGET_S)


def scratch_out(environ=None, required: bool = False) -> Path | None:
    """The scratch folder ``PHYSANIM_REF_SHADOW_OUT`` (created on demand by the writer), or ``None``."""
    v = _env(environ).get(ENV_OUT)
    if v is None or v == "":
        if required:
            raise ValueError(f"{ENV_OUT} must name a scratch folder for this backend mode")
        return None
    return Path(v)


# ------------------------------------------------------------------------------------------- calling the sampler

def call_sample(request: dict, *, environ=None, timeout_s: float | None = None, run=subprocess.run):
    """Run ``mjbx sample`` on ``request`` (a ``SampleRequest`` as a dict). Returns ``(sampled_dict, wall_seconds)``.

    The only place that talks to the Rust sampler: the PyO3 wheel of package D6 replaces this function.
    Raises :class:`RustUnavailable` (no ``MJBX_BIN``, not a file, cannot start, timeout, exit code other than 0 / 1)
    or :class:`SampleFailed` (exit code 1: the sampler refused the request; its message is the exception text)."""
    timeout_s = sample_timeout(environ) if timeout_s is None else float(timeout_s)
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


_MATRICES = ("q", "qvel", "qacc", "clamped", "contact_flags")


def validate_doc(doc) -> None:
    """Shape and type check of a ``Sampled`` document; raises ``ValueError`` naming the first problem. Nothing the
    comparison reads is trusted before this has passed (a malformed result is a FAIL row, never an exception)."""
    if not isinstance(doc, dict):
        raise ValueError(f"the result is a {type(doc).__name__}, not an object")
    for k in _MATRICES + ("key_mask", "strict_mask", "t0", "contact_names", "events", "meta"):
        if k not in doc:
            raise ValueError(f"the result has no {k!r}")
    for k in _MATRICES:
        m = doc[k]
        if not (isinstance(m, dict) and isinstance(m.get("rows"), int) and isinstance(m.get("cols"), int)
                and isinstance(m.get("data"), list) and not isinstance(m.get("rows"), bool)):
            raise ValueError(f"{k!r} is not a matrix object (rows, cols, data)")
        if m["rows"] < 0 or m["cols"] < 0 or m["rows"] * m["cols"] != len(m["data"]):
            raise ValueError(f"{k!r}: {m['rows']} x {m['cols']} does not match {len(m['data'])} values")
    for k in ("key_mask", "strict_mask"):
        if not isinstance(doc[k], list):
            raise ValueError(f"{k!r} is not a list")
    if isinstance(doc["t0"], bool) or not isinstance(doc["t0"], (int, float)) or not math.isfinite(doc["t0"]):
        raise ValueError("'t0' is not a finite number")
    if not (isinstance(doc["contact_names"], list) and all(isinstance(x, str) for x in doc["contact_names"])):
        raise ValueError("'contact_names' is not a list of strings")
    if not (isinstance(doc["events"], list) and all(isinstance(e, dict) for e in doc["events"])):
        raise ValueError("'events' is not a list of objects")
    if not isinstance(doc["meta"], dict):
        raise ValueError("'meta' is not an object")
    if "report" in doc and not isinstance(doc["report"], dict):
        raise ValueError("'report' is not an object")


def rust_arrays(doc: dict) -> dict:
    """The arrays of a ``Sampled`` document as numpy arrays (raises ``ValueError`` when malformed)."""
    validate_doc(doc)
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
    total, checked = int(kt.size), int(on.sum())
    coverage = checked / total if total else 0.0
    if not on.any():
        return gate("SH03", name, NOTM, None, thr, detail={"reason": "no key lies on the 600 Hz grid",
                                                           "keys_checked": 0, "keys_total": total, "coverage": 0.0})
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
    detail = {"pos_m": pos, "hinge_rad": hing, "rot_rad": rot, "keys_checked": checked, "keys_total": total,
              "coverage": coverage}
    if not ok:
        return gate("SH03", name, FAIL, max(vals), thr, detail=detail)
    if coverage < MIN_KEY_COVERAGE:
        # keys off the 600 Hz grid cannot be compared sample by sample: what was checked agrees, the rest is NOT measured
        detail["reason"] = (f"only {checked} of {total} keys lie on the 600 Hz grid (coverage {coverage:.3f} < "
                            f"{MIN_KEY_COVERAGE}); the others cannot be checked")
        return gate("SH03", name, NOTM, max(vals), thr, detail=detail)
    return gate("SH03", name, PASS, max(vals), thr, detail=detail)


def _g_continuity(doc: dict) -> dict:
    name = "continuity of the Rust curve at knots (C0 / C1)"
    thr = "c0 <= 1e-12; c1 <= 1e-9"
    rep = doc.get("report", {})
    items = (("c0_max_jump", C0_TOL), ("c0_max_jump_quat_rad", C0_TOL), ("c1_max_jump", C1_TOL),
             ("c1_max_jump_angular", C1_TOL))
    vals = {k: rep.get(k) for k, _ in items}
    vals = {k: (v if (v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))) else "non-numeric")
            for k, v in vals.items()}
    missing = [k for k, _ in items if vals[k] is None]
    nonnum = [k for k, _ in items if vals[k] == "non-numeric"]
    num = {k: float(v) for k, v in vals.items() if v is not None and v != "non-numeric"}
    over = [k for k, lim in items if k in num and not (num[k] <= lim)] + nonnum
    nonfin = [k for k in num if not math.isfinite(num[k])]
    worst = max((v for v in num.values() if math.isfinite(v)), default=None)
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


def _curved(kt, kq) -> bool:
    """True when the keys are not on a straight line in time (a nonzero divided second difference): only then do two
    different interpolation methods have to differ. A linear clip is reproduced exactly by both."""
    if kq.shape[0] < 4:
        return False
    s = np.diff(kq, axis=0) / np.diff(kt)[:, None]
    return bool((np.abs(np.diff(s, axis=0)) > 1e-9).any())


# Observation limits for the derivative differences against the old code. Basis: both curves pass through the same keys,
# so over a key interval of length h their difference e vanishes at both ends; a position difference bounded by delta
# (the limits above) then implies a velocity difference of order 2 delta / h and an acceleration difference of order
# 4 delta / h^2 (one and two differentiations of a function of size delta that vanishes at both ends of h). These are
# order-of-magnitude observation limits (WARN only, [T] like the position limits), not acceptance thresholds, and they
# were fixed before the measurement, not fitted to it.
def _deriv_limits(kt) -> dict:
    h = float(np.median(np.diff(np.asarray(kt, float))))
    dq = math.radians(WARN_HINGE_DEG)
    dr = math.radians(WARN_ROOT_QUAT_DEG)
    return {"h_s": h, "hinge_v_rad_s": 2 * dq / h, "hinge_a_rad_s2": 4 * dq / h ** 2,
            "root_v_lin_m_s": 2 * WARN_ROOT_POS_MM / 1000.0 / h, "root_v_ang_rad_s": 2 * dr / h}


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
    lim = _deriv_limits(req["key_t"])
    detail["derivative_limits"] = lim
    dover = []
    for key, lk in (("hinge_v_rad_s_unclamped", "hinge_v_rad_s"), ("hinge_a_rad_s2_unclamped", "hinge_a_rad_s2"),
                    ("root_v_lin_m_s", "root_v_lin_m_s"), ("root_v_ang_rad_s", "root_v_ang_rad_s")):
        mx = rows[key]["max"]
        if mx is not None and mx > lim[lk]:
            dover.append(key)
    # a comparison of the old code with itself would read 0 everywhere: a clip with real curvature must differ
    kq = _mat(req["key_q"])
    curved = _curved(np.asarray(req["key_t"], float), kq)
    worst_all = max(float(pos.max()), float(rot.max()), float(hq.max()) if hq.size else 0.0)
    if curved and worst_all < SELF_COMPARE_EPS:
        detail["reason"] = "identical to the old code on a curved clip: self-comparison suspected"
        return gate("SH06", name, FAIL, 0.0, thr, detail=detail)
    warn = (rows["root_pos_mm"]["max"] > WARN_ROOT_POS_MM or rows["root_quat_deg"]["max"] > WARN_ROOT_QUAT_DEG
            or (hq.size > 0 and rows["hinge_q_deg"]["max"] > WARN_HINGE_DEG))
    warn = warn or bool(dover)
    detail["over_derivatives"] = dover
    detail["over"] = [k for k, bad in (("root_pos_mm", rows["root_pos_mm"]["max"] > WARN_ROOT_POS_MM),
                                       ("root_quat_deg", rows["root_quat_deg"]["max"] > WARN_ROOT_QUAT_DEG),
                                       ("hinge_q_deg", hq.size > 0 and rows["hinge_q_deg"]["max"] > WARN_HINGE_DEG))
                      if bad]
    return gate("SH06", name, WARN if warn else PASS, rows["root_pos_mm"]["max"], thr, detail=detail)


def _pad_rows(x, lo: int, hi: int, fill=np.nan):
    out = np.full((x.shape[0] + lo + hi,) + x.shape[1:], fill, dtype=float)
    out[lo:out.shape[0] - hi] = x
    return out


def _local_max(x, w: int):
    """Max of ``x`` over rows ``i-w .. i+w`` (edge rows replicated)."""
    p = np.concatenate([np.repeat(x[:1], w, axis=0), x, np.repeat(x[-1:], w, axis=0)], axis=0)
    return np.max(np.stack([p[k:k + x.shape[0]] for k in range(2 * w + 1)], axis=0), axis=0)


def _second_diff(x, dt):
    """Central second difference (rows 1..n-2, the end rows copy the nearest valid row)."""
    d2 = (x[2:] - 2.0 * x[1:-1] + x[:-2]) / dt ** 2
    return np.concatenate([d2[:1], d2, d2[-1:]], axis=0)


def _range(x, w: int):
    """Max minus min of ``x`` over rows ``i-w .. i+w``."""
    return _local_max(x, w) + _local_max(-x, w)


def _third_diff(x, dt):
    """Central estimate of the third derivative (rows 2..n-3, the rest copies the nearest valid row)."""
    d3 = (x[4:] - 2.0 * x[3:-1] + 2.0 * x[1:-3] - x[:-4]) / (2.0 * dt ** 3)
    return np.concatenate([np.repeat(d3[:1], 2, axis=0), d3, np.repeat(d3[-1:], 2, axis=0)], axis=0)


def _smooth_third(x, knots):
    """Local max of ``|x-triple-prime|`` over ``i-2..i+2`` from five-point stencils that do not touch a knot (a jump
    of the second derivative at a knot would otherwise swamp the estimate); where every stencil of the window
    touches a knot the plain estimate is used."""
    n = x.shape[0]
    raw = np.abs(_third_diff(x, DT))
    inside, on = _knot_flags(knots, n)
    j = np.arange(n)

    def at(f, k):
        m = j + k
        return np.where((m >= 0) & (m < n), f[np.clip(m, 0, n - 1)], False)

    clean = (j >= 2) & (j <= n - 3)
    for k in (-2, -1, 0, 1):
        clean &= ~at(inside, k)
    for k in (-1, 0, 1):
        clean &= ~at(on, k)
    smooth = _local_max(np.where(clean[:, None], raw, 0.0), 2)
    any_clean = _local_max(clean.astype(float)[:, None], 2) > 0
    return np.where(any_clean, smooth, _local_max(raw, 2))


def _request_knots(R: dict, req: dict, n: int):
    """``(knots, span_rows, problems)`` from the REQUEST, and the result's masks checked against it.

    The knot list is the request's key times (also off-grid ones), its strict-span edges and the phase knots. The
    result's ``key_mask`` must contain every on-grid key of the request and may add at most one entry per contact-flag
    change (the phase knots); its ``strict_mask`` must equal the request's span rows. A result that claims more knots
    or spans than the request allows (which would move samples from the exact to the coarse rule) is a problem."""
    t0 = float(req["t0"])
    keys = np.asarray([(float(t) - t0) * RATE_HZ for t in req["key_t"]], float)
    spans = req.get("strict_spans") or []
    exp_span = np.zeros(n, bool)
    edges: list[float] = []
    for sp in spans:
        k0, rows = int(sp["k0"]), int(sp["q"]["rows"])
        exp_span[max(k0, 0):min(k0 + rows, n)] = True
        edges += [float(k0), float(k0 + rows - 1)]
    problems: list[str] = []
    km = np.asarray(R["key_mask"], bool) if R.get("key_mask") is not None else np.zeros(n, bool)
    on_grid = keys[(np.abs(keys - np.round(keys)) <= 1e-6) & (keys > -0.5) & (keys < n - 0.5)]
    need = np.unique(np.round(on_grid).astype(int))
    missing = [int(k) for k in need if not km[k]]
    if missing:
        problems.append(f"key_mask misses {len(missing)} key samples of the request (first {missing[0]})")
    fl = req.get("contact_flags") or {}
    changes = 0
    if fl.get("rows"):
        m = np.asarray(fl["data"], bool).reshape(int(fl["rows"]), int(fl["cols"]))
        changes = int((m[1:] != m[:-1]).sum())
    extra = km.copy()
    extra[need] = False
    if int(extra.sum()) > changes:
        problems.append(f"key_mask has {int(extra.sum())} entries beyond the request's keys, the request has "
                        f"{changes} contact changes (phase knots)")
    sm = np.asarray(R["strict_mask"], bool) if R.get("strict_mask") is not None else np.zeros(n, bool)
    if sm.shape != exp_span.shape or not np.array_equal(sm, exp_span):
        problems.append("strict_mask differs from the strict-span rows of the request")
    pos = keys.tolist() + edges + np.flatnonzero(extra).astype(float).tolist()
    return np.asarray(pos, float), exp_span, problems


def knot_positions(R: dict, req: dict | None = None) -> np.ndarray | None:
    """Positions (in samples, fractional allowed) of every point where the sampler's ``qacc`` may jump.

    Independent of the sampler's own acceleration output: the key times of the request (also off-grid ones), the grid
    edges of its strict spans, and (from the result) the key / phase-knot mask and the strict-span edges. A phase knot
    does not change the curve, so listing it only costs coverage. ``None`` when neither a request nor a ``key_mask`` is
    given: nothing is known about the knots then."""
    pos: list[float] = []
    if req is not None:
        t0 = float(req["t0"])
        pos += [(float(t) - t0) * RATE_HZ for t in req["key_t"]]
        for sp in req.get("strict_spans") or []:
            pos += [float(sp["k0"]), float(sp["k0"]) + int(sp["q"]["rows"]) - 1]
    km = R.get("key_mask")
    if km is None and req is None:
        return None
    if km is not None:
        pos += np.flatnonzero(np.asarray(km, bool)).astype(float).tolist()
    sm = R.get("strict_mask")
    if sm is not None and np.asarray(sm).any():
        e = np.diff(np.concatenate([[0], np.asarray(sm, int), [0]]))
        pos += np.flatnonzero(e == 1).astype(float).tolist() + (np.flatnonzero(e == -1) - 1).astype(float).tolist()
    return np.asarray(pos, float)


def _knot_flags(knots, n: int):
    """``inside[g]``: a knot lies strictly inside ``(g, g+1)``; ``on[i]``: a knot lies on sample ``i`` (within KNOT_EPS)."""
    inside, on = np.zeros(n, bool), np.zeros(n, bool)
    for k in np.asarray(knots, float).ravel():
        if not np.isfinite(k) or k < -KNOT_EPS or k > n - 1 + KNOT_EPS:
            continue
        r = int(round(k))
        if abs(k - r) <= KNOT_EPS:
            on[min(max(r, 0), n - 1)] = True
        else:
            inside[int(math.floor(k))] = True
    return inside, on


def _accel_candidates(v, knots, n: int):
    """Exact acceleration estimates from ``qvel`` and where they are valid.

    Between two knots ``qvel`` is a quadratic (``qacc`` linear), so three samples inside one piece give ``qacc`` exactly:
    central ``(v[i+1]-v[i-1])/2dt`` (needs no knot inside ``[i-1, i+1]`` and none on ``i``), backward
    ``(3v[i]-4v[i-1]+v[i-2])/2dt`` and forward ``(-3v[i]+4v[i+1]-v[i+2])/2dt`` (the two one-sided limits at a knot).
    Returns ``(est, valid)`` with arrays of shape (3, n, nv) and (3, n)."""
    nan = np.full(v.shape, np.nan)
    C, B, F = nan.copy(), nan.copy(), nan.copy()
    C[1:-1] = (v[2:] - v[:-2]) / (2.0 * DT)
    B[2:] = (3.0 * v[2:] - 4.0 * v[1:-1] + v[:-2]) / (2.0 * DT)
    F[:-2] = (-3.0 * v[:-2] + 4.0 * v[1:-1] - v[2:]) / (2.0 * DT)
    inside, on = _knot_flags(knots, n)
    i = np.arange(n)

    def at(x, k):                                    # x[i + k], False outside the record
        j = i + k
        ok = (j >= 0) & (j < n)
        return np.where(ok, x[np.clip(j, 0, n - 1)], False)

    vC = (i >= 1) & (i <= n - 2) & ~at(inside, -1) & ~inside & ~on
    vB = (i >= 2) & ~at(inside, -2) & ~at(inside, -1) & ~at(on, -1)
    vF = (i <= n - 3) & ~inside & ~at(inside, 1) & ~at(on, 1)
    return np.stack([C, B, F]), np.stack([vC, vB, vF])


def _g_derivs(R: dict, n_r: int, knots=None, req: dict | None = None) -> dict:
    """SH09: the sampler's ``qvel`` / ``qacc`` must be the derivatives of its own ``q`` / ``qvel``.

    Method (independent of the sampler's own report). The central difference ``(f[i+1]-f[i-1])/(2 dt)`` equals the
    mean of ``f'`` over ``[t_i-dt, t_i+dt]`` and differs from ``f'(t_i)`` by the truncation error ``dt^2/6 f'''``:

    * velocity: ``|qvel_i - (q_{i+1}-q_{i-1})/(2dt)| <= floor + 4 dt^2/6 max_{|j-i|<=2} |q'''_j| + dt/2 R_i`` with
      ``q'''`` estimated from ``q`` alone (five-point stencil) and ``R_i`` the max-min of the second difference of
      ``q`` over ``i-2..i+2``. The last term is for knots: a C1 curve has a jump in ``q''`` there, and a central
      difference centred on a knot is off by ``dt/4 |jump|`` (first order; measured: without this term the tolerance
      was exceeded exactly at the key samples); the factor 2 is a safety margin. Root orientation:
      ``w = 2 vec(conj(q) dq/dt)`` (body frame, ``qvel[3:6]``), same bound.
    * acceleration: ``qacc`` of a Hermite piece is linear, so ``qvel`` is a quadratic between two knots and three
      samples inside one piece give ``qacc`` exactly (A2, issue #93; the earlier tolerance, twice the local range of
      the central difference, was about 8 dt |jerk| and let a 1- or 2-sample shift and a +-2 average pass). ``knots``
      are the positions (in samples) where ``qacc`` may jump: the keys of the request, the strict-span edges, the
      phase knots (from the result's ``key_mask`` when no list is given). For each sample the valid estimates are the
      central difference (no knot inside ``[i-1, i+1]``) and the backward / forward second-order differences (no knot
      inside ``[i-2, i]`` / ``[i, i+2]``; at a knot they are the two one-sided limits, either is accepted). The
      sample must match one valid estimate within ``DERIV_FLOOR (1 + max|estimate|)`` (round-off; measured about 1e-12
      relative on real keys). Root angular acceleration (dofs 3..5) is not a polynomial (body-frame rate of a rotation),
      so there the allowance adds ``DERIV_V_SAFETY dt^2 c max|j|`` (c = 1/6 central, 1/3 one-sided, ``j`` the
      five-point third difference of ``qvel`` over ``i-2..i+2``). A sample with no valid estimate (knots within two
      samples on both sides, strict-span rows, or no knot list at all) keeps the earlier coarse rule (twice the range
      of the central difference over ``i-2..i+2``); the counts are in ``detail``.

    ``floor = 1e-9 (1 + max|difference|)`` is a round-off allowance, not a fit. Samples within two of a clamped sample
    of the same dof are not evaluated (and reported); the first/last samples are evaluated only by a valid exact
    estimate. Non-finite values, an all-zero ``qvel`` on a moving ``q`` and an all-zero ``qacc`` on a changing
    ``qvel`` are FAIL. Too few samples or nothing evaluable is NOTM."""
    name = "qvel / qacc are the derivatives of the sampler's own q / qvel (finite-difference consistency)"
    thr = (f"qvel: |q-triple-prime| + {DERIV_KNOT_FACTOR:g} dt R(q-second); qacc: exact estimate within round-off "
           f"({DERIV_FLOOR:g} relative) of one valid central / one-sided difference, root angular dofs with a "
           f"third-difference allowance, coarse rule ({DERIV_A_SAFETY:g} local range) only without a valid estimate; "
           "all-zero/non-finite FAIL; forged masks FAIL; coarse samples outside strict spans WARN")
    q, v, a, cl = R["q"], R["qvel"], R["qacc"], R["clamped"]
    if (q.ndim != 2 or v.ndim != 2 or q.shape[0] != n_r or v.shape[0] != n_r or v.shape != a.shape
            or v.shape[1] != q.shape[1] - 1 or cl.shape != v.shape):
        return gate("SH09", name, NOTM, None, thr, detail={"reason": "arrays have unexpected shapes"})
    if n_r < DERIV_MIN_SAMPLES:
        return gate("SH09", name, NOTM, None, thr, detail={"reason": f"{n_r} samples (< {DERIV_MIN_SAMPLES})"})
    bad: list[str] = []
    for nm, arr in (("q", q), ("qvel", v), ("qacc", a)):
        nn = int((~np.isfinite(arr)).sum())
        if nn:
            bad.append(f"{nm}: {nn} non-finite values")
    if bad:
        return gate("SH09", name, FAIL, None, thr, detail={"violations": bad})
    nv = v.shape[1]
    idx = np.arange(n_r)
    inner = (idx >= 3) & (idx <= n_r - 4)
    rows: dict = {}
    n_eval: dict = {}
    worst = [0.0]

    def near_clamp(col):
        c = cl[:, col]
        out = np.zeros(n_r, bool)
        for k in range(-2, 3):
            out |= np.roll(c, k)
        return out

    def check(label, err, tol, ok_mask):
        ratio = np.where(ok_mask, err / np.maximum(tol, 1e-300), 0.0)
        viol = ok_mask & ~(err <= tol)                       # NaN counts as a violation
        n_eval[label] = int(ok_mask.sum())
        r = float(np.max(np.where(np.isfinite(ratio), ratio, np.inf))) if ok_mask.any() else None
        rows[label] = {"max_err": float(np.max(err[ok_mask])) if ok_mask.any() else None, "max_err_over_tol": r,
                       "violations": int(viol.sum()), "evaluated": int(ok_mask.sum())}
        if viol.any():
            bad.append(f"{label}: {int(viol.sum())} samples beyond the finite-difference tolerance "
                       f"(first at sample {int(np.argmax(viol.any(axis=1) if viol.ndim > 1 else viol))}, "
                       f"err/tol max {r})")
        if r is not None:
            worst[0] = max(worst[0], r)

    # velocity of the scalar dofs: root position (dofs 0..2) and the hinges (dofs 6..)
    scal = [(c, c) for c in range(3)] + [(7 + j, 6 + j) for j in range(q.shape[1] - 7)]
    qs = q[:, [c for c, _ in scal]]
    dq = _pad_rows((qs[2:] - qs[:-2]) / (2.0 * DT), 1, 1)
    j3 = _local_max(np.abs(_third_diff(qs, DT)), 2)
    tol = (DERIV_FLOOR * (1.0 + np.nanmax(np.abs(dq), axis=0)) + DERIV_V_SAFETY * DT ** 2 / 6.0 * j3
           + DERIV_KNOT_FACTOR * DT * _range(_second_diff(qs, DT), 2))
    err = np.abs(v[:, [d for _, d in scal]] - dq)
    mask = np.stack([inner & ~near_clamp(d) for _, d in scal], axis=1)
    if mask.any():
        check("velocity_scalar", err, tol, mask)
    # velocity of the root orientation (body angular velocity)
    qq = q[:, 3:7]
    dqq = _pad_rows((qq[2:] - qq[:-2]) / (2.0 * DT), 1, 1)
    wfd = 2.0 * _qmul(qq * np.array([1.0, -1.0, -1.0, -1.0]), np.nan_to_num(dqq))[:, 1:]
    jq = _local_max(np.linalg.norm(_third_diff(qq, DT), axis=1, keepdims=True), 2)[:, 0]
    rq = np.linalg.norm(_range(_second_diff(qq, DT), 2), axis=1)
    tolw = (DERIV_FLOOR * (1.0 + np.max(np.linalg.norm(wfd[inner], axis=1)))
            + 2.0 * (DERIV_V_SAFETY * DT ** 2 / 6.0 * jq + DERIV_KNOT_FACTOR * DT * rq))
    errw = np.linalg.norm(v[:, 3:6] - wfd, axis=1)
    check("velocity_root_angular", errw, tolw, inner)
    # acceleration of every dof
    E = _pad_rows((v[2:] - v[:-2]) / (2.0 * DT), 1, 1)
    tola = DERIV_FLOOR * (1.0 + np.nanmax(np.abs(E), axis=0)) + DERIV_A_SAFETY * _range(np.nan_to_num(E, nan=0.0), 2)
    erra = np.abs(a - E)                                      # the coarse rule (no knot list, or no exact estimate)
    okcl = np.stack([~near_clamp(d) if d >= 6 else np.ones(n_r, bool) for d in range(nv)], axis=1)
    maska = inner[:, None] & okcl
    n_exact = 0
    span_rows = np.zeros(n_r, bool)                           # strict-span rows (finite differences there)
    if req is not None:                                       # the request, not the result's own masks, decides
        knots, span_rows, forged = _request_knots(R, req, n_r)
        bad += forged
    else:
        if knots is None:
            knots = knot_positions(R)
        sm = R.get("strict_mask")
        if sm is not None:
            span_rows = np.asarray(sm, bool)
    if knots is None:
        return gate("SH09", name, NOTM, None, thr, detail={
            "reason": "no knot list (neither a request nor a key_mask): the acceleration cannot be judged exactly"})
    est, valid = _accel_candidates(v, knots, n_r)
    valid = valid & ~(_local_max(span_rows.astype(float)[:, None], 2)[:, 0] > 0)[None, :]
    floor = DERIV_FLOOR * (1.0 + np.nanmax(np.abs(np.where(valid[:, :, None], est, 0.0)), axis=(0, 1)))
    trunc = np.zeros((n_r, nv))
    if nv >= 6:
        trunc[:, 3:6] = DERIV_V_SAFETY * DT ** 2 * _smooth_third(v[:, 3:6], knots)
    ratio = np.full((3, n_r, nv), np.inf)
    for k, c in enumerate((1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0)):
        e_k = np.abs(a - est[k])
        ok = valid[k][:, None] & np.isfinite(e_k)
        ratio[k] = np.where(ok, e_k / np.maximum(floor[None, :] + c * trunc, 1e-300), np.inf)
    rb = ratio.min(axis=0)
    use = valid.any(axis=0)[:, None] & okcl
    erra = np.where(use, np.where(np.isfinite(rb), rb, np.inf), erra)
    tola = np.where(use, 1.0, tola)
    maska = maska | use
    n_exact = int(use.sum())
    if maska.any():
        check("acceleration", erra, tola, maska)
    if not n_eval:
        return gate("SH09", name, NOTM, None, thr, detail={"reason": "no sample could be evaluated (all clamped?)"})
    moving = bool(np.ptp(np.concatenate([qs, qq], axis=1), axis=0).max() > 1e-9)
    if moving and not v.any():
        bad.append("qvel is all zero on a moving q")
    if bool(np.ptp(v, axis=0).max() > 1e-9) and not a.any():
        bad.append("qacc is all zero on a changing qvel")
    coarse = maska & ~use
    near_span = _local_max(span_rows.astype(float)[:, None], 2)[:, 0] > 0
    coarse_outside = int((coarse & ~near_span[:, None]).sum())
    detail = {"violations": bad, "table": rows, "evaluated": n_eval,
              "acceleration_exact": n_exact, "acceleration_coarse": int(coarse.sum()),
              "acceleration_coarse_outside_strict_spans": coarse_outside,
              "not_evaluated": "samples within 2 of a clamped sample of the same dof; the first/last 3 samples "
                               "unless a valid exact acceleration estimate reaches them"}
    if coarse_outside and not bad:
        detail["warning"] = (f"{coarse_outside} acceleration samples outside the strict spans have no exact estimate "
                             "(knots within two samples on both sides) and were judged by the coarse rule")
    return gate("SH09", name, FAIL if bad else (WARN if coarse_outside else PASS), worst[0], thr, detail=detail)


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
    if kr.status == "SKIP" or kl.status == "SKIP":      # one side measured, the other not: no comparison was made
        detail["reason"] = "the metric was skipped for only one of the two curves"
        return gate("SH08", name, NOTM, None, thr, detail=detail)
    nums = [kr.value, kl.value] + [x for t in (detail["rust"]["terms"], detail["legacy"]["terms"]) for x in t.values()]
    if any(x is not None and not (isinstance(x, (int, float)) and math.isfinite(x)) for x in nums):
        detail["reason"] = "a kink value is not finite"
        return gate("SH08", name, NOTM, None, thr, detail=detail)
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
    ids = ids or ("SH02", "SH03", "SH04", "SH05", "SH06", "SH07", "SH08", "SH09", "SH10")
    return [gate(i, f"not measured ({i})", NOTM, None, None, detail={"reason": reason}) for i in ids]


def compare_rule(*, rule: str, req: dict, doc: dict | None, error: Exception | None, legacy: Legacy, flags,
                 model=None, wall_s=None, py_wall_s=None, rigid_spans_present: bool = False) -> dict:
    """The ``gate-result/1`` document of one tangent rule. ``doc`` is the Rust ``Sampled`` dict, or ``None`` with the
    exception that stopped the call (``RustUnavailable`` gives NOTM rows, ``SampleFailed`` and anything else FAIL).

    Never raises: whatever the comparison trips over (a malformed result, odd arrays, a bug here) is an explicit
    SH01 FAIL row naming it, with every other gate NOTM. Shadow mode is diagnostic and must not stop the real run."""
    try:
        return _compare_rule(rule=rule, req=req, doc=doc, error=error, legacy=legacy, flags=flags, model=model,
                             wall_s=wall_s, py_wall_s=py_wall_s, rigid_spans_present=rigid_spans_present)
    except Exception as e:                      # noqa: BLE001 - see the docstring
        reason = f"shadow comparison error: {type(e).__name__}: {e}"
        return _doc([gate("SH01", f"Rust sampler ran and is not the old code (rule {rule})", FAIL, None,
                          "the comparison itself must run", detail={"reason": reason})] + _all_notm(reason), rule)


def _compare_rule(*, rule: str, req: dict, doc: dict | None, error: Exception | None, legacy: Legacy, flags,
                  model=None, wall_s=None, py_wall_s=None, rigid_spans_present: bool = False) -> dict:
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
        gates += _all_notm("the Rust arrays have the wrong shape", ("SH03", "SH04", "SH05", "SH06", "SH07", "SH08", "SH09"))
        gates.append(_g_time(py_wall_s, wall_s))
        return _doc(gates, rule)
    gates.append(_g_keys(R, req, n_r))
    gates.append(_g_continuity(doc))
    gates.append(_g_derivs(R, n_r, None, req))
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
               key_v=None, strict_spans=None, call=call_sample, context: dict | None = None,
               keep_docs: dict | None = None) -> dict:
    """Run the Rust sampler on copies of the old code's inputs and compare. Returns the ``shadow-ref/1`` report.

    The old code's arrays (``legacy`` and the inputs) are digested before and after; any change is gate ``SH11``
    FAIL. A grid that is not 600 Hz is NOTM (the sampler is 600 Hz only). Failures of the Rust side become gate rows,
    they are not raised; a wrong ``PHYSANIM_REF_*`` setting is a ``ValueError`` (as everywhere in this module)."""
    if mode not in ("shadow", "rust"):
        raise ValueError(f"shadow_run needs mode 'shadow' or 'rust', got {mode!r}")
    rules = tangent_rules(environ, mode) if rules is None else list(rules)
    if not rules or any(r not in RULES for r in rules):
        raise ValueError(f"unknown tangent rules {rules!r} (known: {', '.join(RULES)})")
    timeout = sample_timeout(environ)
    budget = sample_budget(environ)
    t_start = time.perf_counter()
    watched = (legacy.q, legacy.v, legacy.a, legacy.q_free, legacy.clamped, key_t, key_q, contact_flags, key_v)
    d_before = digest(*watched)
    key_t_c, key_q_c = copy.deepcopy(np.asarray(key_t, float)), copy.deepcopy(np.asarray(key_q, float))
    flags_c = copy.deepcopy(np.asarray(contact_flags, bool))
    kv_c = None if key_v is None else copy.deepcopy(np.asarray(key_v, float))
    report: dict = {"schema": REPORT_SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "mode": mode,
                    "default_output": "old Python code (unchanged)", "tangent_rules": list(rules),
                    "dt": float(dt), "timeout_s": timeout, "budget_s": budget, "context": dict(context or {}),
                    "rules": {}}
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
        remaining = budget - (time.perf_counter() - t_start)
        if remaining <= 0.0:
            msg = f"the time budget of the shadow run ({budget:g} s) is used up"
            report["rules"][rule] = _doc([gate("SH01", "Rust sampler ran", NOTM, None, None, detail={"reason": msg})]
                                         + _all_notm(msg), rule)
            continue
        req = doc = err = wall = None
        try:
            req = build_request(key_t=key_t_c, key_q=key_q_c, t0=t0, n=n_r, tangent=rule, contact_flags=flags_c[:n_r],
                                contact_names=contact_names, joint_names=joint_names, joint_range=joint_range,
                                legs=legs, ranges=ranges, pad_pre=pad_s[0], pad_post=pad_s[1],
                                sim_time_of_clip_zero_s=sim_time_of_clip_zero_s, clip=clip, key_v=kv_c,
                                qvel_fc_limit=False, strict_spans=strict_spans)
            doc, wall = call(req, environ=environ, timeout_s=min(timeout, remaining))
        except Exception as e:                           # RustUnavailable / SampleFailed / anything else: a row, not a raise
            err = e
        if req is None:
            msg = f"the request could not be built: {type(err).__name__}: {err}"
            report["rules"][rule] = _doc([gate("SH01", "Rust sampler ran", FAIL, None, None, detail={"reason": msg})]
                                         + _all_notm(msg), rule)
            continue
        if keep_docs is not None and doc is not None:
            keep_docs[rule] = doc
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


def report_filename(clip_name, *arrays, prefix: str = "shadow_ref_report") -> str:
    """A file name that is safe on every platform and does not collide for clips with the same name: the clip name
    reduced to ``[A-Za-z0-9_.-]`` plus the first 8 hex digits of the digest of ``arrays`` (the keys)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(clip_name)).strip("._")[:60] or "clip"
    return f"{prefix}_{safe}_{digest(*arrays)[:8]}.json"


def write_report_checked(report: dict, path, mode: str) -> Path | None:
    """Write the report. In ``shadow`` mode a write error never stops the run: it is logged to stderr and recorded in
    ``report["report_write_error"]``. In ``rust`` mode (scratch diagnosis, the report is the point) it is raised."""
    try:
        return write_report(report, path)
    except (OSError, ValueError, TypeError) as e:
        if mode == "rust":
            raise
        report["report_write_error"] = f"{type(e).__name__}: {e}"
        print(f"physanim.ref_backend: shadow report not written ({type(e).__name__}: {e})", file=sys.stderr)
        return None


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
