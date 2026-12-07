"""Acceptance measurement of a solved flight reference, as ``gate-result/1`` rows.

Gates (namespace F = flight solver; C33 / C35 are the studio audit add-ons, measured with the same engine code):

* ``F01`` airborne root force residual: ``max |qfrc_inverse[0:3]| / BW`` over airborne samples (contacts disabled),
  the studio ``physics_check`` ``air_force_resid_bw`` formula. Limit 0.3 BW.
* ``F02`` CoP outside the support polygon: fraction of stance samples with ``Fz >= 0.3 BW`` whose CoP (from the
  inverse-dynamics root wrench) lies more than 0.02 m outside the hull of the flagged soles. Limit 5 %.
* ``F03`` unflagged sole height: lowest point of an unflagged foot's sole capsules. Limit >= -5 mm.
* ``F07`` flagged sole penetration (C6a-W, WARN only): deepest flagged (stance) sole below the floor over the judged
  span (the generator records the same number as ``stance_penetration`` in ``run.json``; ``measure`` never reads it). Deeper than F03's own 5 mm tolerance is WARN, never FAIL;
  not measurable (null, missing, not finite) is NOTM, never PASS. F01-F06 limits are not touched.
* ``F04`` solver converged (equality residuals within tolerance and the iteration settled) and its own
  whole-output plausibility check passed. Not converged, diverged, stalled or implausible is FAIL, never PASS;
  ``skip`` (no flight was solved) is NOTM.
* ``F05`` joint range: hinge samples beyond their range by more than 1e-6 rad. Limit 0.
* ``F06`` whole-output plausibility against the solver input (:mod:`physanim.flight.plaus`): every sample,
  window boundaries and flag edges included (CoM force peak, stance Fz, per-dof acceleration). NOTM without the
  input motion.
* ``C33`` flight metrics (``physanim.flight_metrics``, enforce semantics: PASS only when every row is ok).
* ``C35`` CoM acceleration kink at flight edges (``physanim.kinks``).

Every gate that cannot be measured is NOTM with the error in ``detail``; a non-finite value is NOTM. The
document's exit code follows ``render_qa.gates``: 0 only for PASS / WARN overall.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..geometry import convex_hull, point_poly_dist
from ..reference import Reference600, ReferenceError, events_from_contact
from .contact import stance_penetration

SCHEMA = "gate-result/1"
TOOL = "physanim.flight"
TOOL_VERSION = "0.2.0"
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; F01 airborne root force residual limit in BW, FLIGHT_SOLVER.md)
AIR_LIMIT_BW = 0.3
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; F02 max fraction of stance samples with CoP outside support hull)
COP_LIMIT_FRAC = 0.05
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; F02 CoP outside-hull margin matching feasibility.CheckConfig.cop_tolerance_m)
COP_OUT_M = 0.02
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; F02 minimum stance normal force in BW to evaluate CoP)
COP_MIN_FZ_BW = 0.3
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; F03 unflagged sole minimum height -5 mm, FLIGHT_SOLVER.md)
SOLE_LIMIT_M = -0.005
# threshold-source: M (F05 numerical joint-range float64 tolerance 1e-6 rad, matching flight_metrics)
RANGE_TOL_RAD = 1e-6
STANCE_WARN_M = -SOLE_LIMIT_M              # F07: penetration deeper than F03's own tolerance is WARN
GATE_IDS = ("F01", "F02", "F03", "F04", "F05", "F06", "F07", "C33", "C35")
PASS, FAIL, WARN, SKIP, NOTM = "PASS", "FAIL", "WARN", "SKIP", "NOTM"


class MeasureError(ValueError):
    """Input that cannot be measured at all (wrong model, malformed reference)."""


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


def exit_code(doc) -> int:
    return 0 if overall(doc) in (PASS, WARN) else 1


# ------------------------------------------------------------------------------------------- output reference

def hinge_limits(m: mujoco.MjModel):
    """(qpos address, lower, upper) of every limited hinge."""
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
            out.append((int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])))
    return out


def output_reference(m: mujoco.MjModel, ref: Reference600, q: np.ndarray, *, flags: np.ndarray | None = None,
                     provenance: dict | None = None) -> Reference600:
    """The solved motion as a valid ``Reference600``.

    ``qvel`` / ``qacc`` are recomputed from ``q`` over the whole record (the input's velocities at clamped samples
    are not consistent with ``q``). A hinge held at a limit on three consecutive samples is ``clamped`` there and its
    velocity and acceleration are exactly 0 (rule ``zero_clamped``). Contact events are regenerated from the flags;
    other events are kept."""
    from .kin import fd_vel_acc
    q = np.ascontiguousarray(q, dtype=np.float64)
    n = q.shape[0]
    if q.shape != ref.q.shape or not np.isfinite(q).all():
        raise MeasureError("output q must be finite and shaped like the input reference")
    fl = np.ascontiguousarray(ref.contact_flags if flags is None else flags, dtype=bool)
    if fl.shape != ref.contact_flags.shape:
        raise MeasureError("flags must be shaped like the input contact flags")
    h = 1.0 / 600.0
    v_in, a_in = fd_vel_acc(q, h)
    from .kin import diff_pos
    rate = diff_pos(q[:-1], q[1:], h)
    v = np.empty((n, m.nv))
    a = np.zeros((n, m.nv))
    v[1:-1] = v_in
    v[0], v[-1] = rate[0], rate[-1]
    a[1:-1] = a_in
    a[0], a[-1] = a_in[0], a_in[-1]
    clamped = np.zeros((n, m.nv), bool)
    for qa, da, lo, hi in hinge_limits(m):
        at = (np.abs(q[:, qa] - lo) <= 1e-9) | (np.abs(q[:, qa] - hi) <= 1e-9)
        held = at.copy()
        held[1:-1] = at[1:-1] & at[:-2] & at[2:]
        held[0] = at[0] & at[1]
        held[-1] = at[-1] & at[-2]
        clamped[:, da] = held
    v[clamped] = 0.0
    a[clamped] = 0.0
    meta = dict(ref.meta)
    meta["clamp_velocity_rule"] = "zero_clamped"
    names = list(meta.get("joint_names", []))
    counts = {}
    for _, da, _, _ in hinge_limits(m):
        c = int(clamped[:, da].sum())
        if c and da - 6 < len(names):
            counts[names[da - 6]] = c
    meta["clamped_counts"] = counts
    if provenance:
        meta["flight_solver"] = provenance
    kinds = ("takeoff:", "touchdown:")
    ev = [e for e in ref.events if not str(e["kind"]).startswith(kinds)] + \
        events_from_contact(fl, ref.contact_names, ref.t0)
    ev.sort(key=lambda e: (e["t_sim"], e["kind"]))
    out = Reference600(t0=ref.t0, q=q, qvel=np.ascontiguousarray(v), contact_flags=fl,
                       contact_names=ref.contact_names, qacc=np.ascontiguousarray(a), events=ev, meta=meta,
                       clamped=clamped, key_mask=ref.key_mask, strict_mask=ref.strict_mask)
    try:
        out.validate()
    except ReferenceError as ex:
        raise MeasureError(f"output reference violates the contract: {ex}") from ex
    return out


# ------------------------------------------------------------------------------------------- measurement

def _sole_geoms(m, feet):
    out = []
    for f in feet:
        ids = []
        for g in f.sole_geoms:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise MeasureError(f"sole geom {g!r} not in the model")
            ids.append(gid)
        out.append(ids)
    return out


def physics_arrays(m: mujoco.MjModel, ref: Reference600, feet, span: tuple[int, int] | None = None) -> dict:
    """Per-sample root wrench, CoP distance outside the hull and sole heights over ``span`` (sample indices,
    inclusive; default the whole record). ``feet`` are :class:`physanim.flight.FootSpec` in flag-column order."""
    if len(feet) != ref.contact_flags.shape[1]:
        raise MeasureError("one FootSpec per contact-flag column is required")
    a0, a1 = (0, ref.n - 1) if span is None else span
    if not (0 <= a0 <= a1 < ref.n):
        raise MeasureError(f"span {span} outside the record")
    saved = m.opt.disableflags
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT       # restored below
    try:
        return _physics_arrays(m, ref, feet, a0, a1)
    finally:
        m.opt.disableflags = saved


def _physics_arrays(m2, ref, feet, a0, a1):
    d = mujoco.MjData(m2)
    soles = _sole_geoms(m2, feet)
    ks = np.arange(a0, a1 + 1)
    n = len(ks)
    W = np.zeros((n, 6))
    cop_out = np.full(n, np.nan)
    low = np.zeros((n, len(feet)))
    mass = float(np.sum(m2.body_mass))
    bw = mass * 9.81
    qacc = ref.qacc if ref.qacc is not None else np.zeros_like(ref.qvel)
    fl = ref.contact_flags
    for j, k in enumerate(ks):
        d.qpos[:] = ref.q[k]
        d.qvel[:] = ref.qvel[k]
        d.qacc[:] = qacc[k]
        mujoco.mj_inverse(m2, d)
        W[j] = d.qfrc_inverse[:6]
        for i, ids in enumerate(soles):
            low[j, i] = min(float(d.geom_xpos[g][2] - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * m2.geom_size[g, 1]
                                  - m2.geom_size[g, 0]) for g in ids)
        if not fl[k].any():
            continue
        F = W[j, :3]
        if F[2] < COP_MIN_FZ_BW * bw:
            continue
        Rr = d.xmat[1].reshape(3, 3)
        Mo = Rr @ W[j, 3:6]
        r = d.xpos[1]
        p = np.array([r[0] - (Mo[1] + r[2] * F[0]) / F[2], r[1] + (Mo[0] - r[2] * F[1]) / F[2]])
        pts = []
        for i, ids in enumerate(soles):
            if not fl[k, i]:
                continue
            for g in ids:
                Rg = d.geom_xmat[g].reshape(3, 3)
                c0 = d.geom_xpos[g]
                hl, rad = m2.geom_size[g, 1], m2.geom_size[g, 0]
                for sg in (-1, 1):
                    e = c0 + sg * hl * Rg[:, 2]
                    pts += [e[:2] + rad * np.array(vv) for vv in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        hull = convex_hull(np.array(pts))
        cop_out[j] = max(0.0, point_poly_dist(p, list(hull))) if len(hull) >= 3 else np.nan
    air = ~fl[ks].any(1)
    return dict(ks=ks, W=W, bw=bw, air=air, cop_out=cop_out, low=low, flags=fl[ks])


def _finite(*xs) -> bool:
    return all(x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))
               for x in xs)


def measure(m: mujoco.MjModel, ref: Reference600, feet, *, result=None, span: tuple[int, int] | None = None,
            inputs: dict | None = None, input_q: np.ndarray | None = None) -> dict:
    """The ``gate-result/1`` document of the solved reference ``ref``; ``result`` is its
    :class:`physanim.flight.SolveResult` (F04), ``span`` the judged sample range of F01 - F03 / F05 (default the
    whole record), ``input_q`` the motion the solver started from (F06, always over the whole record)."""
    gates = []
    try:
        arr = physics_arrays(m, ref, feet, span)
    except Exception as ex:                      # noqa: BLE001 - any failure is "not measured", never a pass
        arr = None
        err = f"{type(ex).__name__}: {ex}"
    if arr is None:
        for gid, name in (("F01", "air force residual"), ("F02", "CoP outside support"), ("F03", "unflagged sole")):
            gates.append(gate(gid, name, NOTM, detail={"error": err}))
    else:
        air = arr["air"]
        if air.any():
            v = float(np.abs(arr["W"][air, :3]).max() / arr["bw"])
            gates.append(gate("F01", "air force residual", (PASS if v <= AIR_LIMIT_BW else FAIL) if _finite(v) else NOTM,
                              v, f"<= {AIR_LIMIT_BW} BW", detail={"samples": int(air.sum())}))
        else:
            gates.append(gate("F01", "air force residual", SKIP, None, f"<= {AIR_LIMIT_BW} BW",
                              detail={"reason": "no airborne sample"}))
        co = arr["cop_out"]
        ev = np.isfinite(co)
        if ev.any():
            frac = float((co[ev] > COP_OUT_M).sum() / ev.sum())
            gates.append(gate("F02", "CoP outside support", PASS if frac <= COP_LIMIT_FRAC else FAIL, frac,
                              f"<= {COP_LIMIT_FRAC} (CoP > {COP_OUT_M} m out, Fz >= {COP_MIN_FZ_BW} BW)",
                              detail={"outside": int((co[ev] > COP_OUT_M).sum()), "evaluated": int(ev.sum()),
                                      "max_out_m": float(co[ev].max())}))
        else:
            gates.append(gate("F02", "CoP outside support", NOTM, None, f"<= {COP_LIMIT_FRAC}",
                              detail={"reason": "no stance sample with Fz >= 0.3 BW"}))
        un = np.where(~arr["flags"], arr["low"], np.inf)
        if np.isfinite(un).any():
            v = float(un.min())
            k, f = np.unravel_index(int(np.argmin(un)), un.shape)
            gates.append(gate("F03", "unflagged sole", (PASS if v >= SOLE_LIMIT_M else FAIL) if _finite(v) else NOTM,
                              v, f">= {SOLE_LIMIT_M} m", detail={"sample": int(arr["ks"][k]), "foot": int(f)}))
        else:
            gates.append(gate("F03", "unflagged sole", SKIP, None, f">= {SOLE_LIMIT_M} m",
                              detail={"reason": "no unflagged foot sample"}))
    # F04 solver status
    if result is None:
        gates.append(gate("F04", "solver converged", NOTM, None, "status ok", detail={"reason": "no solve result"}))
    else:
        s = result.status
        # a skip solved nothing: never a pass, and never a SKIP that an overall PASS could hide
        st = PASS if s == "ok" else (NOTM if s == "skip" else FAIL)
        pl = getattr(result, "plausibility", None)
        gates.append(gate("F04", "solver converged", st, s, "status ok",
                          detail={"iterations": result.iterations, "residuals": _jsonable(result.residuals),
                                  "plausibility_reasons": list(pl["reasons"]) if pl else None}))
    # F05 joint range
    try:
        a0, a1 = (0, ref.n - 1) if span is None else span
        worst, cnt = 0.0, 0
        for qa, _, lo, hi in hinge_limits(m):
            x = ref.q[a0:a1 + 1, qa]
            ex = np.maximum(lo - x, x - hi)
            cnt += int((ex > RANGE_TOL_RAD).sum())
            worst = max(worst, float(ex.max()))
        gates.append(gate("F05", "joint range", PASS if cnt == 0 else FAIL, cnt, f"0 samples beyond range + {RANGE_TOL_RAD} rad",
                          detail={"max_excess_rad": worst}))
    except Exception as ex:                      # noqa: BLE001
        gates.append(gate("F05", "joint range", NOTM, detail={"error": f"{type(ex).__name__}: {ex}"}))
    gates.append(_f06(m, ref, input_q))
    gates.append(f07(stance_pen_of(arr)))
    gates.append(_c33(m, ref))
    gates.append(_c35(m, ref))
    doc = {"schema": SCHEMA, "tool": TOOL, "tool_version": TOOL_VERSION, "inputs": dict(inputs or {}), "gates": gates}
    _account(doc)
    return doc


def stance_pen_of(arr) -> dict | None:
    """The ``stance_penetration`` record (``{"max_m", "sample", "foot"}``, sample in record indices) of the
    ``physics_arrays`` result ``arr``; ``None`` when ``arr`` is missing or no flagged sample was judged."""
    if arr is None:
        return None
    pen = stance_penetration(arr["low"], arr["flags"])
    if pen is not None:
        pen = dict(pen, sample=int(arr["ks"][0]) + pen["sample"])
    return pen


def f07(pen) -> dict:
    """Gate F07 from a ``stance_penetration`` record (``{max_m, sample, foot}``, as ``stance_pen_of`` builds it): WARN when the deepest flagged sole is more
    than ``STANCE_WARN_M`` below the floor, PASS when it is not, NOTM when the record is null, missing, malformed
    or not finite. Never FAIL, never PASS without a measured value."""
    thr = f"<= {STANCE_WARN_M} m below the floor (WARN above; never FAIL)"
    name = "flagged sole penetration"
    if not isinstance(pen, dict) or "max_m" not in pen:
        return gate("F07", name, NOTM, None, thr, detail={"reason": "stance penetration not measured"})
    v = pen["max_m"]
    if isinstance(v, bool) or not _finite(v) or float(v) < 0.0:
        return gate("F07", name, NOTM, None, thr, detail={"reason": "stance penetration is not a finite depth"})
    v = float(v)
    st = WARN if v > STANCE_WARN_M else PASS
    return gate("F07", name, st, v, thr, detail={"sample": pen.get("sample"), "foot": pen.get("foot")})


def _c33(m, ref):
    from .. import flight_metrics as FM
    try:
        fm = FM.flight_metrics_from_reference(m, ref, min_air_samples=6, edge=1)
        rows = FM.check_limits(fm)
    except Exception as ex:                      # noqa: BLE001
        return gate("C33", "flight metrics", NOTM, detail={"error": f"{type(ex).__name__}: {ex}"})
    if not fm.phases:
        st = SKIP
    elif any(r["ok"] is False for r in rows):
        st = FAIL
    elif any(r["ok"] is None for r in rows) or not rows:
        st = NOTM
    else:
        st = PASS
    val = {r["name"]: r["value"] for r in rows}
    return gate("C33", "flight metrics", st, _jsonable(val), "; ".join(f"{r['name']} <= {r['limit']:g}" for r in rows),
                lesson="flight J2,J3,J7,J8", detail={"rows": _jsonable(rows), "mode": "enforce"})


def _f06(m, ref, input_q):
    from . import plaus as P
    from .plaus import plausibility
    name = "output plausibility"
    if input_q is None:
        return gate("F06", name, NOTM, detail={"reason": "no input motion"})
    try:
        p = plausibility(m, ref.q, input_q, ref.contact_flags, rate_hz=float(ref.rate_hz))
    except Exception as ex:                      # noqa: BLE001
        return gate("F06", name, NOTM, detail={"error": f"{type(ex).__name__}: {ex}"})
    if not p["checks"]:
        return gate("F06", name, NOTM, detail={"reasons": p["reasons"]})
    return gate("F06", name, PASS if p["ok"] else FAIL, _jsonable({k: c["value"] for k, c in p["checks"].items()}),
                f"com force <= {P.K_FORCE:g} x input peak; stance Fz >= -{P.FZ_TOL_BW:g} BW; "
                f"dof accel <= {P.K_ACC:g} x input peak + floor",
                detail={"checks": _jsonable(p["checks"]), "reasons": p["reasons"]})


def _c35(m, ref):
    from .. import kinks as K
    try:
        r = K.com_accel_kink_from_reference(ref, m)
    except Exception as ex:                      # noqa: BLE001
        return gate("C35", "CoM acceleration kink", NOTM, detail={"error": f"{type(ex).__name__}: {ex}"})
    st = r.status if r.status in (PASS, FAIL, SKIP, NOTM) else NOTM
    if st == PASS and not _finite(r.value):
        st = NOTM
    return gate("C35", "CoM acceleration kink", st, r.value, f"<= {r.threshold:g} m/s^2",
                detail={"failed": list(r.failed), "terms": _jsonable(r.terms)})


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def _account(doc):
    """Invariant before any verdict: one row per gate id, every status known, a PASS row has a finite value
    (or a count / status string), so nothing can pass unmeasured."""
    ids = [g["id"] for g in doc["gates"]]
    if tuple(ids) != GATE_IDS:
        raise AssertionError(f"gate accounting: expected {GATE_IDS}, got {tuple(ids)}")
    for g in doc["gates"]:
        if g["status"] not in (PASS, FAIL, WARN, SKIP, NOTM):
            raise AssertionError(f"gate {g['id']}: unknown status {g['status']!r}")
        if g["status"] == PASS and g["id"] in ("F01", "F02", "F03", "F07") and not _finite(g["value"]):
            raise AssertionError(f"gate {g['id']}: PASS without a finite value")
