"""Flight metrics of a 600 Hz motion on a MuJoCo model: airborne phases, angular momentum about the CoM, the air
moment residual, the CoM ballistic fit and take-off / landing timing.

This is a feasibility extension (see ``docs/FLIGHT_METRICS.md``). It answers one question that the
per-pose feasibility metrics in :mod:`physanim.feasibility` cannot: *is the whole body in free fall while no
foot is flagged as carrying load?* In free fall

* the CoM is ballistic (acceleration = gravity, nothing else pushes), and
* the angular momentum about the CoM is constant (the floor is the only thing that can apply a moment, and
  it is not touching).

Input is the same data a ``Reference600`` holds (``q``, ``qvel`` on a fixed grid) or a tracker record's
``qpos`` / ``qvel`` rows, plus a boolean per-sample "airborne" mask (no foot flagged). Only MuJoCo's own
kinematics (``mj_kinematics``, ``mj_comPos``) and ``mj_angmomMat`` (angular momentum about the subtree CoM)
are used (plus ``mj_inverse`` for the optional ``qacc`` variant); there is no scipy. Nothing here simulates: it measures the motion it is given.

Definitions (all in the world frame, SI units):

* **airborne phase**: a maximal run of samples ``a..b`` (inclusive) with no foot flagged, at least
  ``min_air_samples`` long. The take-off is the first airborne sample ``a``, the landing the first stance sample
  ``b + 1`` after it. A run that touches the start or the end of the data is *open* on that side: its take-off /
  landing time is unknown and the timing check is not measured for it.
* **L(k)**: angular momentum of the whole body about its own CoM, ``mj_angmomMat(root) @ qvel``.
* **air moment residual** ``tau(k) = |dL/dt|`` (N m): central difference of ``L`` at 600 Hz over the interior
  samples ``a + edge .. b - edge`` of a phase. With no external moment it is exactly 0, so any value is a moment
  that the motion needs from somewhere that does not exist in the air. ``edge`` (default 1) keeps the central
  difference inside the phase; a larger value leaves out the landing / take-off slope (the "slope allowance"
  of the plan's C1 text, an interpretation, not a measured rule).
* **CoM ballistic fit residual**: least-squares fit of ``p(t) = p0 + v0 t + g t^2 / 2`` (gravity fixed) to the
  CoM over the same interior samples; reported as the largest distance (m) and the free-acceleration deviation
  ``|a_fit - g|`` (m/s^2, the fit with free ``a``).
* **timing**: flag duration ``(landing - take-off)`` against the duration a ballistic flight with the fitted
  take-off velocity needs to come back to the CoM height of the landing sample (J7).

Model contract: joint 0 is the free root joint, every other joint is a hinge (same as :mod:`physanim.model`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .model import ModelError, layout

RATE_HZ = 600.0

# Provisional limits [T]: nothing here is calibrated on a set of good flights yet. ``air_moment_resid_bwm`` is
# the largest |dL/dt| in body weights times metres (N m / (m g)); the plan's own measurement of the reference jump
# is about 1.3 BW m, a clean ballistic synthetic motion is below 1e-6.
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] flight gate limits pending calibration on validated flight clips)
DEFAULT_LIMITS = {
    "air_moment_resid_bwm": 0.10,       # |dL/dt| max over every airborne phase, in BW m
    "com_accel_dev_mps2": 0.5,          # |a_fit - g| of the free-acceleration CoM fit (J2)
    "com_fit_resid_m": 0.002,           # largest CoM distance from the fixed-gravity fit
    "takeoff_timing_err_s": 1.0 / 600.0 + 1e-9,   # |T_flags - T_ballistic| (J7)
    "limit_exceed_samples": 0,          # hinge samples beyond the joint range by more than ``limit_tol_rad`` (J8)
}


class FlightError(ValueError):
    """The input cannot be measured (wrong shape or type, non-finite values, unusable model)."""


@dataclass
class Phase:
    k0: int                             # first airborne sample
    k1: int                             # last airborne sample (inclusive)
    open_start: bool                    # the run touches sample 0: take-off time unknown
    open_end: bool                      # the run touches the last sample: landing time unknown
    t_takeoff: float | None             # time of the first airborne sample, None when open_start
    t_landing: float | None             # time of the first stance sample after, None when open_end
    duration_flags_s: float | None      # (k1 + 1 - k0) / rate, None when either side is open
    measured: bool                      # interior long enough (>= 3 samples) for the derivatives
    L_takeoff: list | None = None       # N m s, L at the first airborne sample
    dL_max_xyz: list | None = None      # max over the phase of |L(k) - L(k0)| per axis, N m s
    dL_end_xyz: list | None = None      # L(k1) - L(k0), N m s
    air_moment_resid_nm: float | None = None        # max |dL/dt| over the interior, N m
    air_moment_resid_rms_nm: float | None = None
    air_moment_resid_k: int | None = None           # sample index of the peak
    com_fit_resid_m: float | None = None
    com_accel_dev_mps2: float | None = None
    com_accel_fit: list | None = None               # m/s^2, free-acceleration fit
    com_v_takeoff: list | None = None               # m/s, fixed-gravity fit velocity at the first airborne sample
    timing_ballistic_s: float | None = None         # flight duration a ballistic CoM needs (J7)
    timing_err_s: float | None = None               # duration_flags_s - timing_ballistic_s
    note: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class FlightMetrics:
    rate_hz: float
    t0: float
    n: int
    mass_kg: float
    gravity: list
    phases: list = field(default_factory=list)
    air_samples: int = 0
    air_moment_resid_nm: float | None = None        # max over measured phases
    air_moment_resid_bwm: float | None = None       # same in BW m
    com_fit_resid_m: float | None = None
    com_accel_dev_mps2: float | None = None
    takeoff_timing_err_s: float | None = None       # largest |timing_err_s| over phases that have one
    limit_exceed_samples: int = 0
    limit_margin_min_rad: float | None = None
    inverse_moment_resid_nm: float | None = None    # instantaneous moment about the CoM from mj_inverse + qacc (same interior as the fd residual)
    phases_unmeasured: int = 0                      # phases whose interior is too short for the derivatives
    timing_unmeasured: int = 0                      # closed phases without a ballistic flight time (landing above what the CoM can reach)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["phases"] = [p.to_dict() for p in self.phases]
        return d


# ----------------------------------------------------------------------------- input checks

def _arr(name, a, ndim, dtype=float):
    try:
        x = np.asarray(a)
    except Exception as ex:                      # noqa: BLE001 - any conversion failure is an unusable input
        raise FlightError(f"{name}: not an array ({type(ex).__name__})") from ex
    if x.dtype == object or x.dtype.kind not in "fiub":
        raise FlightError(f"{name}: dtype {x.dtype} is not numeric")
    if dtype is bool:
        if x.dtype.kind != "b":
            raise FlightError(f"{name}: must be a boolean array, got {x.dtype}")
    else:
        x = x.astype(np.float64, copy=False)
        if not np.isfinite(x).all():
            raise FlightError(f"{name}: contains NaN or inf")
    if x.ndim != ndim:
        raise FlightError(f"{name}: expected {ndim} dimensions, got shape {x.shape}")
    return x


def air_mask(contact_flags) -> np.ndarray:
    """Airborne mask from per-foot stance flags (n, F): True where no foot is flagged."""
    c = _arr("contact_flags", contact_flags, 2, bool)
    if c.shape[1] < 1:
        raise FlightError("contact_flags: no foot column")
    return ~c.any(axis=1)


def phases_from_mask(air, min_air_samples: int = 6) -> list[tuple[int, int]]:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples of a flight phase, 10 ms at 600 Hz)
    """Maximal airborne runs ``(k0, k1)`` (inclusive) of at least ``min_air_samples`` samples."""
    a = _arr("air", air, 1, bool)
    out, k, n = [], 0, len(a)
    while k < n:
        if a[k]:
            j = k
            while j + 1 < n and a[j + 1]:
                j += 1
            if j - k + 1 >= min_air_samples:
                out.append((k, j))
            k = j + 1
        else:
            k += 1
    return out


# ----------------------------------------------------------------------------- core

def _lsq_ballistic(t, p, g):
    """Fit p(t) = p0 + v0 t + g t^2 / 2 (g fixed) per axis. Returns p0, v0 (3,), residual vectors (len, 3)."""
    A = np.stack([np.ones_like(t), t], axis=1)
    y = p - 0.5 * np.outer(t * t, g)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef + 0.5 * np.outer(t * t, g)
    return coef[0], coef[1], p - fit


def _lsq_free(t, p):
    """Fit p(t) = p0 + v0 t + a t^2 / 2 (a free) per axis. Returns the acceleration (3,)."""
    A = np.stack([np.ones_like(t), t, 0.5 * t * t], axis=1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    return coef[2]


def _angmom_com(m, d, root_body, q, v, mat):
    """(L about the CoM, CoM) for one sample, world frame."""
    d.qpos[:] = q
    d.qvel[:] = v
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_angmomMat(m, d, mat, root_body)
    return mat @ v, d.subtree_com[root_body].copy()


def flight_metrics(model, q, qvel, air, *, t0: float = 0.0, rate_hz: float = RATE_HZ, qacc=None, gravity=None,
                   min_air_samples: int = 6, edge: int = 1, limit_tol_rad: float = 1e-6) -> FlightMetrics:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples and joint-limit tolerance in radians for flight metrics)
    """Flight metrics of ``q`` / ``qvel`` (MuJoCo qpos / qvel layout, one row per sample) where ``air`` is True.

    ``edge`` interior samples at each end of a phase are left out of the residual and fit (>= 1: the central
    difference then stays inside the phase). Raises :class:`FlightError` for unusable input. A motion without
    any airborne phase returns ``phases == []`` and no residual (nothing to judge), which is not an error.
    """
    if not isinstance(model, mujoco.MjModel):
        raise FlightError("model: not a mujoco.MjModel")
    try:
        lay = layout(model)
    except ModelError as ex:
        raise FlightError(f"model: {ex}") from ex
    q = _arr("q", q, 2)
    v = _arr("qvel", qvel, 2)
    air = _arr("air", air, 1, bool)
    n = len(q)
    if q.shape[1] != model.nq or v.shape[1] != model.nv:
        raise FlightError(f"q / qvel widths {q.shape[1]} / {v.shape[1]} do not match the model ({model.nq} / {model.nv})")
    if len(v) != n or len(air) != n:
        raise FlightError(f"length mismatch: q {n}, qvel {len(v)}, air {len(air)}")
    if n < 3:
        raise FlightError(f"only {n} samples")
    if not (isinstance(rate_hz, (int, float)) and math.isfinite(rate_hz) and rate_hz > 0):
        raise FlightError(f"rate_hz {rate_hz!r} is not a positive number")
    if not math.isfinite(float(t0)):
        raise FlightError("t0 is not finite")
    if not (isinstance(edge, int) and edge >= 1 and isinstance(min_air_samples, int) and min_air_samples >= 3):
        raise FlightError("edge must be an int >= 1 and min_air_samples an int >= 3")
    nrm = np.linalg.norm(q[:, 3:7], axis=1)
    if np.abs(nrm - 1.0).max() > 1e-3:
        raise FlightError(f"root quaternion is not unit norm (max |norm - 1| = {np.abs(nrm - 1.0).max():.3g})")
    qa = None
    if qacc is not None:
        qa = _arr("qacc", qacc, 2)
        if qa.shape != v.shape:
            raise FlightError(f"qacc shape {qa.shape} != qvel shape {v.shape}")
    g = np.asarray(model.opt.gravity if gravity is None else gravity, float)
    if g.shape != (3,) or not np.isfinite(g).all():
        raise FlightError("gravity must be 3 finite numbers")
    dt = 1.0 / float(rate_hz)
    root = lay.root_body
    mass = float(model.body_subtreemass[root])
    if not mass > 0:
        raise FlightError("root subtree mass is not positive")
    glen = float(np.linalg.norm(g))

    res = FlightMetrics(rate_hz=float(rate_hz), t0=float(t0), n=n, mass_kg=mass, gravity=g.tolist(),
                        air_samples=int(air.sum()))
    # joint-range margins over the whole record (J8)
    lim_j = [j for j in range(1, model.njnt) if model.jnt_limited[j]]
    if lim_j:
        adr = np.array([model.jnt_qposadr[j] for j in lim_j])
        lo = model.jnt_range[lim_j, 0]
        hi = model.jnt_range[lim_j, 1]
        marg = np.minimum(q[:, adr] - lo, hi - q[:, adr])
        res.limit_exceed_samples = int((marg < -limit_tol_rad).any(axis=1).sum())
        res.limit_margin_min_rad = float(marg.min())

    d = mujoco.MjData(model)
    mat = np.zeros((3, model.nv))
    meas = []
    for k0, k1 in phases_from_mask(air, min_air_samples):
        ph = Phase(k0=k0, k1=k1, open_start=(k0 == 0), open_end=(k1 == n - 1), t_takeoff=None, t_landing=None,
                   duration_flags_s=None, measured=False)
        if not ph.open_start:
            ph.t_takeoff = float(t0 + k0 * dt)
        if not ph.open_end:
            ph.t_landing = float(t0 + (k1 + 1) * dt)
        if not (ph.open_start or ph.open_end):
            ph.duration_flags_s = (k1 + 1 - k0) * dt
        ks = np.arange(k0, k1 + 1)
        L = np.zeros((len(ks), 3))
        C = np.zeros((len(ks), 3))
        for i, k in enumerate(ks):
            L[i], C[i] = _angmom_com(model, d, root, q[k], v[k], mat)
        ph.L_takeoff = L[0].tolist()
        ph.dL_max_xyz = np.abs(L - L[0]).max(axis=0).tolist()
        ph.dL_end_xyz = (L[-1] - L[0]).tolist()
        lo_i, hi_i = edge, len(ks) - 1 - edge            # interior sample indices (inclusive)
        if hi_i - lo_i + 1 < 3:
            ph.note = "interior shorter than 3 samples: derivatives not measured"
            res.phases_unmeasured += 1
            res.phases.append(ph)
            continue
        ph.measured = True
        tau = np.linalg.norm((L[lo_i + 1:hi_i + 2] - L[lo_i - 1:hi_i]) / (2 * dt), axis=1)
        ph.air_moment_resid_nm = float(tau.max())
        ph.air_moment_resid_rms_nm = float(np.sqrt((tau ** 2).mean()))
        ph.air_moment_resid_k = int(k0 + lo_i + int(np.argmax(tau)))
        t = (ks[lo_i:hi_i + 1] - k0) * dt
        P = C[lo_i:hi_i + 1]
        p0, v0, r = _lsq_ballistic(t, P, g)
        ph.com_fit_resid_m = float(np.linalg.norm(r, axis=1).max())
        a_fit = _lsq_free(t, P)
        ph.com_accel_fit = a_fit.tolist()
        ph.com_accel_dev_mps2 = float(np.linalg.norm(a_fit - g))
        # fixed-gravity fit evaluated at the first airborne sample (t = 0 there): p(0) = p0 - 0 (t measured from k0)
        ph.com_v_takeoff = v0.tolist()
        if ph.duration_flags_s is not None and glen > 0:
            up = -g / glen                               # unit "up"
            z0 = float(p0 @ up)
            vz = float(v0 @ up)
            z_land = float(_com_at(model, d, root, q[k1 + 1], v[k1 + 1], mat) @ up)
            disc = vz * vz - 2.0 * glen * (z_land - z0)
            if disc >= 0.0:
                tb = (vz + math.sqrt(disc)) / glen
                if tb > 0.0:
                    ph.timing_ballistic_s = float(tb)
                    ph.timing_err_s = float(ph.duration_flags_s - tb)
                else:
                    ph.note = "no positive ballistic flight time to the landing height"
            else:
                ph.note = "the fitted take-off velocity never reaches the landing height"
        if ph.duration_flags_s is not None and ph.timing_err_s is None:
            res.timing_unmeasured += 1
        res.phases.append(ph)
        meas.append(ph)

    if meas:
        res.air_moment_resid_nm = max(p.air_moment_resid_nm for p in meas)
        res.air_moment_resid_bwm = res.air_moment_resid_nm / (mass * glen) if glen > 0 else None
        res.com_fit_resid_m = max(p.com_fit_resid_m for p in meas)
        res.com_accel_dev_mps2 = max(p.com_accel_dev_mps2 for p in meas)
        te = [abs(p.timing_err_s) for p in meas if p.timing_err_s is not None]
        res.takeoff_timing_err_s = max(te) if te else None
        if qa is not None:
            res.inverse_moment_resid_nm = _inverse_moment(model, d, root, q, v, qa, meas, mass, edge)
    return res


def _com_at(m, d, root_body, q, v, mat):
    d.qpos[:] = q
    d.qvel[:] = v
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return d.subtree_com[root_body].copy()


def _inverse_moment(m, d, root, q, v, qa, phases, mass, edge) -> float:
    """Largest moment about the CoM that ``mj_inverse`` needs on the airborne interior (needs ``qacc``), N m.

    This is the instantaneous value from the supplied ``qacc`` (not a central difference of ``L``), over the
    interior samples ``k0 + edge .. k1 - edge`` like the fd residual. The two differ when ``qacc`` is not the grid
    derivative of ``qvel`` (the tracker reference: 871 vs 901 N m on keys46 r1).

    Contacts and joint limits are switched off for the call, as :mod:`physanim.feasibility` does. The moment is
    the root-dof torque (body frame) rotated to the world frame and moved from the root origin to the CoM.
    """
    saved = m.opt.disableflags
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    try:
        best = 0.0
        for p in phases:
            for k in range(p.k0 + edge, p.k1 - edge + 1):
                d.qpos[:] = q[k]
                d.qvel[:] = v[k]
                d.qacc[:] = qa[k]
                mujoco.mj_inverse(m, d)
                W = d.qfrc_inverse[:6]
                R = d.xmat[root].reshape(3, 3)
                mom = R @ W[3:6] - np.cross(d.subtree_com[root] - d.xpos[root], W[:3])
                best = max(best, float(np.linalg.norm(mom)))
        return best
    finally:
        m.opt.disableflags = saved


def flight_metrics_from_reference(model, ref, **kw) -> FlightMetrics:
    """:func:`flight_metrics` of a :class:`physanim.reference.Reference600` (validated first).

    The airborne mask is the reference's own stance plan (no foot flagged). ``qacc`` is passed on when present.
    """
    from .reference import Reference600, ReferenceError
    if not isinstance(ref, Reference600):
        raise FlightError("ref: not a Reference600")
    try:
        ref.validate()
    except ReferenceError as ex:
        raise FlightError(f"reference does not follow the contract: {ex}") from ex
    kw.setdefault("qacc", ref.qacc)
    return flight_metrics(model, ref.q, ref.qvel, air_mask(ref.contact_flags), t0=ref.t0, rate_hz=float(ref.rate_hz), **kw)


def check_limits(fm: FlightMetrics, limits: dict | None = None) -> list[dict]:
    """Judge ``fm`` against ``limits`` (default :data:`DEFAULT_LIMITS`). One row per judged metric:
    ``{name, value, limit, ok}``; ``ok`` is None (not measured) when the value is missing. A motion without any
    airborne phase yields no rows for the flight metrics."""
    lim = dict(DEFAULT_LIMITS)
    lim.update(limits or {})
    rows = []
    vals = {"air_moment_resid_bwm": fm.air_moment_resid_bwm, "com_accel_dev_mps2": fm.com_accel_dev_mps2,
            "com_fit_resid_m": fm.com_fit_resid_m, "takeoff_timing_err_s": fm.takeoff_timing_err_s}
    if fm.phases:
        # a phase that could not be measured (short interior, or no ballistic flight time to its landing sample) is
        # never dropped from the aggregate: every phase row becomes "not measured" unless a limit already failed
        blind = fm.phases_unmeasured > 0
        for name, val in vals.items():
            ok = None if val is None else bool(val <= lim[name])
            if ok is not False and (blind or (name == "takeoff_timing_err_s" and fm.timing_unmeasured > 0)):
                ok = None
            rows.append({"name": name, "value": val, "limit": lim[name], "ok": ok})
    if fm.limit_margin_min_rad is not None:
        rows.append({"name": "limit_exceed_samples", "value": fm.limit_exceed_samples, "limit": lim["limit_exceed_samples"],
                     "ok": bool(fm.limit_exceed_samples <= lim["limit_exceed_samples"])})
    return rows
