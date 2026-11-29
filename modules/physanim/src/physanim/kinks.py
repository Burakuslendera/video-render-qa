"""CoM acceleration kink metric (``com_accel_kink``): the single source of truth for studio gate C35 and
``mjbx check X08``. Full definition, parameters and measured calibration: ``docs/KINKS.md``.

What it measures: the whole-body centre of mass (CoM) of a character in free flight is ballistic, so its
acceleration is ``(0, 0, -g)``. A 600 Hz reference built from sparse keys (a spline through 30 fps keys) rings
at the flight boundaries; that ringing, or a key that sits a few millimetres off, shows up as a CoM acceleration
that is not ballistic. The metric is the largest such deviation inside the flights, in m/s^2.

Definition (every step is exact arithmetic on float64 so a port can match to 1e-9):

1. ``c[k]``, k = 0..n-1, the CoM on the 600 Hz grid.
2. ``a[k] = (c[k+1] - 2 c[k] + c[k-1]) * rate_hz^2`` for k = 1..n-2 (``NaN`` at k = 0 and k = n-1).
3. ``m[k]`` = component-wise running median of ``a`` over the window ``k-h .. k+h``, ``h = (median_win-1)/2``,
   only where the whole window lies in 1..n-2 (else ``NaN``). A median of an odd count is one of the inputs,
   so it has no rounding. It removes spikes of up to ``h`` samples (a clamp edge is a one-sample velocity step) and
   keeps anything that lasts ``h + 1`` samples or more (key ringing and key offsets last about 40 samples).
4. A flight sample is one where no foot flag is set. A flight is a maximal run ``k0..k1`` of flight samples of at
   least ``min_flight`` samples. Only its inner samples ``k0+h+1 .. k1-h-1`` are judged: those are the samples
   whose median window and second-difference stencils lie entirely inside the flight. The acceleration of a
   stance sample is legitimately not ballistic (a take-off or landing steps it by tens of m/s^2), and the
   stencil of the first flight sample already reaches the last stance sample.
5. ``r[k] = sqrt(mx^2 + my^2 + (mz + g)^2)`` with ``m[k] = (mx, my, mz)``: distance of the filtered acceleration
   from ballistic. World z is up.
6. The metric is ``max r[k]`` over the judged samples of all flights; the peak frame is the first ``k`` that
   reaches it. ``raw_value`` is the same maximum without the median (reported, never gated).

Status: ``FAIL`` when value > ``threshold`` (default ``FAIL_ABOVE``), ``SKIP`` when there is no flight,
``NOTM`` when a flight has no judged sample (too short for the window, or too close to an end of the record), else
``PASS``. Input that cannot be measured at all raises :class:`KinkError`; callers map that to NOTM.

Only the metric lives here. Stance accelerations are not judged: a landing legitimately changes the CoM
acceleration by tens of m/s^2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RATE_HZ = 600
GRAVITY = 9.81                  # m/s^2, MuJoCo default; ballistic CoM acceleration is (0, 0, -GRAVITY)
MEDIAN_WIN = 5                  # samples (odd)
MIN_FLIGHT = 12                 # samples (20 ms at 600 Hz): shorter runs are flag flicker, not a flight
# FAIL above this. Calibration (docs/KINKS.md): one key of a 30 fps natural / not-a-knot cubic spline that is
# d metres off rings at about 4.39 d / h^2 (h = 1/30 s): 1 mm -> 3.95, 1.5 mm -> 5.9 m/s^2; a clean ballistic hop
# put through the same spline rings at 4.0 m/s^2 at the take-off key (a 9.8 m/s^2 acceleration step the spline cannot follow).
FAIL_ABOVE = 5.0                # m/s^2 [T: provisional; between a 1.5 mm key error (5.9) and spline ringing of a take-off (4.0)]

PASS, FAIL, SKIP, NOTM = "PASS", "FAIL", "SKIP", "NOTM"


class KinkError(ValueError):
    """The input cannot be measured (shape, type, non-finite value, parameter, mismatch)."""


# ------------------------------------------------------------------------------------------ validation

def _num(name: str, x, *, positive: bool = True) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise KinkError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v) or (positive and v <= 0.0):
        raise KinkError(f"{name} must be finite and > 0, got {x!r}")
    return v


def _int(name: str, x, *, minimum: int = 1, odd: bool = False) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise KinkError(f"{name} must be an integer, got {type(x).__name__}")
    v = int(x)
    if v < minimum or (odd and v % 2 == 0):
        raise KinkError(f"{name} must be an {'odd ' if odd else ''}integer >= {minimum}, got {x!r}")
    return v


def _array(name: str, x, ndim: int) -> np.ndarray:
    try:
        a = np.asarray(x)
    except Exception as e:  # noqa: BLE001 - any array-conversion failure is a bad input, reported as such
        raise KinkError(f"{name} is not an array: {e}") from e
    if a.dtype.kind not in "fiu" or a.ndim != ndim:
        raise KinkError(f"{name} must be a numeric {ndim}-D array, got dtype {a.dtype} with {a.ndim} dims")
    return a


def _check_com(com) -> np.ndarray:
    c = _array("com", com, 2)
    if c.shape[1] != 3 or c.shape[0] < 3:
        raise KinkError(f"com must have shape (n, 3) with n >= 3, got {c.shape}")
    c = c.astype(np.float64)
    if not np.isfinite(c).all():
        raise KinkError("com contains NaN or inf")
    return c


def _check_flags(flags, n: int) -> np.ndarray:
    f = np.asarray(flags) if not isinstance(flags, np.ndarray) else flags
    if f.dtype.kind == "b":
        pass
    elif f.dtype.kind in "iu":
        if ((f != 0) & (f != 1)).any():
            raise KinkError("contact_flags integer values must be 0 or 1")
        f = f.astype(bool)
    else:
        raise KinkError(f"contact_flags must be bool (or 0/1 integers), got dtype {f.dtype}")
    if f.ndim == 1:
        f = f[:, None]
    if f.ndim != 2 or f.shape[1] < 1:
        raise KinkError(f"contact_flags must have shape (n,) or (n, feet), got {f.shape}")
    if f.shape[0] != n:
        raise KinkError(f"contact_flags has {f.shape[0]} rows but com has {n}")
    return f


# ------------------------------------------------------------------------------------------ building blocks

def com_trajectory(model, q, body: int | None = None) -> np.ndarray:
    """CoM of the subtree of ``body`` for each row of the qpos record ``q`` (n, nq).

    ``body=None`` (default) is the body of joint 0, the free root: the whole character. Body 0 (the world) would
    also average in every static prop and any other free body of the scene, which is never what is wanted.
    Uses ``mj_kinematics`` + ``mj_comPos``, the same calls the tracker's reference uses.
    """
    import mujoco
    try:
        nq = int(model.nq)
        nbody = int(model.nbody)
    except Exception as e:  # noqa: BLE001
        raise KinkError(f"model is not a MuJoCo model: {e}") from e
    qa = _array("q", q, 2)
    if qa.shape[1] != nq or qa.shape[0] < 1:
        raise KinkError(f"q must have shape (n, {nq}), got {qa.shape}")
    qa = qa.astype(np.float64)
    if not np.isfinite(qa).all():
        raise KinkError("q contains NaN or inf")
    if body is None:
        if int(model.njnt) < 1:
            raise KinkError("model has no joint: pass body explicitly")
        b = int(model.jnt_bodyid[0])
    else:
        b = _int("body", body, minimum=0)
    if b >= nbody:
        raise KinkError(f"body {b} is not in the model ({nbody} bodies)")
    data = mujoco.MjData(model)
    out = np.empty((qa.shape[0], 3))
    for k in range(qa.shape[0]):
        data.qpos[:] = qa[k]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        out[k] = data.subtree_com[b]
    return out


def com_accel(com, rate_hz: float = RATE_HZ) -> np.ndarray:
    """Step 2 of the definition: 3-point second difference, shape (n, 3), ``NaN`` in the first and last row."""
    c = _check_com(com)
    r2 = _num("rate_hz", rate_hz) ** 2
    a = np.full(c.shape, np.nan)
    a[1:-1] = (c[2:] - 2.0 * c[1:-1] + c[:-2]) * r2
    return a


def running_median(x, win: int = MEDIAN_WIN) -> np.ndarray:
    """Step 3: centred running median per column. Rows whose window leaves the finite part are ``NaN``.

    ``x`` may carry ``NaN`` rows at its ends (as :func:`com_accel` returns); a window touching one gives ``NaN``.
    """
    w = _int("median_win", win, minimum=1, odd=True)
    a = _array("x", x, 2).astype(np.float64)
    h = w // 2
    out = np.full(a.shape, np.nan)
    for k in range(h, a.shape[0] - h):
        seg = a[k - h:k + h + 1]
        if np.isfinite(seg).all():
            out[k] = np.median(seg, axis=0)
    return out


def flight_runs(contact_flags, min_flight: int = MIN_FLIGHT) -> list[tuple[int, int]]:
    """Step 4: ``(first, last)`` sample indices (inclusive) of every run with no foot flagged, >= ``min_flight`` long.

    ``contact_flags`` is (n,) or (n, feet) and True means stance (the ``Reference600.contact_flags`` meaning).
    """
    mf = _int("min_flight", min_flight, minimum=1)
    f = np.asarray(contact_flags)
    n = f.shape[0] if f.ndim >= 1 else 0
    f = _check_flags(contact_flags, n)
    air = ~f.any(axis=1)
    runs, k = [], 0
    while k < n:
        if air[k]:
            j = k
            while j + 1 < n and air[j + 1]:
                j += 1
            if j - k + 1 >= mf:
                runs.append((k, j))
            k = j + 1
        else:
            k += 1
    return runs


# ------------------------------------------------------------------------------------------ result

@dataclass
class FlightKink:
    start: int                      # first flight sample (600 Hz index)
    end: int                        # last flight sample (inclusive)
    peak: float | None              # max r[k] in this flight; None when no sample could be measured
    peak_frame: int | None
    raw_peak: float | None          # same without the median filter
    raw_peak_frame: int | None
    measured: int                   # samples with a defined r[k]

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class KinkResult:
    status: str                     # PASS / FAIL / SKIP / NOTM
    value: float | None             # the metric, m/s^2; None when there was nothing to measure
    frame: int | None               # peak frame (600 Hz sample index in the record)
    time_s: float | None            # t0 + frame / rate_hz when t0 was given
    raw_value: float | None
    raw_frame: int | None
    threshold: float
    n: int
    rate_hz: float
    flights: list = field(default_factory=list)
    unmeasured_flights: int = 0
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "flights"}
        d["flights"] = [f.to_dict() for f in self.flights]
        return d


def _argmax_first(x: np.ndarray) -> int:
    return int(np.argmax(x))        # first maximum, the rule the golden data is generated with


def com_accel_kink(com, contact_flags, *, rate_hz: float = RATE_HZ, gravity: float = GRAVITY,
                   median_win: int = MEDIAN_WIN, min_flight: int = MIN_FLIGHT,
                   threshold: float = FAIL_ABOVE, t0: float | None = None) -> KinkResult:
    """The metric of the module docstring on a CoM track (n, 3) and per-foot stance flags (n,) or (n, feet).

    Raises :class:`KinkError` for input that cannot be measured.
    """
    c = _check_com(com)
    n = c.shape[0]
    f = _check_flags(contact_flags, n)
    rate = _num("rate_hz", rate_hz)
    g = _num("gravity", gravity)
    win = _int("median_win", median_win, minimum=1, odd=True)
    mf = _int("min_flight", min_flight, minimum=1)
    thr = _num("threshold", threshold)
    t_zero = None if t0 is None else _num("t0", t0, positive=False)

    a = com_accel(c, rate)
    m = running_median(a, win)
    bal = np.array([0.0, 0.0, -g])
    d = m - bal
    r = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
    dr = a - bal
    rr = np.sqrt(dr[:, 0] * dr[:, 0] + dr[:, 1] * dr[:, 1] + dr[:, 2] * dr[:, 2])

    flights, unmeasured = [], 0
    best = best_raw = None
    h = win // 2
    for k0, k1 in flight_runs(f, mf):
        lo, hi = k0 + h + 1, k1 - h - 1          # judged samples (see the module docstring, step 4)
        seg = r[lo:hi + 1] if hi >= lo else r[:0]
        ok = np.isfinite(seg)
        if not ok.any():
            unmeasured += 1
            flights.append(FlightKink(k0, k1, None, None, None, None, 0))
            continue
        segr = rr[lo:hi + 1]
        okr = np.isfinite(segr)
        i = _argmax_first(np.where(ok, seg, -np.inf))
        ir = _argmax_first(np.where(okr, segr, -np.inf))
        fk = FlightKink(k0, k1, float(seg[i]), lo + i, float(segr[ir]), lo + ir, int(ok.sum()))
        flights.append(fk)
        if best is None or fk.peak > best.peak:
            best = fk
        if best_raw is None or fk.raw_peak > best_raw.raw_peak:
            best_raw = fk

    if not flights:
        status = SKIP
    elif best is None:
        raise KinkError(f"{len(flights)} flight(s) found but none has a judged sample: each is shorter than "
                        f"{2 * (win // 2 + 1) + 1} samples or lies within {win // 2 + 2} samples of an end "
                        f"of the {n}-sample record")
    elif best.peak > thr:
        status = FAIL
    elif unmeasured:
        status = NOTM
    else:
        status = PASS
    frame = None if best is None else best.peak_frame
    return KinkResult(
        status=status, value=None if best is None else best.peak, frame=frame,
        time_s=None if (frame is None or t_zero is None) else t_zero + frame / rate,
        raw_value=None if best_raw is None else best_raw.raw_peak,
        raw_frame=None if best_raw is None else best_raw.raw_peak_frame,
        threshold=thr, n=n, rate_hz=rate, flights=flights, unmeasured_flights=unmeasured,
        params=dict(gravity=g, median_win=win, min_flight=mf))


# ------------------------------------------------------------------------------------------ wrappers

def com_accel_kink_from_q(model, q, contact_flags, *, body: int | None = None, **kw) -> KinkResult:
    """Metric on a 600 Hz qpos record: CoM by forward kinematics (:func:`com_trajectory`), then :func:`com_accel_kink`."""
    return com_accel_kink(com_trajectory(model, q, body), contact_flags, **kw)


def com_accel_kink_from_reference(ref, model, *, body: int | None = None, **kw) -> KinkResult:
    """Metric on a ``Reference600`` (its ``q``, ``contact_flags``, ``t0``; the rate is the contract's 600 Hz).

    The reference is validated first; a contract violation raises :class:`KinkError`.
    """
    from .reference import ReferenceError
    try:
        ref.validate()
    except ReferenceError as e:
        raise KinkError(f"reference is not a valid Reference600: {e}") from e
    except AttributeError as e:
        raise KinkError(f"not a Reference600: {e}") from e
    kw.setdefault("t0", float(ref.t0))
    kw.setdefault("rate_hz", ref.rate_hz)
    return com_accel_kink_from_q(model, ref.q, ref.contact_flags, body=body, **kw)
