"""C2 time-warp, envelope, resampling, and phase-delay utilities for flight perturbations.

The time map ``tau(t)`` maps the shifted candidate timeline back to the base reference timeline inside
each solve window's interior ``[lo + edge + inset, hi - edge - inset]`` while remaining bit-for-bit
equal to ``t`` outside. Using a globally C2 clamped cubic B-spline with ``tau'(a_in) = tau'(b_in) = 1``
and ``tau''(a_in) = tau''(b_in) = 0`` prevents first- and second-derivative kinks at window boundaries
where the flight solver's finite-difference stencil meets the fixed base motion.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator

__all__ = [
    "build_time_warp",
    "clamp_joint_limits",
    "delay_arm_dofs",
    "resample_q",
    "smootherstep",
    "stance_envelope",
    "warp_stance_flags",
    "window_envelope",
]

_ONE_DOF_JOINT_TYPES = (
    int(mujoco.mjtJoint.mjJNT_HINGE),
    int(mujoco.mjtJoint.mjJNT_SLIDE),
)


def smootherstep(u: np.ndarray) -> np.ndarray:
    """Perlin (2002) quintic C2 ramp ``u^3 * (10 - 15*u + 6*u^2)`` clamped to ``[0, 1]``."""
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` index pairs of maximal True runs in a 1-D bool array."""
    if mask.size == 0:
        return []
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def window_envelope(
    n: int,
    wins: list[tuple[int, int]],
    blend: int,
    *,
    edge: int = 3,
    inset: int = 2,
) -> np.ndarray:
    """C2 window weight in ``[0, 1]`` supported strictly inside ``[lo + edge + inset, hi - edge - inset]``.

    Ramps smoothly from ``0 -> 1`` and ``1 -> 0`` using :func:`smootherstep` over
    ``min(blend, span // 2)`` samples at each end of every window.
    """
    n_int = int(n)
    if n_int <= 0:
        return np.zeros(0, dtype=np.float64)
    env = np.zeros(n_int, dtype=np.float64)
    margin = int(edge) + int(inset)
    blend_i = max(int(blend), 0)
    for lo, hi in wins:
        a = max(0, int(lo) + margin)
        b = min(n_int - 1, int(hi) - margin)
        span = b - a
        if span <= 1:
            continue
        w = min(blend_i, span // 2)
        denom = float(max(w, 1))
        k = np.arange(a, b + 1, dtype=np.intp)
        u = np.minimum(np.minimum(k - a, b - k) / denom, 1.0)
        env[k] = np.maximum(env[k], smootherstep(u))
    return env


def stance_envelope(n: int, flags: np.ndarray, blend: int) -> np.ndarray:
    """C2 stance weight in ``[0, 1]``, zero during flights and ramped at every internal flight edge.

    For each contiguous stance run (where ``np.any(flags, axis=1)`` is True) of length ``L``, ramps
    ``0 -> 1`` from the run start (if the run does not start at ``0``) and ``1 -> 0`` before the run
    end (if the run does not end at ``n - 1``) using :func:`smootherstep` over ``min(blend, L // 2)``
    samples.
    """
    n_int = int(n)
    f = np.asarray(flags, dtype=bool)
    if f.shape[0] != n_int:
        raise ValueError(f"flags length {f.shape[0]} does not match n={n_int}")
    if n_int == 0:
        return np.zeros(0, dtype=np.float64)
    st = np.any(f, axis=1) if f.ndim > 1 else f
    env = np.zeros(n_int, dtype=np.float64)
    blend_i = max(int(blend), 0)
    for a, b in _true_runs(st):
        length = b - a + 1
        w = min(blend_i, length // 2)
        denom = float(max(w, 1))
        k = np.arange(a, b + 1, dtype=np.intp)
        u = np.ones(length, dtype=np.float64)
        if a > 0:
            u = np.minimum(u, (k - a) / denom)
        if b < n_int - 1:
            u = np.minimum(u, (b - k) / denom)
        env[k] = smootherstep(u)
    return env


def _solve_clamped_c2_bspline(
    t_knots: np.ndarray,
    tau_knots: np.ndarray,
    ks: np.ndarray,
) -> np.ndarray | None:
    """Solve the unique globally C2 cubic B-spline with unit first and zero second endpoint derivatives.

    Inserts two interior knots at the midpoints of the left and right outer pads so the system has
    ``len(t_knots) + 4`` basis functions matching ``len(t_knots)`` interpolation constraints plus
    ``tau'(a) = tau'(b) = 1.0`` and ``tau''(a) = tau''(b) = 0.0``. Returns ``None`` if the linear
    system is singular or produces a non-monotone or non-finite curve.
    """
    t_aug = np.sort(
        np.r_[
            t_knots,
            0.5 * (t_knots[0] + t_knots[1]),
            0.5 * (t_knots[-2] + t_knots[-1]),
        ]
    )
    k_deg = 3
    knots = np.r_[np.repeat(t_aug[0], k_deg + 1), t_aug[1:-1], np.repeat(t_aug[-1], k_deg + 1)]
    nb = len(knots) - k_deg - 1
    n_pts = len(t_knots)
    A = np.zeros((nb, nb), dtype=np.float64)
    rhs = np.zeros(nb, dtype=np.float64)
    for j_b in range(nb):
        c_b = np.zeros(nb, dtype=np.float64)
        c_b[j_b] = 1.0
        sp = BSpline(knots, c_b, k_deg)
        A[:n_pts, j_b] = sp(t_knots)
        A[n_pts, j_b] = sp.derivative(1)(t_knots[0])
        A[n_pts + 1, j_b] = sp.derivative(2)(t_knots[0])
        A[n_pts + 2, j_b] = sp.derivative(1)(t_knots[-1])
        A[n_pts + 3, j_b] = sp.derivative(2)(t_knots[-1])
    rhs[:n_pts] = tau_knots
    rhs[n_pts] = 1.0
    rhs[n_pts + 1] = 0.0
    rhs[n_pts + 2] = 1.0
    rhs[n_pts + 3] = 0.0
    try:
        coef = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coef)):
        return None
    vals = BSpline(knots, coef, k_deg)(ks)
    if not np.all(np.isfinite(vals)):
        return None
    if vals.size > 1 and float(np.min(np.diff(vals))) <= 0.0:
        return None
    return vals


def build_time_warp(
    n: int,
    fl0: list,
    fl1: list,
    wins: list[tuple[int, int]],
    *,
    edge: int = 3,
    inset: int = 2,
) -> np.ndarray:
    """Build monotone time map ``tau`` (float64, shape ``(n,)``) mapping shifted time to base time.

    Outside each window interior ``[lo + edge + inset, hi - edge - inset]``, ``tau`` is bit-for-bit
    equal to ``np.arange(n, dtype=float)``. Inside each shifted window, solves a globally C2 cubic
    B-spline matching every flight take-off/landing knot plus ``tau'(a_in) = tau'(b_in) = 1`` and
    ``tau''(a_in) = tau''(b_in) = 0``, falling back to Fritsch-Carlson (1980) PCHIP if outer pads
    are too short, the linear solve is singular, or the cubic spline overshoots monotonicity.
    """
    n_int = int(n)
    if len(fl0) != len(fl1):
        raise ValueError(f"fl0 and fl1 must have the same length, got {len(fl0)} and {len(fl1)}")
    tau = np.arange(n_int, dtype=np.float64)
    if n_int <= 1 or not fl1 or not wins:
        return tau

    margin = int(edge) + int(inset)
    hi_clip = float(n_int - 1)
    for lo, hi in wins:
        a_in = int(lo) + margin
        b_in = int(hi) - margin
        if a_in < 0 or b_in >= n_int or b_in <= a_in:
            continue
        win_idx = [j for j, f1 in enumerate(fl1) if lo <= f1.a and f1.b <= hi]
        if not win_idx:
            continue
        if all(fl1[j].a == fl0[j].a and fl1[j].b == fl0[j].b for j in win_idx):
            continue

        t_knots_list = [float(a_in)]
        tau_knots_list = [float(a_in)]
        for j in win_idx:
            t_knots_list.extend([float(fl1[j].a), float(fl1[j].b)])
            tau_knots_list.extend([float(fl0[j].a), float(fl0[j].b)])
        t_knots_list.append(float(b_in))
        tau_knots_list.append(float(b_in))

        t_knots = np.asarray(t_knots_list, dtype=np.float64)
        tau_knots = np.asarray(tau_knots_list, dtype=np.float64)
        if not np.all(np.diff(t_knots) > 0.0):
            continue

        ks = np.arange(a_in, b_in + 1, dtype=np.float64)
        outer_pads_ok = (t_knots[1] - t_knots[0] >= 2.0) and (t_knots[-1] - t_knots[-2] >= 2.0)

        vals: np.ndarray | None = None
        if outer_pads_ok:
            vals = _solve_clamped_c2_bspline(t_knots, tau_knots, ks)
        if vals is None:
            vals = np.clip(PchipInterpolator(t_knots, tau_knots)(ks), 0.0, hi_clip)
        else:
            vals = np.clip(vals, 0.0, hi_clip)

        vals[0] = float(a_in)
        vals[-1] = float(b_in)
        tau[a_in : b_in + 1] = vals

    return tau


def clamp_joint_limits(m, q: np.ndarray) -> np.ndarray:
    """Clamp all limited 1-DOF joints (hinge/slide) in ``q`` to ``[lo, hi]`` in-place and return ``q``."""
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in _ONE_DOF_JOINT_TYPES and bool(m.jnt_limited[j]):
            qa_i = int(m.jnt_qposadr[j])
            lo_j = float(m.jnt_range[j, 0])
            hi_j = float(m.jnt_range[j, 1])
            q[..., qa_i] = np.clip(q[..., qa_i], lo_j, hi_j)
    return q


def _clamp_joint_limits_rows(m, q: np.ndarray, mask: np.ndarray) -> None:
    """Clamp limited 1-DOF joints only on rows selected by boolean ``mask``."""
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in _ONE_DOF_JOINT_TYPES and bool(m.jnt_limited[j]):
            qa_i = int(m.jnt_qposadr[j])
            lo_j = float(m.jnt_range[j, 0])
            hi_j = float(m.jnt_range[j, 1])
            q[mask, qa_i] = np.clip(q[mask, qa_i], lo_j, hi_j)


def _hemi_align_quats(quats: np.ndarray) -> np.ndarray:
    """Ensure consecutive unit quaternions lie in the same hemisphere (``dot >= 0``)."""
    q = quats.copy()
    if q.shape[0] < 2:
        return q
    dots = np.einsum("ij,ij->i", q[:-1], q[1:])
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    q[1:] *= flips[:, None]
    return q


def resample_q(
    m,
    q_base: np.ndarray,
    tau: np.ndarray,
    *,
    clamp_limits: bool = True,
) -> np.ndarray:
    """Resample ``q_base`` (shape ``(n, nq)``) at continuous sample coordinates ``tau``.

    Only rows with ``abs(tau - arange(n)) > 1e-12`` are evaluated; all other rows remain bit-for-bit
    identical to ``q_base``. Evaluates cubic splines on root position (``0:3``), hemisphere-aligned
    root quaternion (``3:7``, renormalized to unit length), and hinges (``7:``).
    """
    q_arr = np.asarray(q_base, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)
    n = q_arr.shape[0]
    if tau_arr.shape != (n,):
        raise ValueError(f"tau shape {tau_arr.shape} does not match q_base length {n}")
    q_out = q_arr.copy()
    if n < 2:
        return q_out

    t_grid = np.arange(n, dtype=np.float64)
    mod = np.abs(tau_arr - t_grid) > 1e-12
    if not np.any(mod):
        return q_out

    tau_m = np.clip(tau_arr[mod], 0.0, float(n - 1))
    nq = q_arr.shape[1]
    if nq >= 3:
        cs_pos = CubicSpline(t_grid, q_arr[:, 0:3], axis=0)
        q_out[mod, 0:3] = cs_pos(tau_m)
    if nq >= 7:
        qa = _hemi_align_quats(q_arr[:, 3:7])
        cs_q = CubicSpline(t_grid, qa, axis=0)
        qm = cs_q(tau_m)
        norms = np.linalg.norm(qm, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        q_out[mod, 3:7] = qm / norms
    if nq > 7:
        cs_h = CubicSpline(t_grid, q_arr[:, 7:], axis=0)
        q_out[mod, 7:] = cs_h(tau_m)

    if clamp_limits and m is not None:
        _clamp_joint_limits_rows(m, q_out, mod)
    return q_out


def warp_stance_flags(
    fl_base: np.ndarray,
    flags_shifted: np.ndarray,
    fl0: list,
    fl1: list,
    wins: list[tuple[int, int]],
    tau: np.ndarray,
    *,
    edge: int = 3,
    inset: int = 2,
) -> np.ndarray:
    """Synchronize mid-stance per-foot contact flags with ``tau`` while keeping flight runs False."""
    base_arr = np.asarray(fl_base, dtype=bool)
    out = np.asarray(flags_shifted, dtype=bool).copy()
    if len(fl0) != len(fl1):
        raise ValueError(f"fl0 and fl1 must have the same length, got {len(fl0)} and {len(fl1)}")
    n = base_arr.shape[0]
    margin = int(edge) + int(inset)
    for lo, hi in wins:
        a_in = max(0, int(lo) + margin)
        b_in = min(n - 1, int(hi) - margin)
        if b_in < a_in:
            continue
        win_idx = [j for j, f1 in enumerate(fl1) if lo <= f1.a and f1.b <= hi]
        if not win_idx:
            continue
        segs = [
            (a_in, int(fl1[win_idx[0]].a) - 1, a_in, int(fl0[win_idx[0]].a) - 1),
        ]
        for p in range(len(win_idx) - 1):
            j0, j1 = win_idx[p], win_idx[p + 1]
            segs.append(
                (int(fl1[j0].b) + 1, int(fl1[j1].a) - 1, int(fl0[j0].b) + 1, int(fl0[j1].a) - 1)
            )
        segs.append(
            (int(fl1[win_idx[-1]].b) + 1, b_in, int(fl0[win_idx[-1]].b) + 1, b_in)
        )
        for t0, t1, s0, s1 in segs:
            s0_c = max(0, s0)
            s1_c = min(n - 1, s1)
            if t1 < t0 or s1_c < s0_c:
                continue
            ks = np.arange(t0, t1 + 1, dtype=np.intp)
            src = np.clip(np.rint(tau[ks]).astype(np.intp), s0_c, s1_c)
            out[ks] = base_arr[src]
    return out


def _hinge_cols(m, names: tuple[str, ...] | list[str]) -> list[tuple[int, float, float, bool]]:
    """Resolve hinge joint names to ``(qpos_adr, lo, hi, limited)`` tuples."""
    out: list[tuple[int, float, float, bool]] = []
    for nm in names:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        if j < 0 or int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"{nm!r} is not a hinge of the model")
        out.append(
            (
                int(m.jnt_qposadr[j]),
                float(m.jnt_range[j, 0]),
                float(m.jnt_range[j, 1]),
                bool(m.jnt_limited[j]),
            )
        )
    return out


def delay_arm_dofs(
    m,
    q_base: np.ndarray,
    q_warped: np.ndarray,
    tau: np.ndarray,
    ww_a: np.ndarray,
    arm_dofs: tuple[str, ...],
    arm_phase: int,
    *,
    clamp_limits: bool = True,
) -> np.ndarray:
    """Apply smooth cubic-spline phase delay ``tau_arm = tau - arm_phase * ww_a`` to arm hinges."""
    if arm_phase == 0 or not arm_dofs:
        return q_warped

    q_base_arr = np.asarray(q_base, dtype=np.float64)
    q_out = np.asarray(q_warped, dtype=np.float64).copy()
    tau_arr = np.asarray(tau, dtype=np.float64)
    ww_arr = np.asarray(ww_a, dtype=np.float64)
    n = q_base_arr.shape[0]
    if tau_arr.shape != (n,) or ww_arr.shape != (n,):
        raise ValueError(
            f"tau ({tau_arr.shape}) and ww_a ({ww_arr.shape}) must match q_base length {n}"
        )

    arm_cols = _hinge_cols(m, arm_dofs)
    if n < 2:
        return q_out

    nz = ww_arr > 0.0
    if not np.any(nz):
        return q_out

    t_grid = np.arange(n, dtype=np.float64)
    tau_arm = np.clip(tau_arr - float(arm_phase) * ww_arr, 0.0, float(n - 1))
    cols = [qa_i for qa_i, *_ in arm_cols]
    cs = CubicSpline(t_grid, q_base_arr[:, cols], axis=0)
    vals = cs(tau_arm[nz])
    for col_k, (qa_i, lo_j, hi_j, lim) in enumerate(arm_cols):
        col_val = vals[:, col_k]
        q_out[nz, qa_i] = np.clip(col_val, lo_j, hi_j) if (clamp_limits and lim) else col_val
    return q_out
