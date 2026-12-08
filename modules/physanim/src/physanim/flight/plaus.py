"""Whole-output plausibility of a solved motion against the motion it was solved from.

The acceptance gates judge airborne samples (F01), a fraction of the supported stance samples (F02), the soles
(F03) and the flight interiors (C33, C35). A defect on a few single samples elsewhere, for example a position
step at a solve-window boundary or a one-sample impulse at a flag edge, passes all of them. This check covers
every sample of the record, window boundaries and flag edges included:

- ``com_force``: whole-body CoM force from ``q`` alone, ``|c'' + g| / g`` in BW, peak over the record, at most
  ``k_force`` times the input's peak.
- ``stance_fz``: vertical CoM force at every flagged (stance) sample, at least ``-fz_tol_bw``. A support cannot
  pull.
- ``dof_accel``: per velocity dof, the peak ``|q''|`` (central second difference in velocity space), at most
  ``k_acc`` times the input's peak plus an absolute floor (``acc_floor_lin`` m/s^2 for the root translation,
  ``acc_floor_ang`` rad/s^2 for the rotations and hinges), so that a dof the input holds still may still move a
  little.

The limits are provisional [T]: chosen before the fast lane was run, not fitted to it. The output may be at most
twice as violent as its input anywhere. A non-finite value is never plausible.
"""
from __future__ import annotations

import numpy as np

from .kin import fd_vel_acc

K_FORCE = 2.0
K_ACC = 2.0
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] stance Fz pull tolerance in BW before fast-lane calibration)
FZ_TOL_BW = 0.05
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] root linear acceleration floor in m/s^2 for still dofs)
ACC_FLOOR_LIN = 10.0        # m/s^2
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; provisional [T] rotational/hinge acceleration floor in rad/s^2 for still dofs)
ACC_FLOOR_ANG = 100.0       # rad/s^2


def com_force_bw(m, q: np.ndarray, rate_hz: float = 600.0) -> np.ndarray:
    """``(c'' + g e_z) / g`` per sample (n, 3); NaN on the first and last sample."""
    from ..kinks import com_trajectory
    g = -float(m.opt.gravity[2])
    c = com_trajectory(m, q)
    out = np.full((len(q), 3), np.nan)
    out[1:-1] = (c[2:] - 2 * c[1:-1] + c[:-2]) * rate_hz ** 2
    out[1:-1, 2] += g
    return out / g


def _dof_names(m) -> list[str]:
    names = ["root_x", "root_y", "root_z", "root_rx", "root_ry", "root_rz"]
    for j in range(1, m.njnt):
        names.append(m.joint(j).name)
    return names


def plausibility(m, q_out: np.ndarray, q_in: np.ndarray, flags: np.ndarray, *, rate_hz: float = 600.0,
                 k_force: float = K_FORCE, k_acc: float = K_ACC, fz_tol_bw: float = FZ_TOL_BW,
                 acc_floor_lin: float = ACC_FLOOR_LIN, acc_floor_ang: float = ACC_FLOOR_ANG) -> dict:
    """``{"ok": bool, "reasons": [str], "checks": {name: {value, limit, ok, at}}}`` over the whole record."""
    q_out = np.asarray(q_out, float)
    q_in = np.asarray(q_in, float)
    flags = np.asarray(flags, bool)
    checks, reasons = {}, []
    if q_out.shape != q_in.shape or flags.ndim != 2 or len(flags) != len(q_out) or len(q_out) < 5:
        return {"ok": False, "reasons": ["shape mismatch between output, input and flags"], "checks": {}}
    if not (np.isfinite(q_out).all() and np.isfinite(q_in).all()):
        return {"ok": False, "reasons": ["non-finite motion"], "checks": {}}
    h = 1.0 / rate_hz
    f_out, f_in = com_force_bw(m, q_out, rate_hz), com_force_bw(m, q_in, rate_hz)
    n_out, n_in = np.linalg.norm(f_out, axis=1), np.linalg.norm(f_in, axis=1)
    peak_in = float(np.nanmax(n_in))
    k = int(np.nanargmax(n_out))
    lim = k_force * peak_in
    checks["com_force"] = {"value": float(n_out[k]), "limit": lim, "ok": bool(n_out[k] <= lim), "at": k,
                           "input_peak": peak_in}
    stance = flags.any(axis=1)
    stance[[0, -1]] = False
    fz = np.where(stance, f_out[:, 2], np.inf)
    k = int(np.argmin(fz))
    val = float(fz[k]) if stance.any() else None
    checks["stance_fz"] = {"value": val, "limit": -fz_tol_bw, "ok": bool(val is None or val >= -fz_tol_bw),
                           "at": k if stance.any() else None}
    _, a_out = fd_vel_acc(q_out, h)
    _, a_in = fd_vel_acc(q_in, h)
    floor = np.r_[[acc_floor_lin] * 3, [acc_floor_ang] * (a_out.shape[1] - 3)]
    lim_d = k_acc * np.abs(a_in).max(axis=0) + floor
    ratio = np.abs(a_out) / lim_d
    kk, jj = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
    names = _dof_names(m)
    checks["dof_accel"] = {"value": float(np.abs(a_out[kk, jj])), "limit": float(lim_d[jj]),
                           "ok": bool(ratio[kk, jj] <= 1.0), "at": int(kk + 1),
                           "dof": names[jj] if jj < len(names) else str(jj)}
    for name, c in checks.items():
        if c["value"] is not None and not np.isfinite(c["value"]):
            c["ok"] = False
        if not c["ok"]:
            reasons.append(f"{name} {c['value']:.4g} beyond {c['limit']:.4g} at sample {c['at']}"
                           + (f" ({c['dof']})" if "dof" in c else ""))
    return {"ok": not reasons, "reasons": reasons, "checks": checks}
