"""Floor contact of the stance feet: sole heights, the stance-target lift and the stance penetration number.

The flagged (stance) feet of a candidate must rest on the floor. The base clip does not: its flagged sole
sits below the floor by up to ~17 mm for tens of samples (data, not a solver artefact), and the solver tracks the
stance-foot pose of the candidate (``rows``: the foot rows), so the output inherits the penetration and the
unflagged neighbours sink with it. :func:`floor_lift` makes the stance-foot targets consistent with the floor
(contact-aware retargeting: a planted foot is held on the ground, not under it; Kovar, Schreiner and Gleicher
2002, footskate clean-up, keep the planted constraint but the clip decides its height).
"""
from __future__ import annotations

import mujoco
import numpy as np


class ContactError(ValueError):
    """Inputs of the contact helpers that cannot be measured."""


def _sole_ids(m: mujoco.MjModel, feet) -> list[list[int]]:
    out = []
    for f in feet:
        ids = []
        for g in f.sole_geoms:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise ContactError(f"sole geom {g!r} not in the model")
            ids.append(gid)
        out.append(ids)
    return out


def sole_heights(m: mujoco.MjModel, q: np.ndarray, feet) -> np.ndarray:
    """``(n, F)`` height (m) of the lowest point of each foot's sole capsules, same formula as the F03 gate."""
    q = np.asarray(q, float)
    if q.ndim != 2 or q.shape[1] != m.nq:
        raise ContactError(f"q must be (n, {m.nq}), got {q.shape}")
    ids = _sole_ids(m, feet)
    d = mujoco.MjData(m)
    out = np.empty((len(q), len(ids)))
    for k in range(len(q)):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(m, d)
        for i, gs in enumerate(ids):
            out[k, i] = min(float(d.geom_xpos[g][2] - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * m.geom_size[g, 1]
                                  - m.geom_size[g, 0]) for g in gs)
    return out


def floor_lift(low: np.ndarray, flags: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """``(n, F)`` lift (m, >= 0) that puts every flagged sole of ``low`` (``sole_heights``) on the floor; zero on
    unflagged samples (their target is not used by the solver) and outside ``rows`` (boolean ``(n,)``)."""
    low, flags = np.asarray(low, float), np.asarray(flags, bool)
    if low.shape != flags.shape:
        raise ContactError(f"low {low.shape} and flags {flags.shape} differ")
    if not np.isfinite(low).all():
        raise ContactError("sole heights are not finite")
    dz = np.where(flags, np.maximum(0.0, -low), 0.0)
    if rows is not None:
        dz = np.where(np.asarray(rows, bool)[:, None], dz, 0.0)
    return dz


def stance_penetration(low: np.ndarray, flags: np.ndarray, span: tuple[int, int] | None = None) -> dict | None:
    """Deepest flagged-sole penetration below the floor over ``span`` (inclusive sample range): ``{"max_m",
    "sample", "foot"}`` (``max_m`` 0.0 when no flagged sole is below the floor); ``None`` when no flagged
    sample lies in ``span`` (not measured, never 0)."""
    low, flags = np.asarray(low, float), np.asarray(flags, bool)
    if low.shape != flags.shape:
        raise ContactError(f"low {low.shape} and flags {flags.shape} differ")
    a0, a1 = (0, len(low) - 1) if span is None else span
    if not (0 <= a0 <= a1 < len(low)):
        raise ContactError(f"span {span} outside the record")
    sl = slice(a0, a1 + 1)
    fl = flags[sl]
    if not fl.any():
        return None
    v = np.where(fl, low[sl], np.inf)
    if not np.isfinite(v[fl]).all():
        return None
    k, f = np.unravel_index(int(np.argmin(v)), v.shape)
    return {"max_m": float(max(0.0, -v[k, f])), "sample": int(a0 + k), "foot": int(f)}
