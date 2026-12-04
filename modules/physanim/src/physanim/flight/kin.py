"""Vectorised qpos arithmetic and per-sample kinematics for the flight solver.

Model contract (same as :mod:`physanim.model`): joint 0 is the free root, every other joint a hinge. Velocities
follow MuJoCo: ``qvel[0:3]`` world-frame linear velocity of the root origin, ``qvel[3:6]`` root angular velocity
in the root body frame, ``qvel[6:]`` hinge rates.

``diff_pos`` / ``integrate_pos`` are numpy versions of ``mj_differentiatePos`` / ``mj_integratePos`` for this
layout (tested against MuJoCo to 1e-12), so a whole trajectory is handled in one call.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import math

import numpy as np


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_conj(a: np.ndarray) -> np.ndarray:
    return a * np.array([1.0, -1.0, -1.0, -1.0])


def quat_log(q: np.ndarray) -> np.ndarray:
    """Rotation vector of a unit quaternion (shortest arc, as ``mju_quat2Vel`` with dt = 1)."""
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    ang = 2.0 * np.arctan2(s, q[..., 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(s > 1e-15, ang / np.where(s > 1e-15, s, 1.0), 2.0)
    return v * f[..., None]


def quat_exp(r: np.ndarray) -> np.ndarray:
    """Unit quaternion of a rotation vector."""
    a = np.linalg.norm(r, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(a > 1e-15, np.sin(0.5 * a) / np.where(a > 1e-15, a, 1.0), 0.5)
    return np.concatenate([np.cos(0.5 * a)[..., None], r * f[..., None]], axis=-1)


def diff_pos(q1: np.ndarray, q2: np.ndarray, dt: float) -> np.ndarray:
    """``mj_differentiatePos`` for a free root + hinges: the qvel that moves ``q1`` to ``q2`` in ``dt``."""
    out = np.empty(q1.shape[:-1] + (q1.shape[-1] - 1,))
    out[..., 0:3] = (q2[..., 0:3] - q1[..., 0:3]) / dt
    out[..., 3:6] = quat_log(quat_mul(quat_conj(q1[..., 3:7]), q2[..., 3:7])) / dt
    out[..., 6:] = (q2[..., 7:] - q1[..., 7:]) / dt
    return out


def rowsum(x: np.ndarray) -> np.ndarray:
    """Exactly rounded sum of every batch entry ``x[b]`` (any shape after the first axis), ``(B,)``.

    The cost of a candidate must not depend on how many zero terms its arrays are padded with (the window of the
    batch is the union of the windows of its candidates): ``np.einsum`` / ``np.sum`` add in an order that depends on
    the array length and alignment, so the last bits of a merit would change with the batch, and the comparisons of
    merits (accepted step, settled) with them. ``math.fsum`` returns the correctly rounded sum whatever the order.
    """
    out = np.empty(x.shape[0])
    for b in range(x.shape[0]):
        try:
            out[b] = math.fsum(x[b].ravel().tolist())
        except (OverflowError, ValueError):     # finite terms whose sum overflows, or inf - inf: as np.sum (inf / nan)
            with np.errstate(all="ignore"):
                out[b] = float(np.sum(x[b], dtype=float))
    return out


def integrate_pos(q: np.ndarray, v: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """``mj_integratePos`` for a free root + hinges (root quaternion renormalised)."""
    out = np.array(q, dtype=float, copy=True)
    out[..., 0:3] += v[..., 0:3] * dt
    qq = quat_mul(q[..., 3:7], quat_exp(v[..., 3:6] * dt))
    out[..., 3:7] = qq / np.linalg.norm(qq, axis=-1, keepdims=True)
    out[..., 7:] += v[..., 6:] * dt
    return out


def fd_vel_acc(q: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Central first and second differences on the sample grid, for samples 1 .. n-2 of ``q`` (..., n, nq).

    ``v_k = (s_k + s_{k+1}) / 2``, ``a_k = (s_{k+1} - s_k) / h`` with ``s_k = diff_pos(q_{k-1}, q_k) / 1``: the
    velocity and acceleration of the local quadratic through three samples. Returns arrays of length n - 2.
    """
    s = diff_pos(q[..., :-1, :], q[..., 1:, :], h)      # (n-1): rate between k and k+1
    v = 0.5 * (s[..., :-1, :] + s[..., 1:, :])
    a = (s[..., 1:, :] - s[..., :-1, :]) / h
    return v, a


@dataclass(frozen=True)
class FootGeom:
    """Resolved foot: body id and sole capsule geom ids."""
    column: int          # contact-flag column
    body: int
    geoms: tuple[int, ...]


@dataclass
class SampleKin:
    """Per-sample kinematics of K samples restricted to the selected dofs ``sel`` (nvs columns)."""
    com: np.ndarray        # (K, 3)
    Jc: np.ndarray         # (K, 3, nvs)   d com / d qvel-space perturbation
    H: np.ndarray          # (K, 3, nvs)   angular momentum matrix about the CoM (world frame)
    Hfull: np.ndarray      # (K, 3, nv)
    foot_pos: np.ndarray   # (K, F, 3)     foot body origin
    foot_quat: np.ndarray  # (K, F, 4)
    Jfoot: np.ndarray      # (K, F, 6, nvs) [jacp; jacr] of the foot body
    sole_low: np.ndarray   # (K, F)        lowest point of the foot's sole capsules (z, m)
    Jsole: np.ndarray      # (K, F, nvs)   d sole_low / d perturbation
    hull_pts: np.ndarray   # (K, F, P, 2)  support points of the sole capsules (floor plane)
    root_pos: np.ndarray   # (K, 3)
    root_R: np.ndarray     # (K, 3, 3)


def capsule_ok(m: mujoco.MjModel, g: int) -> bool:
    return int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)


def sample_kinematics(m: mujoco.MjModel, d: mujoco.MjData, q: np.ndarray, sel: np.ndarray, root_body: int,
                      feet: tuple[FootGeom, ...]) -> SampleKin:
    """Forward kinematics, CoM Jacobian (``mj_jacSubtreeCom``), centroidal angular momentum matrix
    (``mj_angmomMat``) and foot quantities for every row of ``q`` (K, nq)."""
    K = q.shape[0]
    nv = m.nv
    F = len(feet)
    P = max((4 * 2 * len(f.geoms) for f in feet), default=0)
    com = np.empty((K, 3))
    Jc = np.empty((K, 3, nv))
    H = np.empty((K, 3, nv))
    fpos = np.empty((K, F, 3))
    fquat = np.empty((K, F, 4))
    Jf = np.empty((K, F, 6, nv))
    low = np.empty((K, F))
    Js = np.empty((K, F, nv))
    hull = np.full((K, F, P, 2), np.nan)
    rpos = np.empty((K, 3))
    rR = np.empty((K, 3, 3))
    jp = np.empty((3, nv))
    jr = np.empty((3, nv))
    dirs = np.array([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
    for k in range(K):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        com[k] = d.subtree_com[root_body]
        mujoco.mj_jacSubtreeCom(m, d, Jc[k], root_body)
        mujoco.mj_angmomMat(m, d, H[k], root_body)
        rpos[k] = d.xpos[root_body]
        rR[k] = d.xmat[root_body].reshape(3, 3)
        for i, f in enumerate(feet):
            fpos[k, i] = d.xpos[f.body]
            fquat[k, i] = d.xquat[f.body]
            mujoco.mj_jacBody(m, d, jp, jr, f.body)
            Jf[k, i, 0:3] = jp
            Jf[k, i, 3:6] = jr
            best, bpt = np.inf, None
            pts = []
            for g in f.geoms:
                R = d.geom_xmat[g].reshape(3, 3)
                c0 = d.geom_xpos[g]
                hl = m.geom_size[g, 1]
                rad = m.geom_size[g, 0]
                for sg in (-1.0, 1.0):
                    e = c0 + sg * hl * R[:, 2]
                    if e[2] - rad < best:
                        best, bpt = e[2] - rad, e.copy()
                    pts.extend(e[:2] + rad * dirs)
            low[k, i] = best
            mujoco.mj_jac(m, d, jp, jr, bpt, f.body)
            Js[k, i] = jp[2]
            hull[k, i, :len(pts)] = np.asarray(pts)
    return SampleKin(com=com, Jc=Jc[:, :, sel], H=H[:, :, sel], Hfull=H, foot_pos=fpos, foot_quat=fquat,
                     Jfoot=Jf[:, :, :, sel], sole_low=low, Jsole=Js[:, :, sel], hull_pts=hull, root_pos=rpos,
                     root_R=rR)
