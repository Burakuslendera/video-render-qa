"""Cubic-spline resampling of a key table to a dense time grid with velocities and accelerations.

Every qpos coordinate is interpolated by its own cubic spline. Root orientation: the four quaternion
components are made sign-continuous, splined, renormalised, and turned into the body angular velocity
``w = 2 vec(q* dq)`` and acceleration ``2 vec(q* ddq)`` (MuJoCo free-joint convention: angular velocity in
the body frame, linear velocity of the body origin in the world frame).

End conditions: ``"not-a-knot"`` (default) reproduces any cubic exactly, so a ballistic (parabolic) root
keeps its acceleration up to the clip ends. ``"natural"`` (zero second derivative at both ends) is
available for comparison; it forces zero acceleration at the first and last key. With 3 keys not-a-knot
gives the parabola through them; with 2 keys the result is linear (a warning is issued).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


def spline_second_derivatives(t, Y, end: str = "not-a-knot") -> np.ndarray:
    """Second derivatives M (n x k) of the cubic spline through (t, Y[:, i]) for every column i."""
    t = np.asarray(t, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = len(t)
    if n < 2:
        raise ValueError("need at least 2 keys")
    h = np.diff(t)
    if (h <= 0).any():
        raise ValueError("key times must increase")
    if end not in ("natural", "not-a-knot"):
        raise ValueError(f"unknown end condition '{end}'")
    if n == 2:
        warnings.warn("2 keys: linear interpolation, zero acceleration", stacklevel=2)
        end = "natural"
    A = np.zeros((n, n))
    B = np.zeros((n, Y.shape[1]))
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = (h[i - 1], 2 * (h[i - 1] + h[i]), h[i])
        B[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    if end == "natural":
        A[0, 0] = A[-1, -1] = 1.0
    elif end == "not-a-knot" and n == 3:
        # the unique parabola through 3 keys (constant second derivative), so a ballistic root stays exact
        A[0, 0:2] = (1.0, -1.0)
        A[-1, 1:3] = (1.0, -1.0)
    elif end == "not-a-knot":
        # third derivative continuous across the second and the second-to-last key
        A[0, 0:3] = (h[1], -(h[0] + h[1]), h[0])
        A[-1, n - 3:n] = (h[-1], -(h[-2] + h[-1]), h[-2])
    else:
        raise ValueError(f"unknown end condition '{end}'")
    return np.linalg.solve(A, B)


def spline_eval(t, Y, M2, tq):
    """Value, first and second derivative of the spline at the query times ``tq``."""
    t = np.asarray(t, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    tq = np.asarray(tq, float)
    i = np.clip(np.searchsorted(t, tq, side="right") - 1, 0, len(t) - 2)
    h = (t[i + 1] - t[i])[:, None]
    a = t[i + 1][:, None] - tq[:, None]
    b = tq[:, None] - t[i][:, None]
    y = (M2[i] * a ** 3 + M2[i + 1] * b ** 3) / (6 * h) + (Y[i] / h - M2[i] * h / 6) * a \
        + (Y[i + 1] / h - M2[i + 1] * h / 6) * b
    dy = (-M2[i] * a ** 2 + M2[i + 1] * b ** 2) / (2 * h) - (Y[i] / h - M2[i] * h / 6) + (Y[i + 1] / h - M2[i + 1] * h / 6)
    ddy = (M2[i] * a + M2[i + 1] * b) / h
    return y, dy, ddy


def qmul(a, b):
    """Row-wise quaternion product (w x y z)."""
    w1, x1, y1, z1 = np.asarray(a, float).T
    w2, x2, y2, z2 = np.asarray(b, float).T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=1)


@dataclass
class Dense:
    ts: np.ndarray        # (n,) times
    q: np.ndarray         # (n, nq) positions (quaternion renormalised)
    v: np.ndarray         # (n, nv) velocities
    a: np.ndarray         # (n, nv) accelerations
    key_index: np.ndarray  # (n,) index of the nearest key for every dense sample


def resample_free_root(tk, Q, dt: float, hinge_qpos: list[int], hinge_dof: list[int], nv: int,
                       end: str = "not-a-knot", ranges=None) -> Dense:
    """Resample a key qpos table (free root at qpos[0:7], dof[0:6]; hinges given by their addresses).

    ``ranges`` (list of (lo, hi) per hinge) clips dense hinge positions into the joint range."""
    tk = np.asarray(tk, float)
    Q = np.array(Q, float, copy=True)
    for k in range(1, len(Q)):
        if Q[k, 3:7] @ Q[k - 1, 3:7] < 0:
            Q[k, 3:7] *= -1
    n = int(round((tk[-1] - tk[0]) / dt)) + 1
    ts = tk[0] + dt * np.arange(n)
    ts[-1] = min(ts[-1], tk[-1])
    M2 = spline_second_derivatives(tk, Q, end)
    q, dq, ddq = spline_eval(tk, Q, M2, ts)
    qn = np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 3:7] /= qn
    qd = dq[:, 3:7] / qn
    qd -= np.sum(qd * q[:, 3:7], 1, keepdims=True) * q[:, 3:7]
    qdd = ddq[:, 3:7] / qn
    conj = q[:, 3:7] * np.array([1, -1, -1, -1.0])
    v = np.zeros((n, nv))
    a = np.zeros((n, nv))
    v[:, 0:3] = dq[:, 0:3]
    a[:, 0:3] = ddq[:, 0:3]
    v[:, 3:6] = 2 * qmul(conj, qd)[:, 1:]
    a[:, 3:6] = 2 * qmul(conj, qdd)[:, 1:]
    for i, (qa, da) in enumerate(zip(hinge_qpos, hinge_dof)):
        v[:, da] = dq[:, qa]
        a[:, da] = ddq[:, qa]
        if ranges is not None:
            lo, hi = ranges[i]
            q[:, qa] = np.clip(q[:, qa], lo, hi)
    step = float(np.median(np.diff(tk)))
    key_index = np.clip(np.round((ts - tk[0]) / step).astype(int), 0, len(tk) - 1)
    return Dense(ts, q, v, a, key_index)
