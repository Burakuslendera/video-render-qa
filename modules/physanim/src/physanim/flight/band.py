"""Batched block-banded Cholesky solver (numpy only, no scipy).

A symmetric positive definite matrix of ``n x n`` blocks of size ``m``, nonzero only for ``|i - j| <= p`` blocks,
is stored by its lower block band: ``A[b, i, j]`` is the block ``(i, i - j)`` of system ``b`` (``j = 0`` is the
diagonal). Blocks with ``i - j < 0`` are ignored. All ``B`` systems are factorised together: every step works on
``(B, m, m)`` stacks, so the Python loop runs over ``n`` once for the whole batch (cost ``n p^2 m^3`` per system).

This is the normal-equation solver of a least-squares problem whose rows only couple samples that are at most
``p`` apart in time (a time-major unknown ordering).
"""
from __future__ import annotations

import numpy as np


class BandError(ValueError):
    """Not a batch of symmetric positive definite block-banded systems."""


def _check(A: np.ndarray) -> tuple[int, int, int, int]:
    if not isinstance(A, np.ndarray) or A.ndim != 5 or A.shape[3] != A.shape[4]:
        raise BandError("A must have shape (B, n, p + 1, m, m)")
    if not np.isfinite(A).all():
        raise BandError("A has non-finite entries")
    B, n, p1, m, _ = A.shape
    return B, n, p1 - 1, m


def cholesky(A: np.ndarray) -> np.ndarray:
    """Lower block-band Cholesky factor ``L`` (same storage as ``A``) with ``L L^T = A``.

    Raises :class:`BandError` if a system is not positive definite (the whole batch is rejected; callers that
    must keep the other systems solve them again without the bad one).
    """
    B, n, p, m = _check(A)
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(min(p, i), 0, -1):            # block (i, c), c = i - j, left to right
            c = i - j
            S = A[:, i, j].copy()
            for t in range(1, p - j + 1):            # l = c - t: L[i, l] (index j + t) and L[c, l] (index t)
                if c - t < 0:
                    break
                S -= L[:, i, j + t] @ np.swapaxes(L[:, c, t], -1, -2)
            # X L_cc^T = S  ->  L_cc X^T = S^T
            L[:, i, j] = np.swapaxes(np.linalg.solve(L[:, c, 0], np.swapaxes(S, -1, -2)), -1, -2)
        S = A[:, i, 0].copy()
        for t in range(1, min(p, i) + 1):
            S -= L[:, i, t] @ np.swapaxes(L[:, i, t], -1, -2)
        try:
            L[:, i, 0] = np.linalg.cholesky(S)
        except np.linalg.LinAlgError as ex:
            raise BandError(f"block row {i} is not positive definite") from ex
    return L


def solve_factored(L: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``L L^T x = rhs`` with ``rhs`` of shape (B, n, m)."""
    B, n, p1, m, _ = L.shape
    p = p1 - 1
    if rhs.shape != (B, n, m):
        raise BandError(f"rhs must have shape {(B, n, m)}, got {rhs.shape}")
    y = np.empty_like(rhs)
    for i in range(n):
        r = rhs[:, i].copy()
        for t in range(1, min(p, i) + 1):
            r -= np.einsum("bij,bj->bi", L[:, i, t], y[:, i - t])
        y[:, i] = np.linalg.solve(L[:, i, 0], r[..., None])[..., 0]
    x = np.empty_like(rhs)
    for i in range(n - 1, -1, -1):
        r = y[:, i].copy()
        for t in range(1, min(p, n - 1 - i) + 1):
            r -= np.einsum("bji,bj->bi", L[:, i + t, t], x[:, i + t])
        x[:, i] = np.linalg.solve(np.swapaxes(L[:, i, 0], -1, -2), r[..., None])[..., 0]
    return x


def solve(A: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """``A x = rhs`` for a batch of block-banded SPD systems (see the module docstring)."""
    return solve_factored(cholesky(A), rhs)


def solve_each(A: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``A x = rhs`` per system, with a failed system never taking the others down.

    Returns ``(x, ok)``: ``ok[b]`` is False for a system that is not symmetric positive definite (or has
    non-finite entries); its ``x[b]`` is zero. The whole batch is tried first; only when that raises
    :class:`BandError` are the systems solved one by one, so the result of a system never depends on which other
    systems share its batch (``solve`` rejects the whole batch for one bad member).
    """
    B = A.shape[0]
    try:
        return solve(A, rhs), np.ones(B, bool)
    except BandError:
        pass
    x = np.zeros(rhs.shape)
    ok = np.zeros(B, bool)
    for b in range(B):
        try:
            x[b] = solve(A[b:b + 1], rhs[b:b + 1])[0]
            ok[b] = True
        except BandError:
            pass
    return x, ok


def to_dense(A: np.ndarray) -> np.ndarray:
    """Dense (B, n m, n m) matrices of a block band (tests and diagnostics)."""
    B, n, p, m = _check(A)
    D = np.zeros((B, n * m, n * m))
    for i in range(n):
        for j in range(0, min(p, i) + 1):
            c = i - j
            D[:, i * m:(i + 1) * m, c * m:(c + 1) * m] = A[:, i, j]
            if j:
                D[:, c * m:(c + 1) * m, i * m:(i + 1) * m] = np.swapaxes(A[:, i, j], -1, -2)
    return D
