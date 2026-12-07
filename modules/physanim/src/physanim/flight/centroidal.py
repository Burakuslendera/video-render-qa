"""Horizontal CoM planning on the cart-table model (stage 1 of the two-stage solve).

With the CoM height ``z(t)``, the vertical force ``Fz = M (zdd + g)`` and the rate of angular momentum ``Ld`` about the
CoM frozen at the current motion, the centre of pressure is linear in the horizontal CoM path:

    p_k = c_k - s_k (c_{k+1} - 2 c_k + c_{k-1}) + l_k,   s_k = z_k / ((zdd_k + g) h^2),   l_k = (-Ld_y, Ld_x) / Fz

(the cart-table relation of Kajita et al. 2003 with an angular-momentum term). Keeping ``p_k`` inside the support
polygon, ``c`` ballistic (zero horizontal acceleration) on flight anchors and close to the current path is then a
convex quadratic programme with piecewise-linear constraints. It is solved by a semi-smooth Newton method on the
squared-hinge penalty (active set = violated half-planes, re-solved until the set stops changing), each step a
block-banded solve (4 unknowns per sample: c_x, c_y, L_x, L_y; bandwidth 2). The whole-body stage then tracks the planned path with
position-level rows, which are far better conditioned than CoP rows on second differences (the decomposition of
Dai, Valenzuela and Tedrake 2014: centroidal dynamics plus full kinematics).
"""
from __future__ import annotations

import numpy as np

from . import band
from .kin import rowsum

P_C = 2          # band width of the planning problem (stencil -1 .. 1)


def _add(A, rhs, blocks, w, r, k0):
    """Accumulate rows ``r + sum_o blocks[o] x[k + o]`` (weights ``w``) into the banded normal equations."""
    offs = sorted(blocks)
    K = r.shape[1]
    for o1 in offs:
        J1w = blocks[o1] * w[..., None]
        sl1 = slice(k0 + o1, k0 + o1 + K)
        rhs[:, sl1] -= np.einsum("bkri,bkr->bki", J1w, r)
        for o2 in offs:
            if o2 <= o1:
                A[:, sl1, o1 - o2] += np.swapaxes(J1w, -1, -2) @ blocks[o2]


def half_planes(hulls, n_max: int | None = None):
    """Pad per-sample hulls ``[R][K]`` (CCW vertex arrays or None) into outward normals ``N (R, K, V, 2)`` and
    offsets ``b (R, K, V)`` with ``N p <= b`` inside; padded rows are ``0 <= 1`` (never active)."""
    R = len(hulls)
    K = len(hulls[0]) if R else 0
    V = n_max or max([len(h) for row in hulls for h in row if h is not None] + [1])
    N = np.zeros((R, K, V, 2))
    b = np.ones((R, K, V))
    has = np.zeros((R, K), bool)
    for j in range(R):
        for k in range(K):
            h = hulls[j][k]
            if h is None or len(h) < 3:
                continue
            a = np.asarray(h, float)
            ed = np.roll(a, -1, axis=0) - a
            ln = np.hypot(ed[:, 0], ed[:, 1])
            ok = ln > 1e-12
            nrm = np.stack([ed[:, 1], -ed[:, 0]], -1)[ok] / ln[ok, None]
            v = len(nrm)
            N[j, k, :v] = nrm
            b[j, k, :v] = (nrm * a[ok]).sum(1)
            has[j, k] = True
    return N, b, has


def _cop(x, s, Fz, h):
    """CoP at interior samples 1 .. n-2 of ``x = (c_x, c_y, L_x, L_y)`` (R, n, 4)."""
    c, L = x[..., :2], x[..., 2:]
    Ld = (L[:, 2:] - L[:, :-2]) / (2 * h)
    return (c[:, 1:-1] - s[:, 1:-1, None] * (c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2])
            + np.stack([-Ld[..., 1], Ld[..., 0]], -1) / Fz[:, 1:-1, None])


def plan(c0, L0, z, Fz, cop_ok, N, b, ballistic, L_const, fixed, *, h: float, mass: float,
         sigma_m: float = 0.02, acc_sigma_mps2: float = 2.0, sigma_L: float = 0.5, Ld_sigma: float = 20.0,
         cop_sigma_m: float = 5e-4, margin_m: float = 0.005, tol_mps2: float = 5e-3, tol_L: float = 1e-4,  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; centroidal planner margin and convergence tolerances)
         max_iter: int = 40, span=None):
    """Plan the horizontal CoM path and the horizontal angular momentum of ``R`` candidates over ``n`` samples.

    ``c0 (R, n, 2)``, ``L0 (R, n, 2)`` current path and angular momentum (x, y) about the CoM, ``z, Fz (R, n)`` CoM
    height and vertical force (frozen), ``cop_ok (R, n)`` samples with a CoP constraint, ``N, b`` their half-planes,
    ``ballistic (R, n)`` flight anchors (zero horizontal acceleration), ``L_const (R, n)`` anchors k with
    ``L[k+1] = L[k]``, ``fixed (R, n)`` samples that keep their current values. Newton on the convex, C1
    squared-hinge objective with a backtracking line search. Returns ``(c, L, info)``.

    Every candidate is iterated on its own: it stops at its own convergence (or stall, or failed factorisation) and is
    then frozen, so its path does not depend on which other candidates share the call (a candidate that has
    converged is not moved by the slower ones). ``info`` holds ``iterations`` (the largest count), ``iterations_each``,
    ``failed`` (the normal equations of that candidate were not positive definite; its path is the input) and the
    per-candidate ``converged`` / ``stalled`` flags and ``cost`` (the objective of each candidate at the returned path).

    ``span (R, n)`` marks the samples of each candidate's own solve range (default: all). The acceleration and
    angular-momentum-rate rows only exist where their whole stencil lies inside it, as they would in a plan of that
    range alone, so the samples of a batch window that belong to another candidate are exactly decoupled (zero
    blocks) and the result of a candidate does not depend on how wide the batch window is."""
    c0 = np.asarray(c0, float)
    L0 = np.asarray(L0, float)
    R, n, _ = c0.shape
    if n < 3:
        raise ValueError("plan: need at least 3 samples")
    for name, x in (("c0", c0), ("L0", L0), ("z", z), ("Fz", Fz)):
        if not np.isfinite(np.asarray(x)).all():
            raise ValueError(f"plan: {name} is not finite")
    cop_ok = np.asarray(cop_ok, bool) & (np.asarray(Fz) > 0)
    Fz = np.where(Fz > 0, Fz, mass * 9.81)
    s = z * mass / Fz / h ** 2
    x0 = np.concatenate([c0, L0], -1)
    x = x0.copy()
    fixed = np.asarray(fixed, bool)
    ks = np.arange(1, n - 1)
    sk, Fk = s[:, ks], Fz[:, ks]
    Nk, bk = N[:, ks], b[:, ks] - margin_m
    okk = cop_ok[:, ks]
    ball = np.asarray(ballistic, bool)[:, ks]
    lc = np.asarray(L_const, bool)[:, :n - 1]
    V = N.shape[2]
    # quadratic part: Hessian A0 and gradient function
    A0 = np.zeros((R, n, P_C + 1, 4, 4))
    w_ref = np.where(fixed[..., None], 1e12, np.r_[[1.0 / sigma_m ** 2] * 2, [1.0 / sigma_L ** 2] * 2])
    A0[:, :, 0] += w_ref[..., None] * np.eye(4)
    D2 = {-1: 1.0, 0: -2.0, 1: 1.0}
    span = np.ones((R, n), bool) if span is None else np.asarray(span, bool)
    w_acc = np.where(ball, 1.0 / tol_mps2 ** 2, 1.0 / acc_sigma_mps2 ** 2) / h ** 4
    w_acc = np.where(span[:, :-2] & span[:, 1:-1] & span[:, 2:], w_acc, 0.0)
    E2 = np.diag([1.0, 1.0, 0.0, 0.0])
    for o1, c1 in D2.items():
        for o2, c2 in D2.items():
            if o2 <= o1:
                A0[:, ks + o1, o1 - o2] += (c1 * c2 * w_acc)[..., None, None] * E2
    kd = np.arange(n - 1)
    w_ld = np.where(lc, 1.0 / tol_L ** 2, 1.0 / (Ld_sigma * h) ** 2)
    w_ld = np.where(span[:, :-1] & span[:, 1:], w_ld, 0.0)
    EL = np.diag([0.0, 0.0, 1.0, 1.0])
    for (o1, c1) in ((0, -1.0), (1, 1.0)):
        for (o2, c2) in ((0, -1.0), (1, 1.0)):
            if o2 <= o1:
                A0[:, kd + o1, o1 - o2] += (c1 * c2 * w_ld)[..., None, None] * EL
    acc0 = c0[:, 2:] - 2 * c0[:, 1:-1] + c0[:, :-2]
    dL0 = L0[:, 1:] - L0[:, :-1]
    # CoP rows: d viol / d x[k + o]
    Bc = np.zeros((R, n - 2, V, 3, 4))         # offsets -1, 0, 1 -> index o + 1
    for o, cf in ((-1, -sk), (0, 1 + 2 * sk), (1, -sk)):
        Bc[..., o + 1, 0:2] = cf[..., None, None] * Nk
    # Ld term: (-Ld_y, Ld_x) / Fz with Ld = (L[k+1] - L[k-1]) / 2h -> n . p gets (-n_x dLy + n_y dLx) / (2 h Fz)
    gL = 1.0 / (2 * h * Fk)[..., None]
    for o, sg in ((-1, -1.0), (1, 1.0)):
        Bc[..., o + 1, 2] += sg * Nk[..., 1] * gL
        Bc[..., o + 1, 3] += -sg * Nk[..., 0] * gL
    Bc /= cop_sigma_m

    def parts(x):
        viol = np.einsum("bkvi,bki->bkv", Nk, _cop(x, s, Fz, h)) - bk
        hinge = np.where(okk[..., None], np.maximum(viol, 0.0), 0.0) / cop_sigma_m
        acc = x[:, 2:, :2] - 2 * x[:, 1:-1, :2] + x[:, :-2, :2]
        ra = np.where(ball[..., None], acc, acc - acc0)
        rl = np.where(lc[..., None], x[:, 1:, 2:] - x[:, :-1, 2:], x[:, 1:, 2:] - x[:, :-1, 2:] - dL0)
        f = (0.5 * rowsum(w_ref * (x - x0) ** 2) + 0.5 * rowsum(w_acc[..., None] * ra ** 2)
             + 0.5 * rowsum(w_ld[..., None] * rl ** 2) + 0.5 * rowsum(hinge * hinge))
        return f, viol, ra, rl, hinge

    conv = np.zeros(R, bool)
    stalled = np.zeros(R, bool)
    failed = np.zeros(R, bool)
    done = np.zeros(R, bool)
    n_it = np.zeros(R, int)
    f, viol, ra, rl, hinge = parts(x)
    it = 0
    for it in range(1, max_iter + 1):
        live = ~done
        act = (hinge > 0).astype(float)
        A = A0.copy()
        rhs = -w_ref * (x - x0)
        for o, cf in D2.items():
            rhs[:, ks + o, :2] -= cf * w_acc[..., None] * ra
        rhs[:, kd, 2:] += w_ld[..., None] * rl
        rhs[:, kd + 1, 2:] -= w_ld[..., None] * rl
        for o1 in (-1, 0, 1):
            J1 = Bc[..., o1 + 1, :] * act[..., None]
            rhs[:, ks + o1] -= np.einsum("bkvi,bkv->bki", J1, hinge)
            for o2 in (-1, 0, 1):
                if o2 <= o1:
                    A[:, ks + o1, o1 - o2] += np.einsum("bkvi,bkvj->bkij", J1, Bc[..., o2 + 1, :])
        dx, solved = band.solve_each(A, rhs)
        failed |= live & ~solved
        done |= failed
        live = ~done
        alpha = np.ones(R)
        x_new = x + dx
        f_new, *_ = parts(x_new)
        for _ in range(12):
            bad = live & ~(f_new <= f + 1e-12 * np.abs(f))
            if not bad.any():
                break
            alpha = np.where(bad, alpha * 0.5, alpha)
            x_new = x + alpha[:, None, None] * dx
            f_new, *_ = parts(x_new)
        took = live & (f_new <= f)
        dec = np.where(took, f - f_new, 0.0)
        x = np.where(took[:, None, None], x_new, x)
        f, viol, ra, rl, hinge = parts(x)
        # converged: a full Newton step with a negligible decrease, or a negligible step; a failed line search
        # (no decrease at all) is "stalled", never converged
        tiny = np.abs(dx).max(axis=(1, 2)) <= 1e-9 * (1.0 + np.abs(x).max(axis=(1, 2)))
        conv_now = (took & (alpha == 1.0) & (dec <= 1e-9 * np.maximum(f, 1.0))) | tiny
        stalled_now = ~took & ~conv_now
        n_it[live] = it
        fin = live & (conv_now | stalled_now)
        conv = np.where(fin, conv_now, conv)
        stalled = np.where(fin, stalled_now, stalled)
        done |= fin
        if done.all():
            break
    worst = np.where(okk, (viol - margin_m).max(-1), -np.inf).max(1)      # viol is against b - margin
    return x[..., :2], x[..., 2:], dict(iterations=it, iterations_each=n_it, max_violation_m=worst,
                                        converged=conv & ~stalled & ~failed, stalled=stalled, failed=failed,
                                        active=int((hinge > 0).sum()), cost=f)
