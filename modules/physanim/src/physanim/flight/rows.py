"""Least-squares rows of the flight solver and their block-banded normal equations.

Index conventions for one solve window ``[lo, hi]`` (``nW`` samples): window index ``k`` is sample ``lo + k``;
kinematics are evaluated at samples ``lo - 2 .. hi + 2`` (index ``e = k + 2``); velocities at ``lo - 1 .. hi + 1``
(``L`` index ``k + 1``). A row anchored at ``k`` with stencil offset ``o`` has a Jacobian block on unknown ``k + o``.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .kin import diff_pos, fd_vel_acc, quat_conj, quat_log, quat_mul, rowsum, sample_kinematics

H = 1.0 / 600.0
P_BAND = 4
GROUPS = ("prior", "jerk", "com", "L", "cxy", "zmp", "fz", "edge", "foot", "sole", "limit")
DEFAULT_GROUPS = ("prior", "jerk", "com", "L", "cxy", "fz", "edge", "foot", "sole", "limit")
FIXED_W = 1e12


@dataclass
class Problem:
    """Static part of a chunk: window, masks and stance-foot targets of every candidate."""
    lo: int
    hi: int
    free: np.ndarray        # (Bc, nW) unknown may move (inside a window, not an edge sample)
    stance: np.ndarray      # (Bc, nW) some foot flagged
    flags: np.ndarray       # (Bc, nW, F)
    jerk_ok: np.ndarray     # (Bc, nW) jerk row anchored at k allowed (does not straddle a flag edge)
    com_anchor: np.ndarray  # (Bc, nW) J2 row anchors (flight samples a .. b)
    L_anchor: np.ndarray    # (Bc, nW) J3 row anchors (a .. b - 1)
    tgt_pos: np.ndarray     # (Bc, K, F, 3) stance-foot targets (kinematics index)
    tgt_quat: np.ndarray    # (Bc, K, F, 4)
    Q0: np.ndarray          # (Bc, n, nq) input motion (prior)
    com0: np.ndarray | None = None      # (Bc, K, 3) CoM of the input motion (kinematics index), "edge" rows
    cxy_tgt: np.ndarray | None = None   # (Bc, nW, 2) planned horizontal CoM path (stage 1), tracked by "cxy" rows
    Lxy_tgt: np.ndarray | None = None   # (Bc, nW, 2) planned horizontal angular momentum about the CoM
    own: np.ndarray | None = None       # (Bc, nW) samples of the candidate's own solve range (its windows, edges included)

    @property
    def nW(self) -> int:
        return self.hi - self.lo + 1


@dataclass
class Eval:
    A: np.ndarray           # (R, nW, P_BAND + 1, nvs, nvs)
    rhs: np.ndarray         # (R, nW, nvs)
    merit: np.ndarray       # (R,)
    parts: dict             # group -> (R,) cost
    com_err: np.ndarray     # (R,) max |CoM second difference + g| over J2 anchors, m/s^2
    L_err: np.ndarray       # (R,) max |L[k+1] - L[k]| over J3 anchors, N m s
    rc: np.ndarray          # (R, nW - 2, 3) scaled J2 residual (no multiplier shift)
    rl: np.ndarray          # (R, nW - 3, 3) scaled J3 residual
    zmp_rows: np.ndarray    # (R,) CoP rows outside the target at this motion
    cop_frac: np.ndarray    # (R,) model CoP > 0.02 m outside among stance samples with Fz >= 0.3 BW (acceptance proxy)
    finite: np.ndarray      # (R,) everything finite
    ineqs: list             # one-sided row sets (:class:`Ineq`), solved by the active-set subproblem


def _add(A, rhs, cost, blocks, w, r, k0):
    offs = sorted(blocks)
    K = r.shape[1]
    cost += 0.5 * rowsum(w * (r * r))
    for o1 in offs:
        J1w = blocks[o1] * w[..., None]
        sl1 = slice(k0 + o1, k0 + o1 + K)
        rhs[:, sl1] -= np.einsum("bkri,bkr->bki", J1w, r)
        for o2 in offs:
            if o2 <= o1:
                A[:, sl1, o1 - o2] += np.swapaxes(J1w, -1, -2) @ blocks[o2]


def evaluate(st, cfg, pb: Problem, idx: list[int], Q: np.ndarray, mu_c: np.ndarray, mu_L: np.ndarray,
             groups=GROUPS) -> Eval:
    """Rows and normal equations of candidates ``idx`` at their motions ``Q[idx]``."""
    m = st.m
    d = mujoco.MjData(m)
    lo, nW = pb.lo, pb.nW
    K = nW + 4
    e0 = lo - 2
    R = len(idx)
    nvs = len(st.sel)
    kins = [sample_kinematics(m, d, Q[i, e0:e0 + K], st.sel, st.root, st.feet) for i in idx]
    finite = np.array([all(np.isfinite(x).all() for x in (k.com, k.Jc, k.H, k.Jfoot, k.sole_low)) for k in kins])
    Qr = Q[idx]
    A = np.zeros((R, nW, P_BAND + 1, nvs, nvs))
    rhs = np.zeros((R, nW, nvs))
    parts = {g: np.zeros(R) for g in GROUPS}
    V, _ = fd_vel_acc(Qr[:, e0:e0 + K], H)
    com = np.stack([k.com for k in kins])
    Jc = np.stack([k.Jc for k in kins])
    Hm = np.stack([k.H for k in kins])
    Hf = np.stack([k.Hfull for k in kins])
    L = np.einsum("bkij,bkj->bki", Hf[:, 1:-1], V)
    finite &= np.isfinite(L).all(axis=(1, 2)) & np.isfinite(V).all(axis=(1, 2))
    dev = diff_pos(pb.Q0[idx, lo:lo + nW], Qr[:, lo:lo + nW], 1.0)[..., st.sel]
    fr = pb.free[idx]
    own = pb.own[idx] if pb.own is not None else np.ones_like(fr)
    sig = st.sigma
    ii = np.arange(nvs)
    # prior (fixed samples get a huge weight: they do not move)
    wpri = np.where(fr[..., None], 1.0 / sig ** 2, FIXED_W)
    A[:, :, 0, ii, ii] += wpri
    rhs -= wpri * dev
    parts["prior"] += 0.5 * rowsum(np.where(fr[..., None], wpri, 0.0) * (dev * dev))
    # jerk on the deviation, stencil -1..2, cut at flag edges
    if "jerk" in groups:
        cj = {-1: -1.0, 0: 3.0, 1: -3.0, 2: 1.0}
        ks = np.arange(1, nW - 2)
        # a stencil with at least one free sample: the stencils that reach into the fixed edge samples tie the
        # free motion to them (without them the deviation could step at the window boundary in one sample)
        inside = fr[:, ks - 1] | fr[:, ks] | fr[:, ks + 1] | fr[:, ks + 2]
        # a row exists only where its whole stencil lies in the candidate's own range (as in a solo solve, whose
        # window is that range), so that no row reaches a fixed sample outside it: batch independence for any edge
        inside &= own[:, ks - 1] & own[:, ks + 2]
        # the cut at a flag edge applies to the root translation only, and to the one stencil that carries an
        # acceleration step (contact force on / off), so that a one-sample impulse is not free; rotation and
        # hinges stay smooth, else single-sample joint kinks appear whose analytic CoM acceleration (mj_inverse)
        # differs from the sampled one
        jok = np.repeat(inside[..., None], nvs, -1)
        jok[..., 0:3] &= pb.jerk_ok[idx][:, ks, None]
        js = np.r_[[cfg.jerk_lin_mps3] * 3, [cfg.jerk_ang_rps3] * (nvs - 3)] * H ** 3
        wj = jok.astype(float) / js ** 2
        rj = sum(cj[o] * dev[:, ks + o] for o in cj)
        parts["jerk"] += 0.5 * rowsum(wj * (rj * rj))
        for o1 in cj:
            rhs[:, ks + o1] -= cj[o1] * wj * rj
            for o2 in cj:
                if o2 <= o1:
                    A[:, (ks + o1)[:, None], o1 - o2, ii[None, :], ii[None, :]] += cj[o1] * cj[o2] * wj
    # J2: CoM ballistic, anchors 1 .. nW-2
    ka = np.arange(1, nW - 1)
    e = ka + 2
    ca = pb.com_anchor[idx][:, ka]
    rc_raw = (com[:, e + 1] - 2 * com[:, e] + com[:, e - 1]) / H ** 2
    rc_raw[..., 2] += st.g
    sc = 1.0 / cfg.com_tol_mps2
    rc = rc_raw * sc
    com_err = np.array([np.abs(rc_raw[j][ca[j]]).max() if ca[j].any() else 0.0 for j in range(R)])
    if "com" in groups:
        wc = np.repeat((ca * cfg.rho)[..., None], 3, -1)
        _add(A, rhs, parts["com"], {-1: Jc[:, e - 1] * sc / H ** 2, 0: -2 * Jc[:, e] * sc / H ** 2,
                                    1: Jc[:, e + 1] * sc / H ** 2}, wc, rc + mu_c[idx][:, ka] / cfg.rho, 1)
    # J3: constant L, anchors 1 .. nW-3
    kl = np.arange(1, nW - 2)
    la = pb.L_anchor[idx][:, kl]
    li = kl + 1
    rl = (L[:, li + 1] - L[:, li]) / cfg.L_tol_nms
    L_err = np.array([np.abs(rl[j][la[j]]).max() * cfg.L_tol_nms if la[j].any() else 0.0 for j in range(R)])
    if "L" in groups:
        wl = np.repeat((la * cfg.rho)[..., None], 3, -1)
        s2 = 1.0 / (2 * H * cfg.L_tol_nms)
        Hk, Hk1 = Hm[:, kl + 2], Hm[:, kl + 3]
        _add(A, rhs, parts["L"], {-1: Hk * s2, 0: -Hk1 * s2, 1: -Hk * s2, 2: Hk1 * s2}, wl,
             rl + mu_L[idx][:, kl] / cfg.rho, 1)
    # stage-2 tracking of the planned horizontal CoM path (position level, every free sample)
    if "cxy" in groups and pb.cxy_tgt is not None:
        ek = np.arange(nW) + 2
        sx = 1.0 / cfg.cxy_track_m
        wx = np.repeat(fr[..., None].astype(float), 2, -1)
        _add(A, rhs, parts["cxy"], {0: Jc[:, ek, :2] * sx}, wx, (com[:, ek, :2] - pb.cxy_tgt[idx]) * sx, 0)
        # the CoP depends on the second difference: track the planned horizontal acceleration as well (a position
        # error of 1 mm is up to 360 m/s^2 of acceleration error at 600 Hz)
        ka2 = np.arange(1, nW - 1)
        e2 = ka2 + 2
        tg = pb.cxy_tgt[idx]
        sa = 1.0 / (cfg.cxy_track_acc_mps2 * H ** 2)
        ra = ((com[:, e2 + 1, :2] - 2 * com[:, e2, :2] + com[:, e2 - 1, :2])
              - (tg[:, ka2 + 1] - 2 * tg[:, ka2] + tg[:, ka2 - 1])) * sa
        wa = np.repeat((fr[:, ka2] & fr[:, ka2 - 1] & fr[:, ka2 + 1])[..., None].astype(float), 2, -1)
        _add(A, rhs, parts["cxy"], {-1: Jc[:, e2 - 1, :2] * sa, 0: -2 * Jc[:, e2, :2] * sa, 1: Jc[:, e2 + 1, :2] * sa},
             wa, ra, 1)
        if pb.Lxy_tgt is not None:
            # angular momentum (x, y) at sample k is H[k] v[k], v[k] ~ (delta[k+1] - delta[k-1]) / 2h
            sL = 1.0 / cfg.cxy_track_L_nms
            rL = (L[:, ka2 + 1, :2] - pb.Lxy_tgt[idx][:, ka2]) * sL
            HL = Hm[:, e2, :2] * sL / (2 * H)
            _add(A, rhs, parts["cxy"], {-1: -HL, 1: HL}, wa, rL, 1)
    zmp_rows, cop_frac, ineqs = _stance(st, cfg, pb, idx, kins, com, Jc, Hm, L, Qr, A, rhs, parts, groups)
    merit = sum(parts.values())
    finite &= np.isfinite(merit) & np.isfinite(A).all(axis=(1, 2, 3, 4)) & np.isfinite(rhs).all(axis=(1, 2))
    for q_ in ineqs:
        for g_ in q_.G.values():
            finite &= np.isfinite(g_).all(axis=tuple(range(1, g_.ndim)))
    return Eval(A=A, rhs=rhs, merit=merit, parts=parts, com_err=com_err, L_err=L_err, rc=rc, rl=rl,
                zmp_rows=zmp_rows, cop_frac=cop_frac, finite=finite, ineqs=ineqs)


@dataclass
class Ineq:
    """Linearised one-sided rows ``v(delta) <= 0`` (scaled units, positive = violated).

    Linear sets: ``v = x + sum_o G[o] delta[k + o]``. The CoP set (``hulls`` given) predicts
    ``(Mx, My, Fz) = vals + sum_o G[o] delta[k + o]``, the CoP ``Mxy / Fz`` and its hull distance; ``x`` is that
    distance minus the target over the scale, at the current motion."""
    name: str
    k0: int
    G: dict                     # offset -> (R, K, r, nvs)
    x: np.ndarray               # (R, K, r) current value (NaN = no row)
    vals: np.ndarray | None = None       # (R, K, 3) current (Mx, My, Fz) (CoP set only)
    hulls: list | None = None            # [R][K] hull vertex array or None
    target: float = 0.0
    scale: float = 1.0


def _stance(st, cfg, pb, idx, kins, com, Jc, Hm, L, Qr, A, rhs, parts, groups):
    """Stance-foot pose rows (always on, added to ``A``) and the one-sided sets (Fz, CoP, unflagged soles,
    joint limits) as :class:`Ineq`; their cost at the current motion is added to ``parts``."""
    from ..geometry import convex_hull
    R = len(idx)
    nvs = len(st.sel)
    Fn = len(st.feet)
    lo, nW = pb.lo, pb.nW
    fr = pb.free[idx]
    own = pb.own[idx] if pb.own is not None else np.ones_like(fr)
    stance = pb.stance[idx]
    flags = pb.flags[idx]
    M = st.mass
    bw = M * st.g
    ineqs = []
    zcount = np.zeros(R, int)
    cop_frac = np.zeros(R)
    # ---- Fz >= fz_min and CoP rows at anchors 2 .. nW-3
    ks = np.arange(2, nW - 2)
    Kz = len(ks)
    e = ks + 2
    Aa = (com[:, e + 1] - 2 * com[:, e] + com[:, e - 1]) / H ** 2
    F = M * (Aa + np.array([0.0, 0.0, st.g]))                         # (R, Kz, 3)
    # rows on every anchor whose stencil (ks-1 .. ks+1) has a free sample, as the jerk rows: the anchor next to
    # the fixed edge samples (stencil free, fixed, fixed) carries the force of the step into them, and without
    # its row a pull there was free (fast lane: -1.5 .. -3.6 BW on the sample hi-2)
    anyfree = fr[:, ks - 1] | fr[:, ks] | fr[:, ks + 1]
    # anchors 2 .. n-3 of the candidate's own range only (the solo anchor range), see the jerk rows
    anyfree &= own[:, ks - 2] & own[:, ks + 2]
    ok = stance[:, ks] & anyfree
    s_f = 1.0 / (cfg.fz_scale_bw * bw)
    xf = np.where(ok, (cfg.fz_min_bw * bw - F[..., 2]) * s_f, np.nan)[..., None]
    Gf = {1: -M * Jc[:, e + 1, 2:3] / H ** 2 * s_f, 0: 2 * M * Jc[:, e, 2:3] / H ** 2 * s_f,
          -1: -M * Jc[:, e - 1, 2:3] / H ** 2 * s_f}
    if "fz" in groups:
        ineqs.append(Ineq("fz", 2, Gf, xf, scale=1.0))
    # ---- C2 continuity at the window edges: on the anchors whose stencil holds both free and fixed samples the
    # CoM acceleration (force) of the output equals the input's, so the free motion meets the fixed samples
    # without a force step (displacement maps that vanish smoothly at the edit boundary: Witkin and Popovic
    # 1995, Lee and Shin 1999). Scale as the Fz rows; a stiffer scale (0.002 BW) removed the step but broke the
    # convergence of the flight equalities (fast-lane seeds 0, 8, 12), see FLIGHT_SOLVER.md
    if "edge" in groups and pb.com0 is not None:
        strad = anyfree & ~(fr[:, ks - 1] & fr[:, ks] & fr[:, ks + 1])
        c0 = pb.com0[idx]
        Ain = (c0[:, e + 1] - 2 * c0[:, e] + c0[:, e - 1]) / H ** 2
        s_e = 1.0 / (cfg.edge_acc_bw * bw)
        we = np.repeat(strad[..., None].astype(float), 3, -1)
        _add(A, rhs, parts["edge"], {-1: M * Jc[:, e - 1] / H ** 2 * s_e, 0: -2 * M * Jc[:, e] / H ** 2 * s_e,
                                     1: M * Jc[:, e + 1] / H ** 2 * s_e}, we, M * (Aa - Ain) * s_e, 2)
    if "zmp" in groups or "cxy" in groups:
        # Moment form (no division): with F = M_tot (A + g e_z) and Ld the rate of L about the CoM, the CoP is
        # p = Mxy / Fz with Mxy = Fz c_xy - (Ld_y + c_z F_x, -(Ld_x - c_z F_y)). A half-plane n.x <= b of the hull
        # is n.Mxy <= b Fz, linear in (Mxy, Fz), which keeps the rows well conditioned when Fz is small.
        c = com[:, e]
        Ld = (L[:, ks + 2] - L[:, ks]) / (2 * H)
        Mx = F[..., 2] * c[..., 0] - (Ld[..., 1] + c[..., 2] * F[..., 0])
        My = F[..., 2] * c[..., 1] + (Ld[..., 0] - c[..., 2] * F[..., 1])
        vals = np.stack([Mx, My, F[..., 2]], -1)                         # (R, Kz, 3)
        zok = ok & (F[..., 2] > max(cfg.zmp_min_fz_bw * bw, 1e-6 * bw))
        dvc = np.zeros((R, Kz, 3, 3))                                    # d vals / d c
        dvc[..., 0, 0] = F[..., 2]
        dvc[..., 0, 2] = -F[..., 0]
        dvc[..., 1, 1] = F[..., 2]
        dvc[..., 1, 2] = -F[..., 1]
        dvF = np.zeros((R, Kz, 3, 3))                                    # d vals / d F
        dvF[..., 0, 0] = -c[..., 2]
        dvF[..., 0, 2] = c[..., 0]
        dvF[..., 1, 1] = -c[..., 2]
        dvF[..., 1, 2] = c[..., 1]
        dvF[..., 2, 2] = 1.0
        dvA = M * dvF
        dvL = np.zeros((R, Kz, 3, 3))                                    # d vals / d Ld
        dvL[..., 0, 1] = -1.0
        dvL[..., 1, 0] = 1.0
        mm = lambda X, Y: np.einsum("bkij,bkjn->bkin", X, Y)
        G = {0: mm(dvc, Jc[:, e]) - 2 * mm(dvA, Jc[:, e]) / H ** 2 - mm(dvL, Hm[:, e + 1] + Hm[:, e - 1]) / (4 * H ** 2),
             -1: mm(dvA, Jc[:, e - 1]) / H ** 2, 1: mm(dvA, Jc[:, e + 1]) / H ** 2,
             2: mm(dvL, Hm[:, e + 1]) / (4 * H ** 2), -2: mm(dvL, Hm[:, e - 1]) / (4 * H ** 2)}
        # Target rows (iterative ZMP compensation, cf. Nishiwaki et al. 2002 / Kajita et al. 2003): every CoP sample
        # gets two always-on rows (Mxy - p_t Fz) / s with p_t the nearest hull point when the CoP is more than
        # ``zmp_target_m`` outside, else the current CoP with a weak weight (an anchor that keeps inside samples
        # from drifting out). The merit keeps the true one-sided moment-form cost.
        s_z = cfg.zmp_scale_m * bw
        xz = np.full((R, Kz, 1), np.nan)
        pt = np.zeros((R, Kz, 2))
        wz = np.zeros((R, Kz, 2))
        cost = np.zeros(R)
        for j in range(R):
            hp = kins[j].hull_pts
            for t in np.nonzero(zok[j])[0]:
                pts = hp[e[t]][flags[j, ks[t]]].reshape(-1, 2)
                h = convex_hull(pts[np.isfinite(pts).all(axis=1)])
                if len(h) < 3:
                    continue
                p = vals[j, t, :2] / vals[j, t, 2]
                dist, near, nrm = hull_dist(p, np.asarray(h))
                xz[j, t, 0] = (dist - cfg.zmp_target_m) / cfg.zmp_scale_m
                if dist > cfg.zmp_target_m:
                    pt[j, t] = near
                    wz[j, t] = 1.0
                else:
                    pt[j, t] = p
                    wz[j, t] = cfg.zmp_inside_w
                mv = (nrm @ vals[j, t, :2] - (nrm @ near + cfg.zmp_target_m) * vals[j, t, 2]) / s_z
                if mv > 0:
                    cost[j] += 0.5 * mv * mv
        rz = (vals[..., :2] - pt * vals[..., 2:3]) / s_z
        Bz = {o: (g_[..., :2, :] - pt[..., None] * g_[..., 2:3, :]) / s_z for o, g_ in G.items()}
        if "zmp" in groups:
            tmp = np.zeros(R)
            _add(A, rhs, tmp, Bz, wz, rz, 2)
            parts["zmp"] += cost
        zcount = np.nansum(xz[..., 0] > 0, axis=1)
        dist = xz[..., 0] * cfg.zmp_scale_m + cfg.zmp_target_m
        heavy = ok & (F[..., 2] >= 0.3 * bw) & np.isfinite(dist)
        cop_frac[:] = np.where(heavy.sum(1) > 0, ((dist > 0.02) & heavy).sum(1) / np.maximum(heavy.sum(1), 1), 0.0)
    # ---- per-sample rows: stance foot pose (base), unflagged sole and limits (one-sided)
    e = np.arange(nW) + 2
    if "foot" in groups:
        B0 = np.zeros((R, nW, 6 * Fn, nvs))
        w0 = np.zeros((R, nW, 6 * Fn))
        r0 = np.zeros((R, nW, 6 * Fn))
        for j in range(R):
            kin = kins[j]
            for fi in range(Fn):
                b = fi * 6
                r0[j, :, b:b + 3] = (kin.foot_pos[e, fi] - pb.tgt_pos[idx[j]][e, fi]) / cfg.foot_pos_scale_m
                r0[j, :, b + 3:b + 6] = quat_log(quat_mul(kin.foot_quat[e, fi],
                                                          quat_conj(pb.tgt_quat[idx[j]][e, fi]))) / cfg.foot_rot_scale_rad
                B0[j, :, b:b + 3] = kin.Jfoot[e, fi, 0:3] / cfg.foot_pos_scale_m
                B0[j, :, b + 3:b + 6] = kin.Jfoot[e, fi, 3:6] / cfg.foot_rot_scale_rad
                w0[j, :, b:b + 6] = (flags[j, :, fi] & fr[j])[:, None]
        _add(A, rhs, parts["foot"], {0: B0}, w0, r0, 0)
    if "sole" in groups:
        low = np.stack([kins[j].sole_low[e] for j in range(R)])        # (R, nW, F)
        Js = np.stack([kins[j].Jsole[e] for j in range(R)])            # (R, nW, F, nvs)
        oks = ~flags & fr[..., None]
        xs = np.where(oks, (cfg.sole_min_m - low) / cfg.sole_scale_m, np.nan)
        ineqs.append(Ineq("sole", 0, {0: -Js / cfg.sole_scale_m}, xs))
    nh = len(st.sel_hinge_qpos)
    if nh and "limit" in groups:
        qh = Qr[:, lo:lo + nW][..., st.sel_hinge_qpos]
        lo_t, hi_t = st.sel_lo + cfg.limit_margin_rad, st.sel_hi - cfg.limit_margin_rad
        xl = np.concatenate([(lo_t - qh), (qh - hi_t)], -1) / cfg.limit_scale_rad
        xl = np.where(fr[..., None], xl, np.nan)
        Gl = np.zeros((R, nW, 2 * nh, nvs))
        Gl[:, :, np.arange(nh), st.sel_hinge_col] = -1.0 / cfg.limit_scale_rad
        Gl[:, :, nh + np.arange(nh), st.sel_hinge_col] = 1.0 / cfg.limit_scale_rad
        ineqs.append(Ineq("limit", 0, {0: Gl}, xl))
    for q_ in ineqs:
        if q_.hulls is not None:
            continue
        v = np.where(np.isfinite(q_.x), np.maximum(q_.x, 0.0), 0.0)
        parts[q_.name] += 0.5 * rowsum(v * v)
    return zcount, cop_frac, ineqs


def hull_dist(p, hull):
    """Signed distance (positive outside) of ``p`` to a counter-clockwise convex polygon ``hull`` (V, 2), the
    nearest boundary point and the outward unit normal there."""
    a = hull
    b = np.roll(a, -1, axis=0)
    ed = b - a
    inside = bool(np.all(ed[:, 0] * (p[1] - a[:, 1]) - ed[:, 1] * (p[0] - a[:, 0]) >= 0))
    t = np.clip(((p - a) * ed).sum(1) / (ed * ed).sum(1), 0.0, 1.0)
    near = a + t[:, None] * ed
    dv = p - near
    dd = np.hypot(dv[:, 0], dv[:, 1])
    j = int(np.argmin(dd))
    if dd[j] > 1e-12:
        nrm = dv[j] / dd[j] if not inside else -dv[j] / dd[j]
    else:
        nrm = np.array([ed[j, 1], -ed[j, 0]]) / np.hypot(*ed[j])
    return (-float(dd[j]) if inside else float(dd[j])), near[j], nrm
