"""Flight reference solver: whole-body ballistic CoM and constant angular momentum in flight, solved jointly
with the neighbouring stance (``docs/FLIGHT_SOLVER.md``).

Unknowns: a velocity-space correction ``delta[k]`` (root translation, root rotation in the body frame, selected
hinges) at every 600 Hz sample of the solve windows (:func:`physanim.flight.phases.windows`). Each Gauss-Newton
iteration linearises, at the current motion,

* J2 (equality, flight samples ``a .. b``): ``c[k+1] - 2 c[k] + c[k-1] = -g h^2 e_z``, ``c`` the whole-body CoM
  (``mj_jacSubtreeCom``), so the CoM is ballistic over ``a - 1 .. b + 1``;
* J3 (equality, ``a .. b - 1``): ``L[k+1] = L[k]``, ``L = H(q) v`` about the CoM (``mj_angmomMat``, ``H`` frozen
  per iteration), ``v`` the central difference of ``q``;
* J4 (stance, soft): centre of pressure inside the flagged soles' hull, vertical force >= ``fz_min_bw``,
  flagged feet held at their reference pose;
* J8 / J9 (soft hinge rows): hinges inside their range, unflagged soles >= ``sole_min_m``;
* a prior (deviation from the input) and a jerk penalty on the deviation, cut at the flag edges so the CoM
  acceleration may jump at take-off and landing.

The equalities use an augmented Lagrangian (multipliers updated every iteration). All rows couple samples at most
4 apart, so the normal equations are block-banded and solved with :mod:`physanim.flight.band` for a whole batch
of candidates at once. Output ``qvel`` / ``qacc`` inside the windows are the central differences of the output
``q`` (the derivatives of the local quadratic through three samples), so they are consistent with ``q`` by
construction, including samples that were held at a joint limit in the input.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from ..kinks import com_trajectory
from ..model import ModelError, layout
from . import band
from .centroidal import half_planes, plan
from .kin import FootGeom, capsule_ok, fd_vel_acc, integrate_pos, sample_kinematics
from .phases import PhaseError, flights, windows
from .plaus import plausibility
from .rows import DEFAULT_GROUPS, GROUPS, H, Ineq, Problem, _add, evaluate, hull_dist


class SolveError(ValueError):
    """Input the solver cannot work on (callers report NOTM)."""


@dataclass(frozen=True)
class FootSpec:
    column: str                       # contact_names column
    body: str                         # foot body name
    sole_geoms: tuple[str, ...]       # capsule geoms that form the sole


@dataclass
class SolverConfig:
    feet: tuple[FootSpec, ...]
    dofs: tuple[str, ...] | None = None          # hinges that may change (None = all); the root always may
    pad_s: float = 0.15                          # stance window on each side of a flight
    edge: int = 3                                # fixed samples at each window end
    min_air_samples: int = 6
    max_iter: int = 12                           # LM iterations per plan/track round (last round: final_iter)
    sigma_root_pos_m: float = 0.05               # prior: deviation from the input that costs 1
    sigma_root_rot_rad: float = 0.10
    sigma_hinge_rad: float = 0.10
    sigma_joint: dict = field(default_factory=dict)   # joint name -> sigma (rad)
    jerk_lin_mps3: float = 200.0                 # jerk of the deviation that costs 1 per sample: root translation
    jerk_ang_rps3: float = 300.0                 # ... root rotation and hinges
    com_tol_mps2: float = 0.02                   # J2 row scale and convergence tolerance
    L_tol_nms: float = 0.002                     # J3 row scale (N m s per sample)
    L_conv_bwm: float = 0.01                     # convergence: |dL/dt| in flight <= this (BW m); 1/10 of the C33 limit
    rho: float = 10.0                            # augmented-Lagrangian penalty of the equality rows
    zmp_target_m: float = 0.010                  # CoP may leave the hull by this much before a row is active
    zmp_scale_m: float = 0.002
    cxy_rounds: int = 3                          # plan (stage 1) / track (stage 2) rounds
    final_iter: int = 12                         # LM iterations of the last round
    cxy_track_m: float = 0.002                   # tracking row scale of the planned horizontal CoM path
    cxy_track_acc_mps2: float = 0.05             # tracking row scale of its horizontal acceleration
    cxy_sigma_m: float = 0.02                    # planning: deviation scale from the current path
    cxy_acc_sigma_mps2: float = 2.0              # planning: deviation scale of the horizontal acceleration
    cxy_sigma_L_nms: float = 0.5                 # planning: deviation scale of the horizontal angular momentum
    cxy_Ld_sigma_nm: float = 20.0                # planning: deviation scale of its rate
    cxy_track_L_nms: float = 0.01                # tracking row scale of the planned angular momentum
    cxy_margin_m: float = 0.005                  # planning: CoP kept this far inside the support polygon
    cxy_min_fz_bw: float = 0.3                   # planning: CoP constrained where Fz >= this
    ls_alphas: tuple = (1.0, 0.5, 0.25, 0.1)     # backtracking step lengths along the damped step
    zmp_inside_w: float = 0.01                   # weight of the anchor row of a CoP sample already inside
    zmp_min_fz_bw: float = 0.0                   # CoP rows where Fz > this (0: every stance sample; the moment
                                                 # form n.Mxy <= b Fz is meaningful for any Fz >= 0)
    fz_min_bw: float = 0.05
    fz_scale_bw: float = 0.02
    edge_acc_bw: float = 0.02                    # row scale of the CoM force continuity at the window edges
    sole_min_m: float = 0.0
    sole_scale_m: float = 0.0005
    foot_pos_scale_m: float = 0.0005
    foot_rot_scale_rad: float = 0.005
    limit_margin_rad: float = 0.005              # > the measured overshoot of the soft limit rows (1.8 mrad): no final clip
    limit_scale_rad: float = 0.0005
    max_step_m: float = 0.05
    max_step_rad: float = 0.2
    step_tol: float = 1e-6                       # converged when the largest step component is below this ...
    batch_chunk: int = 8                         # candidates per band solve (memory: ~26 MB per candidate)
    lm_lambda0: float = 1e-3                     # Levenberg-Marquardt damping (relative to the diagonal)
    lm_lambda_max: float = 1e6
    inner_tol: float = 1e-4                      # relative merit decrease below which a step counts as settled
    max_inner: int = 6                           # active-set rounds of the linear subproblem
    groups: tuple = DEFAULT_GROUPS               # row groups in use (diagnostics: switch one off to measure it)

    def validate(self):
        num = {k: getattr(self, k) for k in ("pad_s", "sigma_root_pos_m", "sigma_root_rot_rad", "sigma_hinge_rad",
                                             "jerk_lin_mps3", "jerk_ang_rps3", "com_tol_mps2", "L_tol_nms", "rho", "zmp_target_m",
                                             "zmp_scale_m", "L_conv_bwm", "fz_scale_bw", "sole_scale_m",
                                             "foot_pos_scale_m", "foot_rot_scale_rad", "limit_scale_rad", "max_step_m",
                                             "max_step_rad", "step_tol", "lm_lambda0", "lm_lambda_max", "inner_tol",
                                             "zmp_inside_w", "cxy_track_m", "cxy_track_acc_mps2", "cxy_sigma_m",
                                             "cxy_acc_sigma_mps2", "cxy_sigma_L_nms", "cxy_Ld_sigma_nm",
                                             "cxy_track_L_nms", "cxy_margin_m", "edge_acc_bw")}
        for k, v in num.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise SolveError(f"config.{k} must be a finite number > 0, got {v!r}")
        for k in ("fz_min_bw", "sole_min_m", "limit_margin_rad", "zmp_min_fz_bw", "cxy_min_fz_bw"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise SolveError(f"config.{k} must be a finite number, got {v!r}")
        for k in ("edge", "min_air_samples", "max_iter", "batch_chunk", "max_inner", "cxy_rounds", "final_iter"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise SolveError(f"config.{k} must be an int >= 1, got {v!r}")
        if self.edge < 2:
            raise SolveError("config.edge must be >= 2")
        if not self.feet:
            raise SolveError("config.feet is empty")
        unknown = set(self.groups) - set(GROUPS)
        if unknown or not self.groups:
            raise SolveError(f"config.groups must be a non-empty subset of {GROUPS}, got {self.groups!r}")
        if not self.ls_alphas or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 < a <= 1
                                     for a in self.ls_alphas):
            raise SolveError("config.ls_alphas must be numbers in (0, 1]")
        for s, v in self.sigma_joint.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise SolveError(f"config.sigma_joint[{s!r}] must be a finite number > 0")
        return self


@dataclass
class Candidate:
    """One problem of a batch: the motion to correct (``q``, flags) and the motion whose stance feet are kept."""
    q: np.ndarray                 # (n, nq) input motion (may be a perturbed reference)
    flags: np.ndarray             # (n, F) bool, columns in config.feet order
    q_feet: np.ndarray            # (n, nq) motion that defines the stance foot poses (usually the unperturbed
                                  # reference), or (F, n, nq): foot f's pose from q_feet[f] (flag shifts, see generate)


@dataclass
class SolveResult:
    q: np.ndarray | None
    qvel: np.ndarray | None
    qacc: np.ndarray | None
    converged: bool
    iterations: int
    status: str                   # "ok", "not_converged", "stalled", "implausible", "diverged" (non-finite), "skip"
                                  # (no flight)
    flights: list
    windows: list
    residuals: dict               # final solver-side residuals (diagnostics, never a verdict)
    compute_s: float
    clip_rad: float               # largest final joint-range clip applied (0 when the solve stayed inside)
    history: list = field(default_factory=list)
    plausibility: dict | None = None  # physanim.flight.plaus.plausibility of the returned motion (None: not run)


# ------------------------------------------------------------------------------------------ setup

@dataclass
class _Setup:
    m: mujoco.MjModel
    sel: np.ndarray               # selected dof indices into qvel
    sel_hinge_qpos: np.ndarray    # qpos index of each selected hinge
    sel_hinge_col: np.ndarray     # column of each selected hinge in sel
    sel_lo: np.ndarray
    sel_hi: np.ndarray
    sigma: np.ndarray             # (nvs,)
    feet: tuple[FootGeom, ...]
    root: int
    mass: float
    g: float


def _setup(m: mujoco.MjModel, cfg: SolverConfig) -> _Setup:
    cfg.validate()
    try:
        lay = layout(m)
    except ModelError as ex:
        raise SolveError(str(ex)) from ex
    names = list(lay.hinges)
    want = names if cfg.dofs is None else list(cfg.dofs)
    unknown = [j for j in want if j not in lay.dofadr]
    if unknown or len(set(want)) != len(want):
        raise SolveError(f"config.dofs: unknown or repeated hinges {unknown or want}")
    unknown = [j for j in cfg.sigma_joint if j not in lay.dofadr]
    if unknown:
        raise SolveError(f"config.sigma_joint: unknown hinges {unknown}")
    want = [j for j in names if j in set(want)]                          # MuJoCo order
    sel = np.array(list(range(6)) + [lay.dofadr[j] for j in want], int)
    sigma = np.array([cfg.sigma_root_pos_m] * 3 + [cfg.sigma_root_rot_rad] * 3
                     + [float(cfg.sigma_joint.get(j, cfg.sigma_hinge_rad)) for j in want])
    jid = [m.joint(j).id for j in want]
    lim = np.array([m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf) for j in jid]).reshape(-1, 2)
    feet = []
    for f in cfg.feet:
        try:
            b = m.body(f.body).id
            gs = tuple(m.geom(g).id for g in f.sole_geoms)
        except KeyError as ex:
            raise SolveError(f"foot {f.column}: {ex}") from ex
        if not gs or not all(capsule_ok(m, g) for g in gs):
            raise SolveError(f"foot {f.column}: sole geoms must be capsules")
        feet.append(FootGeom(column=len(feet), body=b, geoms=gs))
    g = -float(m.opt.gravity[2])
    if not (math.isfinite(g) and g > 0 and abs(m.opt.gravity[0]) < 1e-12 and abs(m.opt.gravity[1]) < 1e-12):
        raise SolveError("gravity must point along -z")
    return _Setup(m=m, sel=sel, sel_hinge_qpos=np.array([lay.qposadr[j] for j in want], int),
                  sel_hinge_col=np.arange(6, len(sel)), sel_lo=lim[:, 0], sel_hi=lim[:, 1], sigma=sigma,
                  feet=tuple(feet), root=lay.root_body, mass=float(np.sum(m.body_mass)), g=g)


def _check_candidate(c: Candidate, m: mujoco.MjModel, nfeet: int, n: int):
    for name in ("q", "q_feet"):
        a = getattr(c, name)
        shapes = [(n, m.nq)] + ([(nfeet, n, m.nq)] if name == "q_feet" else [])
        if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape not in shapes:
            raise SolveError(f"candidate.{name} must be float64 with shape in {shapes}")
        if not np.isfinite(a).all():
            raise SolveError(f"candidate.{name} has non-finite values")
        if np.abs(np.linalg.norm(a[..., 3:7], axis=-1) - 1).max() > 1e-6:
            raise SolveError(f"candidate.{name}: root quaternion is not unit")
    if not isinstance(c.flags, np.ndarray) or c.flags.dtype != bool or c.flags.shape != (n, nfeet):
        raise SolveError(f"candidate.flags must be bool ({n}, {nfeet})")


# ------------------------------------------------------------------------------------------ solve

def solve_batch(m: mujoco.MjModel, cands: list[Candidate], cfg: SolverConfig) -> list[SolveResult]:
    """Solve every candidate (same model, same record length). Returns one :class:`SolveResult` per candidate,
    in order; a candidate whose input is unusable raises :class:`SolveError` before anything is solved."""
    st = _setup(m, cfg)
    if not cands:
        raise SolveError("no candidates")
    n = cands[0].q.shape[0] if isinstance(cands[0].q, np.ndarray) else -1
    if n < 8:
        raise SolveError("candidate.q must have at least 8 samples")
    for c in cands:
        _check_candidate(c, m, len(st.feet), n)
    out: list[SolveResult | None] = [None] * len(cands)
    for c0 in range(0, len(cands), cfg.batch_chunk):
        chunk = list(range(c0, min(len(cands), c0 + cfg.batch_chunk)))
        for i, res in zip(chunk, _solve_chunk(st, [cands[i] for i in chunk], cfg, n)):
            out[i] = res
    assert all(r is not None for r in out)
    return out


def _problem(st: _Setup, cands: list[Candidate], cfg: SolverConfig, fls, wins, idx) -> Problem:
    lo = min(wins[i][0][0] for i in idx)
    hi = max(wins[i][-1][1] for i in idx)
    nW = hi - lo + 1
    Bc = len(cands)
    K = nW + 4
    F = len(st.feet)
    free = np.zeros((Bc, nW), bool)
    jerk_ok = np.ones((Bc, nW), bool)
    com_anchor = np.zeros((Bc, nW), bool)
    L_anchor = np.zeros((Bc, nW), bool)
    flags = np.zeros((Bc, nW, F), bool)
    tgt_pos = np.zeros((Bc, K, F, 3))
    tgt_quat = np.zeros((Bc, K, F, 4))
    tgt_quat[..., 0] = 1.0
    d = mujoco.MjData(st.m)
    com0 = np.zeros((Bc, K, 3))
    for i in idx:
        com0[i] = com_trajectory(st.m, cands[i].q[lo - 2:lo - 2 + K])
        for (a0, a1) in wins[i]:
            free[i, a0 + cfg.edge - lo:a1 - cfg.edge - lo + 1] = True
        flags[i] = cands[i].flags[lo:hi + 1]
        for f in fls[i]:
            com_anchor[i, f.a - lo:f.b - lo + 1] = True
            L_anchor[i, f.a - lo:f.b - lo] = True
            for edge_k in (f.a, f.b + 1):
                # the acceleration steps between samples edge-1 and edge: only the stencil edge-2 .. edge+1
                # (third difference s[edge] - s[edge-1]) carries it; its neighbours stay, so no velocity step
                if 0 <= edge_k - 1 - lo < nW:
                    jerk_ok[i, edge_k - 1 - lo] = False
        qf = cands[i].q_feet
        if qf.ndim == 2:
            kf = sample_kinematics(st.m, d, qf[lo - 2:lo - 2 + K], st.sel, st.root, st.feet)
            tgt_pos[i], tgt_quat[i] = kf.foot_pos, kf.foot_quat
        else:
            for fi in range(F):
                kf = sample_kinematics(st.m, d, qf[fi, lo - 2:lo - 2 + K], st.sel, st.root, st.feet)
                tgt_pos[i, :, fi], tgt_quat[i, :, fi] = kf.foot_pos[:, fi], kf.foot_quat[:, fi]
    own = np.zeros((Bc, nW), bool)
    for i in idx:
        own[i, wins[i][0][0] - lo:wins[i][-1][1] - lo + 1] = True
    return Problem(lo=lo, hi=hi, own=own, free=free, stance=flags.any(axis=2), flags=flags, jerk_ok=jerk_ok,
                   com_anchor=com_anchor, L_anchor=L_anchor, tgt_pos=tgt_pos, tgt_quat=tgt_quat,
                   Q0=np.stack([c.q for c in cands]), com0=com0)



def _plan_targets(st, cfg, pb, idx, Q):
    """Stage 1: plan the horizontal CoM path of candidates ``idx`` at their motions ``Q[idx]`` (see
    :mod:`physanim.flight.centroidal`) and store it in ``pb.cxy_tgt``."""
    from ..geometry import convex_hull
    lo, nW = pb.lo, pb.nW
    K = nW + 4
    e0 = lo - 2
    d = mujoco.MjData(st.m)
    R = len(idx)
    c0 = np.zeros((R, nW, 2))
    z = np.zeros((R, nW))
    Fz = np.zeros((R, nW))
    L0 = np.zeros((R, nW, 2))
    hulls = [[None] * nW for _ in range(R)]
    ek = np.arange(nW) + 2
    for j, i in enumerate(idx):
        kin = sample_kinematics(st.m, d, Q[i, e0:e0 + K], st.sel, st.root, st.feet)
        V, _ = fd_vel_acc(Q[i, e0:e0 + K], H)
        L = np.einsum("kij,kj->ki", kin.Hfull[1:-1], V)
        c0[j] = kin.com[ek, :2]
        z[j] = kin.com[ek, 2]
        Fz[j] = st.mass * ((kin.com[ek + 1, 2] - 2 * kin.com[ek, 2] + kin.com[ek - 1, 2]) / H ** 2 + st.g)
        L0[j] = L[np.arange(nW) + 1, :2]
        for k in np.nonzero(pb.stance[i] & pb.free[i])[0]:
            pts = kin.hull_pts[ek[k]][pb.flags[i, k]].reshape(-1, 2)
            hh = convex_hull(pts[np.isfinite(pts).all(axis=1)])
            if len(hh) >= 3:
                hulls[j][k] = np.asarray(hh)
    # the half-plane arrays have a fixed width (the most vertices a hull of the flagged sole points can have), not the
    # widest hull of this batch: the reductions over the vertex axis then add the same terms in the same order
    # whatever the other candidates are
    n_max = len(st.feet) * max(8 * len(f.geoms) for f in st.feet)
    N, b, has = half_planes(hulls, n_max=n_max)
    cop_ok = has & (Fz >= cfg.cxy_min_fz_bw * st.mass * st.g)
    c, Lp, info = plan(c0, L0, z, Fz, cop_ok, N, b, pb.com_anchor[idx], pb.L_anchor[idx], ~pb.free[idx], h=H,
                       mass=st.mass, span=pb.own[idx], sigma_m=cfg.cxy_sigma_m, acc_sigma_mps2=cfg.cxy_acc_sigma_mps2,
                       sigma_L=cfg.cxy_sigma_L_nms, Ld_sigma=cfg.cxy_Ld_sigma_nm, margin_m=cfg.cxy_margin_m)
    if pb.cxy_tgt is None:
        pb.cxy_tgt = np.zeros((pb.free.shape[0], nW, 2))
        pb.Lxy_tgt = np.zeros((pb.free.shape[0], nW, 2))
    pb.cxy_tgt[idx] = c
    pb.Lxy_tgt[idx] = Lp
    return info

def _predict(q, delta):
    """Predicted values of an :class:`Ineq` set after the step ``delta`` (R, nW, nvs); for the CoP set also the
    predicted (Mx, My, Fz)."""
    K = q.x.shape[1]
    lin = sum(np.einsum("bkri,bki->bkr", G, delta[:, q.k0 + o:q.k0 + o + K]) for o, G in q.G.items())
    if q.hulls is None:
        return np.where(np.isfinite(q.x), q.x + lin, -np.inf), None
    vals = q.vals + lin
    v = np.full(q.x.shape, -np.inf)
    for j, hl in enumerate(q.hulls):
        for t, h in enumerate(hl):
            if h is not None and vals[j, t, 2] > 0:
                v[j, t, 0] = (hull_dist(vals[j, t, :2] / vals[j, t, 2], h)[0] - q.target) * 1.0
    return v, vals


def _subproblem(A0, r0, ineqs, lam, max_inner):
    """Gauss-Newton step with the one-sided rows handled by an active set inside the linear model: rows that are
    violated now, or that the last trial step predicts to be violated, are added as linear rows (sticky), until
    no new row turns up. The CoP rows are linearised at the predicted CoP (nearest hull edge there).

    Every candidate runs its own active-set rounds: it keeps the step of the round in which its set stopped growing
    (or of the last round) and is not touched by later rounds that the other candidates still need, so its step
    does not depend on which candidates share the call. Returns ``(delta, inner, ok)``: the steps, the number of
    rounds of each candidate, and False for a candidate whose normal equations were not positive definite
    (its step is zero)."""
    R, nW, _, nvs, _ = A0.shape
    ii = np.arange(nvs)
    active = [np.isfinite(q.x) & (q.x > 0) for q in ineqs]
    p_lin = [q.vals for q in ineqs]
    delta = np.zeros((R, nW, nvs))
    inner = np.zeros(R, int)
    ok = np.ones(R, bool)
    todo = np.ones(R, bool)                  # candidates whose active set is still being settled
    for rnd in range(max_inner):
        A = A0.copy()
        rhs = r0.copy()
        for q, act, pl in zip(ineqs, active, p_lin):
            if not act.any():
                continue
            w = act.astype(float)
            if q.hulls is None:
                _add(A, rhs, np.zeros(R), q.G, w, np.nan_to_num(q.x), q.k0)
                continue
            K = q.x.shape[1]
            r = np.zeros((R, K, 1))
            cf = np.zeros((R, K, 1, 3))
            for j, t in zip(*np.nonzero(act[..., 0])):
                pv = pl[j, t] if pl[j, t, 2] > 0 else q.vals[j, t]
                _, near, n_ = hull_dist(pv[:2] / pv[2], q.hulls[j][t])
                cf[j, t, 0] = np.r_[n_, -(n_ @ near + q.target)] / q.scale
                r[j, t, 0] = cf[j, t, 0] @ q.vals[j, t]
            G = {o: np.einsum("bkrc,bkcn->bkrn", cf, g) for o, g in q.G.items()}
            _add(A, rhs, np.zeros(R), G, w, r, q.k0)
        diag = np.diagonal(A[:, :, 0], axis1=-2, axis2=-1).copy()
        A[:, :, 0, ii, ii] += lam[:, None, None] * np.maximum(diag, 1e-12)
        t_idx = np.nonzero(todo)[0]
        d_t, ok_t = band.solve_each(A[t_idx], rhs[t_idx])
        delta[t_idx] = d_t
        ok[t_idx] = ok_t
        grew = np.zeros(R, bool)
        for n_, q in enumerate(ineqs):
            v, p = _predict(q, delta)
            new = (v > 0) & ~active[n_]
            new[~todo] = False
            if new.any():
                active[n_] |= new
                grew |= new.reshape(R, -1).any(axis=1)
            if p is not None:
                p_lin[n_] = np.where(todo.reshape((R,) + (1,) * (p.ndim - 1)), p, p_lin[n_])
        settled = todo & (~grew | ~ok)
        inner[settled] = rnd + 1
        todo &= ~settled
        if not todo.any():
            break
    inner[todo] = max_inner
    return delta, inner, ok


def _pack(ev, j):
    return dict(A=ev.A[j], rhs=ev.rhs[j], merit=float(ev.merit[j]), com=float(ev.com_err[j]), L=float(ev.L_err[j]),
                rc=ev.rc[j], rl=ev.rl[j], parts={g: float(v[j]) for g, v in ev.parts.items()}, zmp=int(ev.zmp_rows[j]),
                cop_frac=float(ev.cop_frac[j]), ineqs=[_slice_ineq(q, j) for q in ev.ineqs])


def _slice_ineq(q, j):
    return Ineq(q.name, q.k0, {o: g[j:j + 1] for o, g in q.G.items()}, q.x[j:j + 1],
                vals=None if q.vals is None else q.vals[j:j + 1], hulls=None if q.hulls is None else [q.hulls[j]],
                target=q.target, scale=q.scale)


def _stack_ineqs(lists):
    out = []
    for parts in zip(*lists):
        q0 = parts[0]
        out.append(Ineq(q0.name, q0.k0, {o: np.concatenate([q.G[o] for q in parts]) for o in q0.G},
                        np.concatenate([q.x for q in parts]),
                        vals=None if q0.vals is None else np.concatenate([q.vals for q in parts]),
                        hulls=None if q0.hulls is None else [h for q in parts for h in q.hulls],
                        target=q0.target, scale=q0.scale))
    return out


def _solve_chunk(st: _Setup, cands: list[Candidate], cfg: SolverConfig, n: int) -> list[SolveResult]:
    """Levenberg-Marquardt on the augmented-Lagrangian least-squares problem, all candidates of the chunk
    together. A trial step is accepted when it lowers the candidate's merit, else the damping grows. The
    multipliers move when the inner problem has settled (relative merit decrease below ``inner_tol``)."""
    m = st.m
    Bc = len(cands)
    nvs = len(st.sel)
    pad = int(round(cfg.pad_s * 600))
    fls, wins = [], []
    for c in cands:
        try:
            f = flights(c.flags, cfg.min_air_samples)
            fls.append(f)
            wins.append(windows(f, n, pad, cfg.edge) if f else [])
        except PhaseError as ex:
            raise SolveError(str(ex)) from ex
    t_start = time.perf_counter()
    results: list[SolveResult | None] = [None] * Bc
    active = [i for i in range(Bc) if fls[i]]
    for i in range(Bc):
        if not fls[i]:
            results[i] = SolveResult(q=cands[i].q.copy(), qvel=None, qacc=None, converged=False, iterations=0,
                                     status="skip", flights=[], windows=[], residuals={}, compute_s=0.0, clip_rad=0.0)
    if not active:
        return results
    pb = _problem(st, cands, cfg, fls, wins, active)
    lo, hi, nW = pb.lo, pb.hi, pb.nW
    Q = pb.Q0.copy()
    mu_c = np.zeros((Bc, nW, 3))
    mu_L = np.zeros((Bc, nW, 3))
    lam = np.full(Bc, cfg.lm_lambda0)
    status = {i: "running" for i in active}
    hist = {i: [] for i in active}
    acc: dict[int, dict] = {}
    ev = evaluate(st, cfg, pb, active, Q, mu_c, mu_L, cfg.groups)
    for j, i in enumerate(active):
        if not ev.finite[j]:
            status[i] = "diverged"
        acc[i] = _pack(ev, j)
        hist[i].append(dict(it=0, merit=acc[i]["merit"], com=acc[i]["com"], L=acc[i]["L"], zmp=acc[i]["zmp"],
                            lam=float(lam[i]), acc=True))
    iters = {i: 0 for i in active}      # LM iterations of each candidate: its own count, as in a solve of it alone
    cnt = {i: 0 for i in active}        # the loop counter of a solve of the candidate alone
    scale = np.r_[[cfg.max_step_m] * 3, [cfg.max_step_rad] * (nvs - 3)]
    ka = np.arange(1, nW - 1)
    kl = np.arange(1, nW - 2)
    rounds = cfg.cxy_rounds if "cxy" in cfg.groups else 1
    L_conv = cfg.L_conv_bwm * st.mass * st.g * H        # per-sample step of L (N m s)
    best: dict[int, tuple] = {}

    def excess(a):
        # normalised excess over the acceptance proxy and the equality tolerances (0 = all within)
        return (max(0.0, a["cop_frac"] - 0.05) / 0.05 + max(0.0, a["com"] / cfg.com_tol_mps2 - 1.0)
                + max(0.0, a["L"] / L_conv - 1.0))

    def keep_best(rnd):
        for i in active:
            if status[i] == "diverged" or not np.isfinite(Q[i]).all():
                continue
            e = excess(acc[i])
            if i not in best or e < best[i][0]:
                best[i] = (e, Q[i].copy(), acc[i], status[i], rnd)
    for rnd in range(rounds):
        # candidates whose own loop is still going (the loop of a solve of the candidate alone would not have
        # stopped); the batch loop runs until the last of them stops, and none of them is moved by the others
        alive = {i for i in active if "cxy" not in cfg.groups or status[i] != "diverged"}
        if "cxy" in cfg.groups:
            live = [i for i in active if status[i] != "diverged"]
            if not live:
                break
            info = _plan_targets(st, cfg, pb, live, Q)
            pos = {i: j for j, i in enumerate(live)}
            for i in live:                        # a failed factorisation is never a result (see the LM step)
                if info["failed"][pos[i]]:
                    status[i] = "diverged"
                    hist[i].append(dict(it=cnt[i], round=rnd, failed="plan"))
                    alive.discard(i)
            live_ok = [i for i in live if status[i] != "diverged"]
            if live_ok:
                ev = evaluate(st, cfg, pb, live_ok, Q, mu_c, mu_L, cfg.groups)
            for j, i in enumerate(live_ok):
                if not ev.finite[j]:
                    status[i] = "diverged"
                    continue
                status[i] = "running"
                lam[i] = cfg.lm_lambda0
                acc[i] = _pack(ev, j)
                hist[i].append(dict(it=cnt[i], round=rnd, merit=acc[i]["merit"], com=acc[i]["com"], L=acc[i]["L"],
                                    zmp=acc[i]["zmp"], plan_iter=int(info["iterations_each"][pos[i]]),
                                    plan_viol_m=float(info["max_violation_m"][pos[i]]),
                                    plan_conv=bool(info["converged"][pos[i]])))
        for _ in range(cfg.final_iter if rnd == rounds - 1 else cfg.max_iter):
            for i in alive:
                cnt[i] += 1
            run = [i for i in active if status[i] == "running"]
            alive &= set(run)
            if not run:
                break
            Ab = np.stack([acc[i]["A"] for i in run])
            rb = np.stack([acc[i]["rhs"] for i in run])
            delta, n_inner, ok_sub = _subproblem(Ab, rb, _stack_ineqs([acc[i]["ineqs"] for i in run]), lam[run],
                                                 cfg.max_inner)
            steps = {}
            for j, i in enumerate(run):
                if not ok_sub[j]:                 # normal equations not positive definite: never a result
                    status[i] = "diverged"
                    hist[i].append(dict(it=cnt[i], failed="lm"))
                    alive.discard(i)
                    continue
                dj = np.where(pb.free[i][:, None], delta[j], 0.0)
                f = float(np.max(np.abs(dj) / scale))
                if not np.isfinite(f):
                    status[i] = "diverged"
                    alive.discard(i)
                    continue
                steps[i] = dj / f if f > 1.0 else dj
            n_inner = {i: int(n_inner[j]) for j, i in enumerate(run)}
            run = [i for i in run if status[i] == "running"]
            if not run:
                break
            # backtracking along the damped step before more damping: the L rows (frozen H) and the CoP rows are
            # strongly nonlinear, so a full step can overshoot while a shorter one along it still descends
            pending = list(run)
            took = {}
            Qt = Q.copy()
            for alpha in cfg.ls_alphas:
                if not pending:
                    break
                for i in pending:
                    dv = np.zeros((nW, m.nv))
                    dv[:, st.sel] = alpha * steps[i]
                    # only the samples the candidate may move are integrated: the others (outside its own windows,
                    # inside the batch window) must stay bit-identical to the input, not renormalised
                    Qt[i, lo:hi + 1] = np.where(pb.free[i][:, None], integrate_pos(Q[i, lo:hi + 1], dv, 1.0),
                                                Q[i, lo:hi + 1])
                ev_a = evaluate(st, cfg, pb, pending, Qt, mu_c, mu_L, cfg.groups)
                still = []
                for j, i in enumerate(pending):
                    if bool(ev_a.finite[j]) and float(ev_a.merit[j]) < acc[i]["merit"]:
                        took[i] = (alpha, _pack(ev_a, j))
                    else:
                        still.append(i)
                        took[i] = (alpha, _pack(ev_a, j)) if i not in took or alpha == cfg.ls_alphas[0] else took[i]
                pending = still
            for i in run:
                iters[i] = cnt[i]
                old = acc[i]["merit"]
                alpha, pk = took[i]
                new = float(pk["merit"])
                ok = i not in pending
                hist[i].append(dict(it=cnt[i], merit=new, com=float(pk["com"]), L=float(pk["L"]),
                                    zmp=int(pk["zmp"]), lam=float(lam[i]), acc=ok, inner=n_inner[i], alpha=alpha))
                if not ok:
                    lam[i] *= 10.0
                    if lam[i] > cfg.lm_lambda_max:
                        status[i] = "stalled"
                    continue
                Q[i] = Qt[i]
                if alpha == cfg.ls_alphas[0]:
                    lam[i] = max(lam[i] / 3.0, 1e-9)
                acc[i] = pk
                settled = (old - new) <= cfg.inner_tol * max(old, 1e-12)
                eq_ok = acc[i]["com"] <= cfg.com_tol_mps2 and acc[i]["L"] <= L_conv
                if settled and eq_ok:
                    status[i] = "ok"
                elif settled:
                    # method of multipliers: move them, then re-evaluate the merit at the same motion
                    mu_c[i][ka] += cfg.rho * np.where(pb.com_anchor[i][ka][:, None], acc[i]["rc"], 0.0)
                    mu_L[i][kl] += cfg.rho * np.where(pb.L_anchor[i][kl][:, None], acc[i]["rl"], 0.0)
                    acc[i] = _pack(evaluate(st, cfg, pb, [i], Q, mu_c, mu_L, cfg.groups), 0)
                    lam[i] = cfg.lm_lambda0
                    hist[i][-1]["mu_update"] = True
        keep_best(rnd)
    for i in active:
        if i in best:
            _, Q[i], acc[i], status[i], r_best = best[i]
            hist[i].append(dict(it=cnt[i], best_round=r_best, excess=best[i][0]))
        # the returned motion is converged when its equality residuals (ballistic CoM, constant L) are within
        # tolerance; a diverged or non-finite motion never is
        if status[i] != "diverged":
            ok_eq = acc[i]["com"] <= cfg.com_tol_mps2 and acc[i]["L"] <= L_conv and np.isfinite(Q[i]).all()
            status[i] = "ok" if ok_eq else ("stalled" if status[i] == "stalled" else "not_converged")
    elapsed = time.perf_counter() - t_start
    for i in active:
        s = status[i]
        if s == "running":
            s = "not_converged"
        a = acc[i]
        wlo, whi = wins[i][0][0], wins[i][-1][1]       # the candidate's own solve range, not the batch window
        res = dict(merit=a["merit"], com_accel_err_mps2=a["com"], L_step_err_nms=a["L"], parts=a["parts"],
                   zmp_rows=a["zmp"])
        q = Q[i].copy()
        if s == "diverged" or not np.isfinite(q).all():
            results[i] = SolveResult(q=None, qvel=None, qacc=None, converged=False, iterations=iters[i],
                                     status="diverged", flights=fls[i], windows=[(wlo, whi)], residuals=res,
                                     compute_s=elapsed / len(active), clip_rad=0.0, history=hist[i])
            continue
        hq = st.sel_hinge_qpos
        before = q[:, hq].copy()
        q[:, hq] = np.clip(q[:, hq], st.sel_lo, st.sel_hi)
        clip = float(np.abs(q[:, hq] - before).max()) if hq.size else 0.0
        if clip > 0.0:
            # the clip changes the returned motion after the solve (a kink where a hinge is cut to its range):
            # the convergence statement is re-checked on the motion that is actually returned
            Qc = Q.copy()
            Qc[i] = q
            a2 = _pack(evaluate(st, cfg, pb, [i], Qc, mu_c, mu_L, cfg.groups), 0)
            res.update(post_clip_com_mps2=a2["com"], post_clip_L_nms=a2["L"])
            if s == "ok" and not (a2["com"] <= cfg.com_tol_mps2 and a2["L"] <= L_conv):
                s = "not_converged"
        v, a_ = fd_vel_acc(q[wlo - 1:whi + 2], H)
        # whole-output plausibility against the input (every sample, window boundaries and flag edges
        # included): the gates do not see a defect on single stance samples, so an ok must pass this too
        t_pl = time.perf_counter()
        pl = plausibility(m, q, pb.Q0[i], cands[i].flags, rate_hz=1.0 / H)
        res["plausibility"] = pl
        if s == "ok" and not pl["ok"]:
            s = "implausible"
        results[i] = SolveResult(q=q, qvel=v, qacc=a_, converged=(s == "ok"), iterations=iters[i], status=s,
                                 flights=fls[i], windows=[(wlo, whi)], residuals=res,
                                 compute_s=elapsed / len(active) + (time.perf_counter() - t_pl),
                                 clip_rad=clip, history=hist[i], plausibility=pl)
    return results
