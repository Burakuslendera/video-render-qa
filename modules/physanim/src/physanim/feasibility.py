"""Physical feasibility metrics of a clip on a MuJoCo model (free-floating inverse dynamics).

The clip is resampled to a dense grid (see :mod:`physanim.spline`) and ``mj_inverse`` is run per sample with
contacts and joint limits disabled. The generalised force on the free root joint is then the external
wrench the motion needs; on a character that may only touch the floor with its feet this wrench must come
from the floor. The metrics compare it with what a floor can do:

* ``torque_ratio``: peak required joint torque / actuator bound in the same direction per actuated hinge
  (``torque_skip`` excludes joints whose torque is not meaningful here, e.g. leg joints, since the ground
  wrench is assigned to the root); ``torque_impossible``: hinges that need torque in a direction their
  actuators cannot push at all (e.g. a one-way motor);
* ``stance_fz_min_bw`` / ``stance_fz_max_bw``: vertical root force over stance samples, in body weights
  (must be >= 0: the floor cannot pull);
* ``air_force_resid_bw`` / ``air_moment_resid_nm``: root force and moment in flight (no foot flagged);
  should be ~0, nothing can push in the air;
* ``cop_outside_*``: the centre of pressure the floor would need, against the convex hull of the flagged
  feet's geoms (only samples where the vertical force is at least ``cop_min_fz_bw``);
* ``flag_floating``: key frames where a foot is flagged as in contact but its lowest point is higher than
  ``contact_dz`` above the floor;
* ``penetration_mm``: non-adjacent geom pairs of the character deeper than ``min_depth_mm`` at the keys.

Only limits that are set are judged; see :data:`DEFAULT_LIMITS`. The result is INFO when no judged
metric could be measured.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import __version__
from .clip import load_clip
from .geometry import convex_hull, geom_extreme_points, point_poly_dist
from .model import clip_qpos, layout
from .spline import resample_free_root

# metric -> "max" (value must be <= limit) or "min" (value must be >= limit)
LIMIT_KINDS = {"torque_ratio_max": "max", "torque_impossible_count": "max", "stance_fz_min_bw": "min", "stance_fz_max_bw": "max",
               "air_force_resid_bw": "max", "air_moment_resid_nm": "max", "cop_outside_mm_max": "max",
               "cop_outside_frac": "max", "flag_floating_count": "max", "penetration_mm_max": "max"}
# only the physically definite limits are on by default; residual and CoP limits depend on the model
# threshold-source: M (physical inverse-dynamics bounds: actuator torque <= 1.0, Fz >= 0, zero impossible torques or floating contact flags)
DEFAULT_LIMITS = {"torque_ratio_max": 1.0, "torque_impossible_count": 0, "stance_fz_min_bw": 0.0,
                  "flag_floating_count": 0}


@dataclass
class Foot:
    body: str
    geoms: list[str] | None = None      # None: every geom of the body


@dataclass
class CheckConfig:
    feet: dict[str, Foot] = field(default_factory=dict)   # "left" / "right"
    floor_z: float = 0.0
    contact_dz: float = 0.012
    rate_hz: float | None = None          # default: 1 / model timestep
    spline_end: str = "not-a-knot"
    torque_skip: list[str] = field(default_factory=list)   # substrings of joint names
    cop_min_fz_bw: float = 0.15
    cop_tolerance_m: float = 0.02
    min_depth_mm: float = 10.0
    skip_pairs: list[list[str]] = field(default_factory=list)          # geom name pairs
    skip_body_groups: list[list[str]] = field(default_factory=list)    # pairs inside one group are skipped
    skip_visual_geoms: bool = True        # geoms with contype = conaffinity = 0
    limits: dict = field(default_factory=lambda: dict(DEFAULT_LIMITS))

    @classmethod
    def from_dict(cls, d: dict) -> "CheckConfig":
        d = dict(d)
        feet = {k: Foot(**v) if isinstance(v, dict) else Foot(body=str(v)) for k, v in d.pop("feet", {}).items()}
        pen = d.pop("penetration", {})
        limits = dict(DEFAULT_LIMITS)
        limits.update(d.pop("limits", {}) or {})
        unknown = set(limits) - set(LIMIT_KINDS)
        if unknown:
            raise ValueError(f"unknown limits: {', '.join(sorted(unknown))}")
        top = {k: v for k, v in d.items() if not k.startswith("_")}
        bad = (set(top) - TOP_KEYS) | {f"penetration.{k}" for k in set(pen) - PENETRATION_KEYS}
        if bad:
            raise ValueError(f"unknown configuration keys: {', '.join(sorted(bad))}")
        cfg = cls(feet=feet, limits=limits, **top)
        for k, v in pen.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_file(cls, path) -> "CheckConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


PENETRATION_KEYS = {"min_depth_mm", "skip_pairs", "skip_body_groups", "skip_visual_geoms"}
TOP_KEYS = {"floor_z", "contact_dz", "rate_hz", "spline_end", "torque_skip", "cop_min_fz_bw", "cop_tolerance_m",
            *PENETRATION_KEYS}


def _windows(ts, mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append([round(float(ts[i]), 3), round(float(ts[j]), 3)])
            i = j + 1
        else:
            i += 1
    return out


def _actuator_torque_range(m, i):
    """Joint torque interval (lo, hi) actuator i can apply (gear x actuator force), or None if it is not
    bounded in N m. ``forcerange`` clamps the actuator force for every actuator type. For a pure motor (no
    activation dynamics, fixed gain, no bias) the force is gain x ctrl, so ``ctrlrange`` bounds it as well
    (both bounds are intersected). Servo-like actuators (bias terms: position, velocity) and actuators with
    activation dynamics have no force bound from ctrlrange, so without forcerange they count as unlimited."""
    force = None
    motor = (m.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_NONE
             and m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_FIXED
             and m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_NONE)
    if motor and m.actuator_ctrllimited[i]:
        g = float(m.actuator_gainprm[i, 0])
        c0, c1 = (float(x) for x in m.actuator_ctrlrange[i])
        force = (min(g * c0, g * c1), max(g * c0, g * c1))
    if m.actuator_forcelimited[i]:
        f0, f1 = (float(x) for x in m.actuator_forcerange[i])
        force = (f0, f1) if force is None else (max(force[0], f0), min(force[1], f1))
    if force is None:
        return None
    gear = float(m.actuator_gear[i, 0])
    lo, hi = gear * force[0], gear * force[1]
    return (min(lo, hi), max(lo, hi))


def _actuator_limits(m):
    """joint name -> (lo, hi) joint torque interval of the actuators driving it: the sum over its actuators
    (None if any of them is unbounded), intersected with the joint's own ``actuatorfrcrange`` when set."""
    lim: dict[str, tuple[float, float] | None] = {}
    for i in range(m.nu):
        if m.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j = int(m.actuator_trnid[i, 0])
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = m.joint(j).name
        r = _actuator_torque_range(m, i)
        if r is None or (name in lim and lim[name] is None):
            lim[name] = None
        else:
            prev = lim.get(name, (0.0, 0.0))
            lim[name] = (prev[0] + r[0], prev[1] + r[1])
    for name in lim:
        j = m.joint(name).id
        if m.jnt_actfrclimited[j]:
            c0, c1 = (float(x) for x in m.jnt_actfrcrange[j])
            lim[name] = (c0, c1) if lim[name] is None else (max(lim[name][0], c0), min(lim[name][1], c1))
    return lim


# threshold-source: M (numerical zero-torque floor below float64 inverse-dynamics noise)
TORQUE_EPS = 1e-6     # N m; smaller required torques count as zero


def torque_ratio(tau, lo: float, hi: float):
    """Per-sample ratio of the required torque to the bound in its direction (tau >= 0: hi, tau < 0: lo).
    Samples that need torque in a direction the actuators cannot push at all get NaN."""
    tau = np.asarray(tau, float)
    r = np.zeros_like(tau)
    pos, neg = tau > TORQUE_EPS, tau < -TORQUE_EPS
    r[pos] = tau[pos] / hi if hi > 0 else np.nan
    r[neg] = tau[neg] / lo if lo < 0 else np.nan
    return r


def _foot_geoms(m, foot: Foot) -> list[int]:
    if foot.geoms:
        return [m.geom(g).id for g in foot.geoms]
    b = m.body(foot.body).id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]


def penetration_pairs(m, cfg: CheckConfig, root_body: int):
    skip = {frozenset(p) for p in cfg.skip_pairs}
    groups = [set(g) for g in cfg.skip_body_groups]
    geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root_body
             and not (cfg.skip_visual_geoms and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)]
    bname = lambda g: m.body(int(m.geom_bodyid[g])).name
    gname = lambda g: m.geom(g).name or f"geom{g}"
    out = []
    for i, a in enumerate(geoms):
        for b in geoms[i + 1:]:
            ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
            if ba == bb or m.body_parentid[ba] == bb or m.body_parentid[bb] == ba:
                continue
            if frozenset((gname(a), gname(b))) in skip:
                continue
            if any({bname(a), bname(b)} <= grp for grp in groups):
                continue
            out.append((gname(a), gname(b), a, b))
    return out


def _shadow_ref(m, lay, tk, Qk, dt, dense, contact, ranges, spline_end, clip) -> dict:
    """Package D9 shadow mode (``PHYSANIM_REF_BACKEND`` = shadow / rust): the Rust sampler on copies of this check's
    inputs, compared with ``dense`` (which is not touched). Returns the ``shadow-ref/1`` report; see ref_backend.py.

    A wrong ``PHYSANIM_REF_*`` setting is a ``ValueError`` (the contract). Anything else that goes wrong while measuring
    is, in shadow mode, a NOTM report that names the error: shadow mode is diagnostic and never stops the check or
    changes its result. (``rust`` mode is a scratch diagnosis and raises.)"""
    from . import ref_backend as RB
    mode = RB.backend_mode()
    rules = RB.tangent_rules(None, mode)
    out = RB.scratch_out(None, required=(mode == "rust"))
    RB.sample_timeout(), RB.sample_budget()      # a bad setting is a ValueError now, not a swallowed NOTM later
    meta = clip.get("_meta", {}) or {}
    name = str(meta.get("name") or Path(str(clip.get("_path", "clip"))).stem)
    ctx = {"entry": "physanim.feasibility.check", "clip": name, "spline_end": spline_end}
    try:
        rep = _shadow_measure(RB, mode, rules, name, ctx, m, lay, tk, Qk, dt, dense, contact, ranges, spline_end)
    except Exception as e:                       # noqa: BLE001 - diagnostic only, see the docstring
        if mode == "rust":
            raise
        rep = RB.not_measured_report(mode, rules, f"shadow measurement failed: {type(e).__name__}: {e}", ctx)
    if out is not None:
        RB.write_report_checked(rep, out / RB.report_filename(name, tk, Qk), mode)
    return rep


def _shadow_measure(RB, mode, rules, name, ctx, m, lay, tk, Qk, dt, dense, contact, ranges, spline_end) -> dict:
    import time

    hq, hd = [lay.qposadr[n] for n in lay.hinges], [lay.dofadr[n] for n in lay.hinges]
    if not RB.standard_layout(hq, hd):
        return RB.not_measured_report(mode, rules, "hinges are not at qpos 7.. / dof 6.. in order", ctx)
    t = time.perf_counter()
    free = resample_free_root(tk, Qk, dt, hq, hd, m.nv, spline_end, None)       # old code without the clamp (a copy)
    py_wall = time.perf_counter() - t
    jr, unbounded = RB.finite_joint_range(ranges)
    ctx["unbounded_hinges"] = [lay.hinges[i] for i in unbounded]
    lo, hi = np.array(jr)[:, 0], np.array(jr)[:, 1]
    clamped = np.zeros(dense.v.shape, bool)
    clamped[:, 6:] = (free.q[:, 7:] < lo) | (free.q[:, 7:] > hi)
    legacy = RB.Legacy(q=dense.q, v=dense.v, a=dense.a, q_free=free.q, clamped=clamped)
    return RB.shadow_run(mode=mode, rules=rules, legacy=legacy, key_t=tk, key_q=Qk, t0=float(tk[0]),
                         contact_flags=contact, contact_names=("right", "left"), joint_names=lay.hinges,
                         joint_range=jr, dt=dt, model=m, py_wall_s=py_wall, clip=name, context=ctx)


def check(m: mujoco.MjModel, clip, cfg: CheckConfig | None = None, q_default=None) -> dict:
    cfg = cfg or CheckConfig()
    lay = layout(m)
    Qk, missing = clip_qpos(m, clip, q_default)
    tk = np.asarray(clip["t"], float)
    dt = 1.0 / cfg.rate_hz if cfg.rate_hz else float(m.opt.timestep)
    jids = [m.joint(n).id for n in lay.hinges]
    ranges = [tuple(m.jnt_range[j]) if m.jnt_limited[j] else (-np.inf, np.inf) for j in jids]
    dense = resample_free_root(tk, Qk, dt, [lay.qposadr[n] for n in lay.hinges], [lay.dofadr[n] for n in lay.hinges],
                               m.nv, cfg.spline_end, ranges)
    n = len(dense.ts)
    flags_k = {"right": np.asarray(clip["foot_contact_right"], bool), "left": np.asarray(clip["foot_contact_left"], bool)}
    sides = [s for s in ("right", "left") if s in cfg.feet]
    contact = np.zeros((n, 2), bool)
    for i, s in enumerate(("right", "left")):
        contact[:, i] = flags_k[s][dense.key_index]
    shadow = None
    if os.environ.get("PHYSANIM_REF_BACKEND", "") not in ("", "py"):       # D9 shadow mode; the default does nothing here
        shadow = _shadow_ref(m, lay, tk, Qk, dt, dense, contact, ranges, cfg.spline_end, clip)
    d = mujoco.MjData(m)
    saved_flags = m.opt.disableflags
    m.opt.disableflags = saved_flags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
    try:
        lims = _actuator_limits(m)
        act = [j for j in lay.hinges if j in lims]
        T = np.zeros((n, len(act)))
        W = np.zeros((n, 6))
        for k in range(n):
            d.qpos[:] = dense.q[k]
            d.qvel[:] = dense.v[k]
            d.qacc[:] = dense.a[k]
            mujoco.mj_inverse(m, d)
            W[k] = d.qfrc_inverse[:6]
            T[k] = [d.qfrc_inverse[lay.dofadr[j]] for j in act]
    finally:
        m.opt.disableflags = saved_flags
    bw = float(m.body_subtreemass[lay.root_body]) * float(np.linalg.norm(m.opt.gravity))   # the character only
    torque, unlimited, impossible, bounds = {}, [], {}, {}
    for i, j in enumerate(act):
        if any(s in j for s in cfg.torque_skip):
            continue
        if lims[j] is None:
            unlimited.append(j)
            continue
        lo, hi = lims[j]
        bounds[j] = [round(lo, 6), round(hi, 6)]
        r = torque_ratio(T[:, i], lo, hi)
        bad = np.isnan(r)
        if bad.any():                     # torque needed in a direction the actuators cannot give
            kb = int(np.flatnonzero(bad)[np.argmax(np.abs(T[bad, i]))])
            impossible[j] = [round(float(T[kb, i]), 3), round(float(dense.ts[kb]), 3)]
        rr = np.where(bad, 0.0, r)
        kk = int(np.argmax(rr))
        torque[j] = [round(float(rr[kk]), 3), round(float(dense.ts[kk]), 3)]
    torque = dict(sorted(torque.items(), key=lambda kv: -kv[1][0]))
    air = ~(contact[:, 0] | contact[:, 1])
    st = ~air
    fz = W[:, 2] / bw
    # centre of pressure vs support polygon
    foot_geoms = {s: _foot_geoms(m, cfg.feet[s]) for s in sides}
    cop_out = np.zeros(n)
    cop_eval = np.zeros(n, bool)          # samples where the CoP was evaluated (stance, Fz high enough)
    rb = lay.root_body
    for k in np.nonzero(st)[0]:
        F = W[k, :3]
        if F[2] < cfg.cop_min_fz_bw * bw or not sides:
            continue
        d.qpos[:] = dense.q[k]
        mujoco.mj_kinematics(m, d)
        R = d.xmat[rb].reshape(3, 3)
        M = R @ W[k, 3:6]
        r = d.xpos[rb]
        h = r[2] - cfg.floor_z
        p = np.array([r[0] - (M[1] + h * F[0]) / F[2], r[1] + (M[0] - h * F[1]) / F[2]])
        pts = [geom_extreme_points(m, d, g)[:, :2] for i, s in enumerate(("right", "left"))
               if s in foot_geoms and contact[k, i] for g in foot_geoms[s]]
        if not pts:
            continue
        hull = convex_hull(np.vstack(pts))
        cop_out[k] = max(0.0, point_poly_dist(p, hull))
        cop_eval[k] = True
    # key-frame kinematics: floating flagged feet and penetrations
    floating = []
    pairs = penetration_pairs(m, cfg, rb)
    pens: dict[str, list] = {}
    pen_max = 0.0
    N = len(Qk)
    for k in range(N):
        d.qpos[:] = Qk[k]
        mujoco.mj_kinematics(m, d)
        for s in sides:
            if flags_k[s][k]:
                low = min(float(geom_extreme_points(m, d, g)[:, 2].min()) for g in foot_geoms[s])
                if low - cfg.floor_z > cfg.contact_dz:
                    floating.append([s, k, round(low - cfg.floor_z, 4)])
        for a, b, ga, gb in pairs:
            dist = mujoco.mj_geomDistance(m, d, ga, gb, 0.05, None)
            if dist < 0:
                mm = -float(dist) * 1000
                pen_max = max(pen_max, mm)
                key = f"{a}|{b}"
                if mm > cfg.min_depth_mm and (key not in pens or mm > pens[key][0]):
                    pens[key] = [round(mm, 1), k]
    meta = clip.get("_meta", {}) or {}
    rep = dict(tool="physanim.check", version=__version__,
               clip=meta.get("name") or Path(str(clip.get("_path", "clip"))).stem, frames=N,
               fps=float(np.asarray(clip["fps"])), rate_hz=round(1.0 / dt, 6), spline_end=cfg.spline_end,
               missing_joints=missing, body_weight_n=round(bw, 3),
               torque_ratio=torque, torque_ratio_max=max((v[0] for v in torque.values()), default=None),
               torque_unlimited=unlimited, torque_limits=bounds,
               torque_impossible=impossible, torque_impossible_count=len(impossible) if bounds else None,
               stance_fz_min_bw=round(float(fz[st].min()), 3) if st.any() else None,
               stance_fz_min_t=round(float(dense.ts[st][np.argmin(fz[st])]), 3) if st.any() else None,
               stance_fz_max_bw=round(float(fz[st].max()), 3) if st.any() else None,
               air_time_s=round(float(air.sum() * dt), 3),
               air_force_resid_bw=round(float(np.abs(W[air, :3]).max() / bw), 4) if air.any() else None,
               air_moment_resid_nm=round(float(np.abs(W[air, 3:]).max()), 3) if air.any() else None,
               cop_outside_mm_max=round(float(cop_out.max() * 1000), 1) if cop_eval.any() else None,
               cop_outside_t=round(float(dense.ts[int(np.argmax(cop_out))]), 3) if (cop_out > 0).any() else None,
               cop_outside_frac=round(float((cop_out > cfg.cop_tolerance_m).sum() / cop_eval.sum()), 4)
               if cop_eval.any() else None,
               cop_samples=int(cop_eval.sum()),
               cop_outside_windows=_windows(dense.ts, cop_out > cfg.cop_tolerance_m),
               flag_floating=floating, flag_floating_count=len(floating) if sides else None,
               penetration_mm=dict(sorted(pens.items(), key=lambda kv: -kv[1][0])[:8]),
               penetration_mm_max=round(pen_max, 1))
    if shadow is not None:
        rep["shadow_ref"] = shadow
    rep["checks"] = judge(rep, cfg.limits)
    failed = [k for k, v in rep["checks"].items() if v["pass"] is False]
    measured = [v for v in rep["checks"].values() if v["pass"] is not None]
    rep["result"] = "FAIL" if failed else ("PASS" if measured else "INFO")
    rep["failed"] = failed
    return rep


def judge(rep: dict, limits: dict) -> dict:
    out = {}
    for name, lim in limits.items():
        if lim is None:
            continue
        v = rep.get(name)
        kind = LIMIT_KINDS[name]
        ok = None if v is None else (v <= lim if kind == "max" else v >= lim)
        out[name] = {"value": v, "limit": lim, "kind": kind, "pass": ok}
    return out


def check_files(model_path, clip_path, config_path=None) -> dict:
    from .model import load_model
    m = load_model(model_path)
    cfg = CheckConfig.from_file(config_path) if config_path else CheckConfig()
    return check(m, load_clip(clip_path), cfg)
