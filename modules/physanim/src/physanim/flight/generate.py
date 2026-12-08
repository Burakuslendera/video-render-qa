"""Batch-first flight candidates in the shape of the motion-archive ``Generator`` protocol.

A candidate is the base reference perturbed by four parameters, all solved together by
:func:`physanim.flight.solve_batch` (numpy, one chunk of ``max_batch`` candidates at a time; the solver is
kinematic, so no physics rollout and no GPU):

* ``takeoff_shift`` (samples): every flight's take-off flag edge moves by this much (the flight keeps its centre
  offset by the same amount);
* ``flight_scale``: every flight's duration is scaled (rounded to whole samples);
* ``crouch``: the given crouch dofs are scaled by this factor over each stance run (C2 smootherstep blend, zero at
  the run and solve-window ends) and clipped to their range;
* ``arm_phase`` (samples): the given arm dofs are smoothly delayed by this many samples (negative = earlier) via
  C2 smootherstep phase warp inside each solve window.

The engine knows no model or sport names: the caller passes the dof names of the crouch and arm groups.
``run_batch`` returns one :class:`Generated` per input index, exactly once; a candidate that cannot be built or
solved has ``l1 = None`` (its gates are then not measured).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..reference import Reference600
from .contact import floor_lift, sole_heights, stance_penetration
from .measure import TOOL_VERSION, measure, output_reference
from .phases import PhaseError, flights, shift_flags, windows
from .solver import Candidate, SolveError, SolverConfig, _check_candidate, solve_batch
from .warp import (
    build_time_warp,
    clamp_joint_limits,
    delay_arm_dofs,
    limit_aware_gain,
    resample_q,
    stance_envelope,
    warp_stance_flags,
    window_envelope,
)

#: Accepted range of the integer axes (``Perturbation.validate``). Inside it the C2 time warp / arm delay still
#: need room in the pads around the flights, which depends on the base (flight lengths, spacing) and on
#: ``flight_scale``: when the room is missing ``perturb`` raises :class:`PhaseError` (``run_batch`` records the
#: candidate as an error, not measured) instead of returning a weaker (C1, non-monotone) warp. Measured on the keys46
#: base: none of the 1000 fast-lane draws (seeds 0-49: shift +-20, scale 0.85-1.15, arm +-30) is refused, but this is a
#: measurement, not a guarantee: other bases and the corners of the accepted range can still be refused.
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; accepted perturbation range for Perturbation.validate; fast-lane draws use +-20)
MAX_TAKEOFF_SHIFT = 40
# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; accepted arm phase-warp range for Perturbation.validate; fast-lane draws use +-30)
MAX_ARM_PHASE = 40

#: Solve-window pad (s) of the generator's candidates is computed from the base clip (:func:`pad_rule`), not set
#: by hand. A perturbed candidate moves the contact flags and the stance poses; the base clip's sole can still be sunk
#: by up to 15 mm for ~70 samples around the last landing (keys46: the left sole is below -1 mm on samples 1045..1114,
#: flag at 1089) and the samples beyond the window are frozen at those base values, so a window ending right behind the
#: sunk part leaves no room to bring the foot to the floor (F03 regime B, FLIGHT_SOLVER.md "Stance contact").
#: The rule was fixed from the mechanics BEFORE any gate sweep (FLIGHT_SOLVER.md, "Pad rule"): for every corner of
#: the fast-lane envelope (take-off shift +-20, flight scale 0.85 / 1.15) the last free sample of the last window,
#: ``hi - edge - inset``, lies at least ``PAD_RULE_MARGIN`` (20) samples (one 30 fps frame) behind the last sample
#: ``S_end`` of the first contiguous run of soles below ``PAD_RULE_SUNK_M`` (-1 mm) after the last base flight. For
#: keys46 (S_end = 1114) that needs 133 samples (0.2217 s), rounded up to the 0.01 s grid: 0.23 s. The reference
#: solve (``solve_batch`` with the config as given) is not affected. No headroom is added: a change of the margin
#: needs new pre-registered held-out sets (issue #89).
PAD_RULE_SUNK_M = -0.001
# threshold-source: M (one 30 fps frame = 20 samples at 600 Hz behind sunk sole run, FLIGHT_SOLVER.md Pad rule)
PAD_RULE_MARGIN = 20
PAD_RULE_SHIFT = 20
PAD_RULE_SCALES = (0.85, 1.15)
# threshold-source: M (0.01 s pad rounding grid at 600 Hz, FLIGHT_SOLVER.md Pad rule)
PAD_GRID_SAMPLES = 6                    # 0.01 s at 600 Hz
# threshold-source: M (2-sample solve-window boundary inset shared with perturb, FLIGHT_SOLVER.md Pad rule)
WINDOW_INSET = 2                        # ``perturb`` default, shared with the rule

AXIS_NAMES = ("takeoff_shift", "flight_scale", "crouch", "arm_phase", "seed")


@dataclass(frozen=True)
class SlotSpec:
    video: str
    slot: str
    context: dict
    base: list
    hints: dict


@dataclass(frozen=True)
class Axis:
    name: str
    values: list                   # ints, or floats as repr strings


@dataclass(frozen=True)
class ParamSet:
    index: int
    values: dict                   # axis name -> value
    seed: int


@dataclass
class Generated:
    index: int
    l1: Path | None
    l0: dict
    run_json: Path | None
    parents: list = field(default_factory=list)
    compute_s: str = "0.0"


@dataclass(frozen=True)
class Perturbation:
    takeoff_shift: int = 0
    flight_scale: float = 1.0
    crouch: float = 1.0
    arm_phase: int = 0
    seed: int = 0

    @classmethod
    def of(cls, values: dict, seed: int = 0) -> "Perturbation":
        unknown = set(values) - set(AXIS_NAMES)
        if unknown:
            raise ValueError(f"unknown axes {sorted(unknown)}")
        p = cls(takeoff_shift=int(values.get("takeoff_shift", 0)), flight_scale=float(values.get("flight_scale", 1.0)),
                crouch=float(values.get("crouch", 1.0)), arm_phase=int(values.get("arm_phase", 0)),
                seed=int(values.get("seed", seed)))
        p.validate()
        return p

    def validate(self):
        if not (math.isfinite(self.flight_scale) and 0.5 <= self.flight_scale <= 2.0):
            raise ValueError("flight_scale must be in [0.5, 2]")
        if not (math.isfinite(self.crouch) and 0.5 <= self.crouch <= 1.5):
            raise ValueError("crouch must be in [0.5, 1.5]")
        if abs(self.takeoff_shift) > MAX_TAKEOFF_SHIFT or abs(self.arm_phase) > MAX_ARM_PHASE:
            raise ValueError(
                f"takeoff_shift and arm_phase must be within +-{MAX_TAKEOFF_SHIFT} / +-{MAX_ARM_PHASE} samples "
                "(the C2 time warp needs room in the pads; larger shifts cannot be warped without a kink)")


def _dof_cols(m, names):
    out = []
    for nm in names:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{nm!r} is not a hinge of the model")
        out.append((int(m.jnt_qposadr[j]), float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1]), bool(m.jnt_limited[j])))
    return out


def _runs(mask):
    """(start, end) inclusive of the True runs of a 1-D mask."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def _flight_shifts(fl0, takeoff_shift: int, flight_scale: float) -> list[tuple[int, int]]:
    """``(dt_takeoff, dt_landing)`` of every flight for a take-off shift and a duration scale (shared by
    :func:`perturb` and :func:`pad_rule`, so the rule sees the windows the generator builds)."""
    shifts = []
    for f in fl0:
        L = f.n_air
        L2 = int(round(L * flight_scale))
        s_off = takeoff_shift - (L2 - L) // 2
        shifts.append((int(s_off), int(s_off + L2 - L)))
    return shifts


def pad_rule(low: np.ndarray, flags: np.ndarray, *, min_air: int = 6, edge: int = 3, inset: int = WINDOW_INSET,  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples of the pad rule, mirrors the flight phase default)
             margin: int = PAD_RULE_MARGIN, sunk_m: float = PAD_RULE_SUNK_M, shift: int = PAD_RULE_SHIFT,
             scales=PAD_RULE_SCALES) -> dict:
    """The pre-registered pad rule of the generator, computed from the base clip (no gate is involved).

    ``low`` is the ``(n, F)`` sole height (m) of the base clip (``contact.sole_heights``), ``flags`` its contact
    flags. ``S_end`` is the last sample of the first contiguous run of samples after the last base flight whose
    lowest sole point (any foot) is below ``sunk_m``. The rule value is the smallest pad (samples), rounded up to the
    0.01 s grid, for which every corner of the envelope (take-off shift +-``shift`` x flight scale in ``scales``)
    has ``hi - edge - inset - S_end >= margin`` with ``hi`` the end of the last solve window.

    Returns plain JSON types: ``s_end`` (None when the rule does not apply), ``pad_samples`` (exact need), ``pad_s``
    (0.0 when the rule does not apply), ``margin``, ``satisfiable`` and ``reason`` (None when applied). The rule does
    not apply (``pad_s`` 0.0, so ``max(cfg.pad_s, rule)`` is the config) when no sole is sunk after the last flight,
    when the sunk run reaches the last sample (open, no end to stay behind) or when no pad can satisfy it
    (``satisfiable`` False); corners whose shifted flags are refused are skipped (the generator refuses those
    candidates too) and listed in ``refused_corners``."""
    low, flags = np.asarray(low, float), np.asarray(flags, bool)
    if low.ndim != 2 or low.shape != flags.shape:
        raise ValueError(f"low {low.shape} and flags {flags.shape} must be the same (n, feet) shape")
    n = len(low)
    out = {"s_end": None, "pad_samples": None, "pad_s": 0.0, "margin": int(margin), "sunk_m": float(sunk_m),
           "satisfiable": True, "reason": None, "refused_corners": []}
    fl0 = flights(flags, min_air)
    if not fl0:
        out["reason"] = "no flight"
        return out
    after = np.nonzero(low.min(axis=1) < sunk_m)[0]
    after = after[after > fl0[-1].b]
    if len(after) == 0:
        out["reason"] = "no sunk sole after the last flight"
        return out
    e = int(after[0])
    sunk = set(int(i) for i in after)
    while e + 1 in sunk:
        e += 1
    if e >= n - 1:
        out["reason"] = "the sunk run reaches the last sample"
        return out
    out["s_end"] = e
    corners = []
    for sh in (-int(shift), int(shift)):
        for sc in scales:
            try:
                fl1 = flights(shift_flags(flags, _flight_shifts(fl0, sh, float(sc)), min_air), min_air)
            except PhaseError:
                out["refused_corners"].append([sh, float(sc)])
                continue
            corners.append(fl1)
    if not corners:
        out["reason"] = "every corner is refused"
        out["satisfiable"] = False
        return out
    need = None
    for pad in range(1, n + 1):
        ok = True
        for fl1 in corners:
            try:
                hi = windows(fl1, n, pad, edge)[-1][1]
            except PhaseError:
                ok = False
                break
            if hi - edge - inset - e < margin:
                ok = False
                break
        if ok:
            need = pad
            break
    if need is None:
        out["reason"] = "no pad satisfies the rule inside the record"
        out["satisfiable"] = False
        return out
    steps = -(-need // PAD_GRID_SAMPLES)
    out["pad_samples"], out["pad_s"] = int(need), steps / 100.0
    return out


def perturb(
    m,
    base: Reference600,
    p: Perturbation,
    *,
    crouch_dofs,
    arm_dofs,
    min_air: int = 6,  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples kept by a perturbation)
    pad: int = 90,
    edge: int = 3,
    crouch_blend: int = 60,
    arm_blend: int = 80,
    inset: int = 2,
    crouch_margin: float | None = 0.03,  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; crouch perturbation margin in metres)
    crouch_radius: int = 40,  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; crouch perturbation radius in samples)
    feet=None,
    report: dict | None = None,
):
    """``(q, flags, q_feet)`` of the perturbed candidate.

    Inside each solve window ``[lo + edge + inset, hi - edge - inset]``, the base trajectory and mid-stance
    contact flags are smoothly time-warped via a globally C2 cubic B-spline warp (``physanim.flight.warp``) so
    that shifted flight edges align with the kinematic motion and ``q_feet`` tracks the warped pose without
    stale-pose snaps. Crouch scaling and ``arm_phase`` delay use C2 quintic smootherstep envelopes confined to
    the solve windows (ramped over ``crouch_blend`` and ``arm_blend`` samples, inset by ``inset`` samples from
    the frozen window boundaries). Outside the solve windows the motion is bit-for-bit identical to ``base.q``;
    a zero perturbation short-circuits to an exact copy of ``base``.

    Nothing degrades silently: when the C2 time warp or the arm delay does not exist for the requested parameters
    a :class:`PhaseError` is raised (``run_batch`` records it as the candidate's error, the candidate is then not
    measured). ``report`` (optional dict) receives what was actually applied: ``warp`` (see
    :func:`build_time_warp`), ``clamp`` (joint-limit clamp cells and largest excess per joint, per stage),
    ``crouch`` (effective stance weight statistics) and ``arm`` (effective delay statistics). ``warp`` also holds
    ``min_arm_dtau`` next to ``min_dtau``: the smallest step of the arm time map (``None`` when the arm is not delayed).
    """
    rep = report if report is not None else {}
    fl0_arr = base.contact_flags
    F = fl0_arr.shape[1]
    if p.takeoff_shift == 0 and p.flight_scale == 1.0 and p.crouch == 1.0 and p.arm_phase == 0:
        rep.update({"warp": {"kind": "identity"}, "clamp": {}, "crouch": None, "arm": None})
        return (
            np.ascontiguousarray(base.q.copy()),
            np.ascontiguousarray(fl0_arr.copy()),
            np.ascontiguousarray(np.repeat(base.q[None], F, axis=0)),
        )

    fl0 = flights(fl0_arr, min_air)
    shifts = _flight_shifts(fl0, p.takeoff_shift, p.flight_scale)
    flags = shift_flags(fl0_arr, shifts, min_air) if fl0 else fl0_arr.copy()
    fl1 = flights(flags, min_air) if fl0 else []
    wins1 = windows(fl1, base.n, pad, edge) if fl1 else []

    # Root A: C2 time-warp base trajectory, mid-stance flags, and stance foot targets
    rep["warp"] = {}
    tau = build_time_warp(base.n, fl0, fl1, wins1, edge=edge, inset=inset, report=rep["warp"])
    rep["warp"]["min_arm_dtau"] = None          # set by the arm delay below (smallest step of the arm time map)
    rep["clamp"] = {"resample": {}, "crouch": {}, "arm": {}}
    q_warped = resample_q(m, base.q, tau, clamp_limits=True, stats=rep["clamp"]["resample"])
    flags = warp_stance_flags(fl0_arr, flags, fl0, fl1, wins1, tau, edge=edge, inset=inset)
    q_feet = np.repeat(q_warped[None], F, axis=0)
    q = q_warped.copy()

    rep["crouch"] = None
    rep["arm"] = None
    # Root B: C2 smootherstep stance-scoped crouch perturbation
    if p.crouch != 1.0 and crouch_dofs:
        w_s = stance_envelope(base.n, flags, crouch_blend)
        ww_c = window_envelope(base.n, wins1, crouch_blend, edge=edge, inset=inset)
        w = w_s * ww_c
        cols = [qa for qa, *_ in _dof_cols(m, crouch_dofs)]
        nz = w > 0.0
        if np.any(nz):
            gain_stats: dict | None = None
            gain = np.ones_like(w)
            if crouch_margin is not None:                     # None: clamp only (the first version)
                gain_stats = {}
                gain = limit_aware_gain(m, q_warped, cols, w, p.crouch, crouch_margin, crouch_radius, stats=gain_stats)
            scale = 1.0 + (p.crouch - 1.0) * (w * gain)[nz]
            for qa in cols:
                q[nz, qa] = q[nz, qa] * scale
            clamp_joint_limits(m, q, cols=cols, rows=nz, stats=rep["clamp"]["crouch"])
            inner = np.zeros(base.n, dtype=bool)          # stance samples inside the window interiors
            for lo, hi in wins1:
                inner[max(0, lo + edge + inset): max(0, hi - edge - inset + 1)] = True
            st_rows = np.any(flags, axis=1) & inner
            rep["crouch"] = {"blend": int(crouch_blend), "max_weight": float(w.max()),
                             "mean_stance_weight": float(w[st_rows].mean()) if np.any(st_rows) else None,
                             "samples_ge_0.99": int((w >= 0.99).sum()), "limit_gain": gain_stats}

    # Root C: C2 smootherstep smooth arm_phase delay
    if p.arm_phase != 0 and arm_dofs:
        ww_a = window_envelope(base.n, wins1, arm_blend, edge=edge, inset=inset)
        q = delay_arm_dofs(m, base.q, q, tau, ww_a, arm_dofs, p.arm_phase, clamp_limits=True,
                           stats=rep["clamp"]["arm"], report=rep["warp"])
        rep["arm"] = {"blend": int(arm_blend), "max_delay_samples": float(abs(p.arm_phase) * ww_a.max()),
                      "samples_full_delay": int((ww_a >= 0.99).sum())}

    # Root D: the stance-foot targets rest on the floor (contact-aware targets, ``physanim.flight.contact``)
    rep["floor_lift"] = None
    if feet is not None:
        low = sole_heights(m, q_warped, feet)
        inner = np.zeros(base.n, dtype=bool)
        for lo, hi in wins1:
            inner[lo + edge: hi - edge + 1] = True               # the samples the solver may move
        dz = floor_lift(low, flags, rows=inner)
        for fi in range(F):
            q_feet[fi, :, 2] += dz[:, fi]
        rep["floor_lift"] = {"max_m": [float(dz[:, fi].max()) for fi in range(F)],
                             "samples": [int((dz[:, fi] > 0).sum()) for fi in range(F)]}

    return np.ascontiguousarray(q), np.ascontiguousarray(flags), np.ascontiguousarray(q_feet)


def canon(x) -> str:
    """Canonical JSON (sorted keys, no spaces) used for every hash."""
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


class FlightGenerator:
    """``Generator`` of solved flight variants of one base reference."""
    name = "flight-solver"
    version = TOOL_VERSION
    needs_gpu = False
    budget_s = 3600
    niche = [("peak_height", 4), ("duration", 4)]

    def __init__(self, model, base: Reference600, feet, cfg: SolverConfig, *, crouch_dofs, arm_dofs,
                 span: tuple[int, int] | None = None, axes: list[Axis] | None = None, max_batch: int | None = None):
        base.validate()
        if not flights(base.contact_flags, cfg.min_air_samples):
            # every variant would be a solver "skip": nothing solved can never be an output that passes
            raise ValueError(f"base reference has no flight of >= {cfg.min_air_samples} samples: nothing to solve")
        self.m, self.base, self.feet = model, base, tuple(feet)
        self.pad_rule = pad_rule(sole_heights(model, base.q, self.feet), base.contact_flags,
                                 min_air=cfg.min_air_samples, edge=cfg.edge)
        self.cfg = dataclasses.replace(cfg, pad_s=max(cfg.pad_s, self.pad_rule["pad_s"]))
        self.crouch_dofs, self.arm_dofs = tuple(crouch_dofs), tuple(arm_dofs)
        _dof_cols(model, self.crouch_dofs)
        _dof_cols(model, self.arm_dofs)
        self.span = span
        self.max_batch = int(max_batch or cfg.batch_chunk)
        if self.max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self._axes = axes

    def axes(self, slot: SlotSpec | None = None) -> list[Axis]:
        if self._axes is not None:
            return list(self._axes)
        return [Axis("takeoff_shift", [-20, 0, 20]), Axis("flight_scale", ["0.85", "1.0", "1.15"]),
                Axis("crouch", ["0.9", "1.0", "1.1"]), Axis("arm_phase", [-30, 0, 30]), Axis("seed", [0])]

    def run_batch(self, params: list[ParamSet], out_dir: Path) -> list[Generated]:
        out_dir = Path(out_dir)
        if len(params) > self.max_batch:
            raise ValueError(f"run_batch got {len(params)} params, max_batch is {self.max_batch}")
        if len({p.index for p in params}) != len(params):
            raise ValueError("duplicate ParamSet.index in one batch")
        built, fails = [], {}
        for ps in params:
            try:
                pert = Perturbation.of(ps.values, ps.seed)
                prep: dict = {}
                q, flags, q_feet = perturb(self.m, self.base, pert, crouch_dofs=self.crouch_dofs, arm_dofs=self.arm_dofs,
                                           min_air=self.cfg.min_air_samples, pad=int(round(self.cfg.pad_s * 600)),
                                           edge=self.cfg.edge, inset=WINDOW_INSET, feet=self.feet, report=prep)
                c = Candidate(q=q, flags=flags, q_feet=q_feet)
                _check_candidate(c, self.m, len(self.feet), self.base.n)
                built.append((ps, pert, c, prep))
            except (PhaseError, SolveError, ValueError) as ex:
                fails[ps.index] = f"{type(ex).__name__}: {ex}"
        results = []
        t0 = time.perf_counter()
        if built:
            try:
                results = solve_batch(self.m, [b[2] for b in built], self.cfg)
            except (SolveError, PhaseError) as ex:
                for ps, _, _, _ in built:
                    fails[ps.index] = f"{type(ex).__name__}: {ex}"
                built, results = [], []
        wall = time.perf_counter() - t0
        out = {}
        for (ps, pert, c, prep), r in zip(built, results):
            out[ps.index] = self._write(ps, pert, c, r, out_dir, wall / max(1, len(built)), prep)
        for ps in params:
            if ps.index in fails:
                d = out_dir / f"{ps.index:04d}"
                d.mkdir(parents=True, exist_ok=True)
                rj = d / "run.json"
                rj.write_text(canon({"index": ps.index, "values": ps.values, "seed": ps.seed, "error": fails[ps.index]}))
                out[ps.index] = Generated(ps.index, None, {"values": ps.values, "seed": ps.seed}, rj, [], "0.0")
        got = [out[p.index] for p in params if p.index in out]
        if len(got) != len(params):
            raise AssertionError("run_batch accounting: an index is missing")
        return got

    def _write(self, ps, pert, c, r, out_dir, wall_each, prep=None):
        d = out_dir / f"{ps.index:04d}"
        d.mkdir(parents=True, exist_ok=True)
        rec = {"index": ps.index, "values": ps.values, "seed": ps.seed, "status": r.status,
               "iterations": r.iterations, "compute_s": repr(float(r.compute_s)), "wall_share_s": repr(float(wall_each)),
               "window_pad_s": self.cfg.pad_s, "pad_rule": self.pad_rule, "perturbation": prep}
        l1 = None
        if r.q is not None and np.isfinite(r.q).all():
            prov = {"solver": "physanim.flight", "version": TOOL_VERSION, "status": r.status,
                    "params": {k: (v if isinstance(v, int) else str(v)) for k, v in ps.values.items()}}
            try:
                ref = output_reference(self.m, self.base, r.q, flags=c.flags, provenance=prov)
                l1 = d / "ref600.npz"
                ref.save(l1)
                doc = measure(self.m, ref, self.feet, result=r, span=self.span, input_q=c.q,
                              inputs={"l1": l1.name, "params_sha256": params_sha256(ps)})
                # the penetration is measured BEFORE gates.json exists: when it cannot be measured the candidate is
                # not measured at all and no PASS verdict is left on disk
                rec["stance_penetration"] = self._penetration(c, ref)
                (d / "gates.json").write_text(json.dumps(doc, indent=1, default=str))
                rec["gates"] = {g["id"]: g["status"] for g in doc["gates"]}
            except Exception as ex:              # noqa: BLE001 - recorded, the candidate is then not measured
                rec.pop("stance_penetration", None)
                rec["error"] = f"{type(ex).__name__}: {ex}"
                (d / "gates.json").unlink(missing_ok=True)       # a stale verdict of an earlier run must not survive
                l1 = None
        rj = d / "run.json"
        rj.write_text(canon(rec))
        return Generated(ps.index, l1, {"values": ps.values, "seed": ps.seed}, rj,
                         [{"relation": "sweep", "params_sha256": params_sha256(ps)}], repr(float(r.compute_s)))

    def _penetration(self, c, ref) -> dict:
        """Deepest flagged-sole penetration (m) over the judged span, of the solver input and of the output;
        a value that cannot be measured (no flagged sample in the span) is ``None``. A model or shape error is
        not ``None``: it raises ``AssertionError`` (the candidate is then recorded as not measured)."""
        out = {}
        for tag, q in (("input", c.q), ("output", ref.q)):
            try:
                out[tag] = stance_penetration(sole_heights(self.m, q, self.feet), c.flags, self.span)
            except ValueError as ex:
                raise AssertionError(f"stance penetration of the {tag}: {ex}") from ex
        return out

    def descriptors(self, l1: Path) -> dict:
        ref = Reference600.load(l1)
        fls = flights(ref.contact_flags, self.cfg.min_air_samples)
        if not fls:
            return {}
        from ..kinks import com_trajectory
        com = com_trajectory(self.m, ref.q)
        peak = max(float(com[f.a:f.b + 1, 2].max() - com[f.a - 1, 2]) for f in fls)
        dur = float(np.mean([f.n_air for f in fls])) / 600.0
        return {"peak_height": peak, "duration": dur}

    def quality(self, l1: Path, gates: dict) -> float | None:
        return None


def params_sha256(ps: ParamSet) -> str:
    return sha256_text(canon({"values": {k: (v if isinstance(v, int) else str(v)) for k, v in ps.values.items()},
                              "seed": int(ps.seed)}))


def fast_lane_params(n: int = 20, seed: int = 0) -> list[ParamSet]:
    """The C33 fast lane draws: take-off flag +-1 frame (20 samples at 30 fps), flight duration +-15 %, crouch
    +-10 %, arm swing phase +-30 samples; deterministic from ``seed``."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        v = {"takeoff_shift": int(rng.integers(-20, 21)), "flight_scale": repr(round(float(rng.uniform(0.85, 1.15)), 4)),
             "crouch": repr(round(float(rng.uniform(0.9, 1.1)), 4)), "arm_phase": int(rng.integers(-30, 31)),
             "seed": int(seed * 1000 + i)}
        out.append(ParamSet(index=i, values=v, seed=int(seed * 1000 + i)))
    return out
