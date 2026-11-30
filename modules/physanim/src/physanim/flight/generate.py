"""Batch-first flight candidates in the shape of the motion-archive ``Generator`` protocol.

A candidate is the base reference perturbed by four parameters, all solved together by
:func:`physanim.flight.solve_batch` (numpy, one chunk of ``max_batch`` candidates at a time; the solver is
kinematic, so no physics rollout and no GPU):

* ``takeoff_shift`` (samples): every flight's take-off flag edge moves by this much (the flight keeps its centre
  offset by the same amount);
* ``flight_scale``: every flight's duration is scaled (rounded to whole samples);
* ``crouch``: the given crouch dofs are scaled by this factor over each stance run (raised-cosine blend, zero at
  the run ends) and clipped to their range;
* ``arm_phase`` (samples): the given arm dofs are delayed by this many samples (negative = earlier).

The engine knows no model or sport names: the caller passes the dof names of the crouch and arm groups.
``run_batch`` returns one :class:`Generated` per input index, exactly once; a candidate that cannot be built or
solved has ``l1 = None`` (its gates are then not measured).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..reference import Reference600
from .measure import TOOL_VERSION, measure, output_reference
from .phases import PhaseError, flights, shift_flags, windows
from .solver import Candidate, SolveError, SolverConfig, _check_candidate, solve_batch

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
        if abs(self.takeoff_shift) > 120 or abs(self.arm_phase) > 120:
            raise ValueError("takeoff_shift and arm_phase must be within +-120 samples")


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


def perturb(m, base: Reference600, p: Perturbation, *, crouch_dofs, arm_dofs, min_air: int = 6, blend: int = 30,
            pad: int = 90, edge: int = 3):
    """``(q, flags, q_feet)`` of the perturbed candidate. ``q_feet`` is per foot (F, n, nq): a sample that became
    stance holds the foot pose of the stance sample it continues (the nearest flagged sample of that foot).

    The crouch and arm changes are confined to the solve windows of the shifted flags (``pad`` / ``edge`` as the
    solver uses them), ramped to zero over ``blend`` samples at the window ends: outside the windows the motion is
    the base motion, which the solver does not touch."""
    q = base.q.copy()
    fl0 = base.contact_flags
    fls = flights(fl0, min_air)
    shifts = []
    for f in fls:
        L = f.n_air
        L2 = int(round(L * p.flight_scale))
        s_off = p.takeoff_shift - (L2 - L) // 2
        shifts.append((int(s_off), int(s_off + L2 - L)))
    flags = shift_flags(fl0, shifts, min_air) if fls else fl0.copy()
    ww = np.zeros(base.n)
    for lo, hi in (windows(flights(flags, min_air), base.n, pad, edge) if fls else []):
        a, b = lo + edge, hi - edge
        k = np.arange(a, b + 1)
        ramp = np.minimum(np.minimum(k - a, b - k) / max(blend, 1), 1.0)
        ww[k] = 0.5 - 0.5 * np.cos(np.pi * ramp)
    # crouch: scale the crouch dofs over each stance run (both feet or one), blended to zero at the run ends
    st = flags.any(1)
    w = np.zeros(base.n)
    for a, b in _runs(st):
        k = np.arange(a, b + 1)
        ramp = np.minimum(np.minimum(k - a, b - k) / max(blend, 1), 1.0)
        w[k] = 0.5 - 0.5 * np.cos(np.pi * ramp)
    w *= ww
    for qa, lo, hi, lim in _dof_cols(m, crouch_dofs):
        x = q[:, qa] * (1.0 + (p.crouch - 1.0) * w)
        q[:, qa] = np.clip(x, lo, hi) if lim else x
    # arm phase: delay the arm dofs
    if p.arm_phase:
        idx = np.clip(np.arange(base.n) - p.arm_phase, 0, base.n - 1)
        for qa, *_ in _dof_cols(m, arm_dofs):
            q[:, qa] = base.q[:, qa] + ww * (base.q[idx, qa] - base.q[:, qa])
    F = fl0.shape[1]
    q_feet = np.repeat(base.q[None], F, axis=0)
    for fi in range(F):
        was = np.nonzero(fl0[:, fi])[0]
        new = np.nonzero(flags[:, fi] & ~fl0[:, fi])[0]
        if len(new) and len(was):
            near = was[np.abs(was[None, :] - new[:, None]).argmin(1)]
            q_feet[fi, new] = base.q[near]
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
        self.m, self.base, self.feet, self.cfg = model, base, tuple(feet), cfg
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
                q, flags, q_feet = perturb(self.m, self.base, pert, crouch_dofs=self.crouch_dofs, arm_dofs=self.arm_dofs,
                                           min_air=self.cfg.min_air_samples, pad=int(round(self.cfg.pad_s * 600)),
                                           edge=self.cfg.edge)
                c = Candidate(q=q, flags=flags, q_feet=q_feet)
                _check_candidate(c, self.m, len(self.feet), self.base.n)
                built.append((ps, pert, c))
            except (PhaseError, SolveError, ValueError) as ex:
                fails[ps.index] = f"{type(ex).__name__}: {ex}"
        results = []
        t0 = time.perf_counter()
        if built:
            try:
                results = solve_batch(self.m, [b[2] for b in built], self.cfg)
            except (SolveError, PhaseError) as ex:
                for ps, _, _ in built:
                    fails[ps.index] = f"{type(ex).__name__}: {ex}"
                built, results = [], []
        wall = time.perf_counter() - t0
        out = {}
        for (ps, pert, c), r in zip(built, results):
            out[ps.index] = self._write(ps, pert, c, r, out_dir, wall / max(1, len(built)))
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

    def _write(self, ps, pert, c, r, out_dir, wall_each):
        d = out_dir / f"{ps.index:04d}"
        d.mkdir(parents=True, exist_ok=True)
        rec = {"index": ps.index, "values": ps.values, "seed": ps.seed, "status": r.status,
               "iterations": r.iterations, "compute_s": repr(float(r.compute_s)), "wall_share_s": repr(float(wall_each))}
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
                (d / "gates.json").write_text(json.dumps(doc, indent=1, default=str))
                rec["gates"] = {g["id"]: g["status"] for g in doc["gates"]}
            except Exception as ex:              # noqa: BLE001 - recorded, the candidate is then not measured
                rec["error"] = f"{type(ex).__name__}: {ex}"
                l1 = None
        rj = d / "run.json"
        rj.write_text(canon(rec))
        return Generated(ps.index, l1, {"values": ps.values, "seed": ps.seed}, rj,
                         [{"relation": "sweep", "params_sha256": params_sha256(ps)}], repr(float(r.compute_s)))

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
