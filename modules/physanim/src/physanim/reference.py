"""``Reference600``: the 600 Hz reference-motion contract (numpy only, no MuJoCo import).

A ``Reference600`` is one character's reference motion sampled on a fixed 600 Hz grid. It is the interface
between the tracker's reference (studio ``physics/ref600_adapter.py``), the flight solver and the transfer
sampler. The full contract (time base, units, frames, quaternion and hemisphere rules, events) is in
``docs/REFERENCE600.md``; this module is its executable form: construct, :meth:`Reference600.validate`,
:meth:`Reference600.save` / :meth:`Reference600.load`, and the event helpers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE_HZ = 600
DT = 1.0 / RATE_HZ
FORMAT = "physanim-reference600"
REVISION = 1
CLAMP_RULES = ("zero_clamped", "source")
DIGEST_FORMAT = "physanim-model-digest"      # must equal physanim.model.DIGEST_FORMAT / DIGEST_REV (tested)
DIGEST_REV = 1
EVENT_KEYS = ("kind", "t_sim", "frame_sub")
KIND_RE = re.compile(r"[a-z][a-z0-9_]*(:[a-z0-9_]+)?")      # used with fullmatch
# threshold-source: M (float64 time-to-600Hz-sample floor slack, docs/REFERENCE600.md)
SUB_TOL = 1e-6          # tolerance (in samples) when mapping t_sim to frame_sub
# threshold-source: M (Reference600 unit-quaternion norm tolerance |q| - 1, docs/REFERENCE600.md)
UNIT_TOL = 1e-6         # tolerance of |root quaternion| - 1
# meta keys every producer must write (see docs/REFERENCE600.md, "Metadata"); value checks in validate()
REQUIRED_META = ("source", "joint_names", "model_profile", "model_digest", "clip_sha256", "spline", "pad_s",
                 "sim_time_of_clip_zero_s", "clamp_velocity_rule", "time_grid_max_dev_s")


class ReferenceError(ValueError):
    """The reference violates the Reference600 contract."""


def frame_sub_of(t_sim: float, t0: float) -> int:
    """Index of the last 600 Hz sample at or before ``t_sim`` (``SUB_TOL`` samples of slack)."""
    return int(np.floor((float(t_sim) - float(t0)) * RATE_HZ + SUB_TOL))


def make_event(kind: str, t_sim: float, t0: float) -> dict:
    """An event ``{kind, t_sim, frame_sub}`` with ``frame_sub`` derived from ``t_sim`` and ``t0``."""
    return {"kind": str(kind), "t_sim": float(t_sim), "frame_sub": frame_sub_of(t_sim, t0)}


def _lead(first) -> float:
    """First non-zero of (w, x, y, z): the component whose sign decides the hemisphere of a sample."""
    return next((float(c) for c in first if c != 0.0), 1.0)


def hemisphere_fix(quat: np.ndarray) -> np.ndarray:
    """Return a copy of a (N, 4) w-first quaternion track obeying the hemisphere rule.

    Rule: sample 0 has ``w >= 0`` (when ``w == 0`` the first non-zero of x, y, z is positive) and every
    sample has a non-negative dot product with its predecessor. The rotations are unchanged (q and -q).
    """
    q = np.array(quat, dtype=np.float64, copy=True)
    if len(q) == 0:
        return q
    first = q[0]
    if _lead(first) < 0.0:
        q[0] = -first
    for k in range(1, len(q)):
        if q[k] @ q[k - 1] < 0.0:
            q[k] = -q[k]
    return q


def events_from_contact(contact_flags: np.ndarray, names, t0: float) -> list[dict]:
    """Touchdown / take-off events from per-foot boolean flags on the 600 Hz grid.

    ``touchdown:<name>`` at the first sample of a flagged run, ``takeoff:<name>`` at the first sample
    after it. A foot already flagged at sample 0 produces no touchdown (the state before sample 0 is unknown).
    """
    contact = np.asarray(contact_flags, bool)
    out = []
    for i, name in enumerate(names):
        ch = np.nonzero(contact[1:, i] != contact[:-1, i])[0] + 1
        for k in ch:
            out.append(make_event(("touchdown:" if contact[k, i] else "takeoff:") + str(name), t0 + k * DT, t0))
    out.sort(key=lambda e: (e["t_sim"], e["kind"]))
    return out


@dataclass
class Reference600:
    """600 Hz reference motion. Field meanings and units: ``docs/REFERENCE600.md``.

    ``q`` (n, nq): MuJoCo qpos, root free joint first (position m, unit quaternion w x y z), then hinges (rad).
    ``qvel`` (n, nv), ``nv = nq - 1``: MuJoCo qvel (root linear world m/s, root angular body frame rad/s, hinges
    rad/s). ``qacc`` (n, nv) or None: ``d qvel / dt``. ``contact_flags`` (n, F) bool: per-foot stance flags named by
    ``contact_names``. ``events``: list of ``{kind, t_sim, frame_sub}``. ``meta``: JSON-able dict.
    """
    t0: float
    q: np.ndarray
    qvel: np.ndarray
    contact_flags: np.ndarray
    contact_names: tuple
    qacc: np.ndarray | None = None
    events: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    clamped: np.ndarray | None = None      # (n, nv) bool: dof held at a joint limit (qvel/qacc are 0 there)
    key_mask: np.ndarray | None = None     # (n,) bool: samples on a producer key / phase node
    strict_mask: np.ndarray | None = None  # (n,) bool: samples inside a strict (clip-exact) span

    def __post_init__(self):
        self.contact_names = tuple(self.contact_names)

    # ------------------------------------------------------------------ derived
    @property
    def n(self) -> int:
        return int(self.q.shape[0])

    @property
    def rate_hz(self) -> int:
        return RATE_HZ

    @property
    def dt(self) -> float:
        return DT

    @property
    def t(self) -> np.ndarray:
        """Sample times ``t0 + k / 600`` (computed, never stored)."""
        return self.t0 + np.arange(self.n) / RATE_HZ

    # ------------------------------------------------------------------ contract check
    def validate(self) -> "Reference600":
        """Raise :class:`ReferenceError` on the first contract violation; return ``self`` otherwise."""
        def bad(msg):
            raise ReferenceError(msg)

        if not np.isfinite(self.t0):
            bad("t0 must be finite")
        for name in ("q", "qvel", "qacc"):
            a = getattr(self, name)
            if a is None and name == "qacc":
                continue
            if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.ndim != 2:
                bad(f"{name} must be a 2-D float64 array")
            if not a.flags.c_contiguous:
                bad(f"{name} must be C-contiguous")
            if not np.isfinite(a).all():
                bad(f"{name} has non-finite values")
        n, nq = self.q.shape
        if n < 1 or nq < 8:
            bad(f"q must be (n >= 1, nq >= 8: free root + at least one hinge), got {self.q.shape}")
        if self.qvel.shape != (n, nq - 1):
            bad(f"qvel must be {(n, nq - 1)} (nv = nq - 1), got {self.qvel.shape}")
        if self.qacc is not None and self.qacc.shape != self.qvel.shape:
            bad(f"qacc must match qvel {self.qvel.shape}, got {self.qacc.shape}")
        c = self.contact_flags
        if not isinstance(c, np.ndarray) or c.dtype != np.bool_ or c.ndim != 2 or c.shape[0] != n:
            bad(f"contact_flags must be a bool array (n, F) with n = {n}")
        if not c.flags.c_contiguous:
            bad("contact_flags must be C-contiguous")
        if not isinstance(self.contact_names, tuple) or len(self.contact_names) != c.shape[1] \
                or len(set(self.contact_names)) != c.shape[1]:
            bad("contact_names must be a tuple, unique, one per contact_flags column")
        if not all(isinstance(s, str) and re.fullmatch(r"[a-z][a-z0-9_]*", s) for s in self.contact_names):
            bad("contact_names must match [a-z][a-z0-9_]*")
        if (self.clamped is not None and isinstance(self.clamped, np.ndarray) and self.clamped.ndim == 2
                and self.clamped.shape[1] >= 6 and self.clamped[:, :6].any()):
            bad("clamped must not mark the root dofs 0..5")
        for name, shape in (("clamped", self.qvel.shape), ("key_mask", (n,)), ("strict_mask", (n,))):
            a = getattr(self, name)
            if a is not None and (not isinstance(a, np.ndarray) or a.dtype != np.bool_ or a.shape != shape
                                  or not a.flags.c_contiguous):
                bad(f"{name} must be a C-contiguous bool array {shape}")
        rq = self.q[:, 3:7]
        if np.abs(np.linalg.norm(rq, axis=1) - 1.0).max() > UNIT_TOL:
            bad(f"root quaternion is not unit within {UNIT_TOL}")
        if _lead(rq[0]) < 0.0:
            bad("hemisphere rule: sample 0 must have w >= 0")
        if n > 1:
            dots = np.einsum("ij,ij->i", rq[1:], rq[:-1])
            if (dots < 0.0).any():
                bad(f"hemisphere rule: quaternion sign flip at sample {int(np.argmax(dots < 0.0)) + 1}")
        t_end = self.t0 + (n - 1) * DT
        last = None
        for i, e in enumerate(self.events):
            if not isinstance(e, dict) or tuple(sorted(e)) != tuple(sorted(EVENT_KEYS)):
                bad(f"event {i} must have exactly the keys {EVENT_KEYS}")
            if not isinstance(e["kind"], str) or not KIND_RE.fullmatch(e["kind"]):
                bad(f"event {i}: kind {e['kind']!r} does not match {KIND_RE.pattern}")
            if isinstance(e["t_sim"], (bool, np.bool_)) or not isinstance(e["t_sim"], (int, float, np.floating, np.integer)) \
                    or not np.isfinite(e["t_sim"]):
                bad(f"event {i}: t_sim must be a finite number")
            if isinstance(e["frame_sub"], (bool, np.bool_)) or not isinstance(e["frame_sub"], (int, np.integer)):
                bad(f"event {i}: frame_sub must be an int")
            fs = frame_sub_of(e["t_sim"], self.t0)
            if not 0 <= fs < n or e["t_sim"] > t_end + SUB_TOL * DT:
                bad(f"event {i}: t_sim outside [t0, t0 + (n-1)/600]")
            if int(e["frame_sub"]) != fs:
                bad(f"event {i}: frame_sub is not floor((t_sim - t0) * 600)")
            if last is not None and (float(e["t_sim"]), e["kind"]) < last:
                bad(f"event {i}: events must be sorted by (t_sim, kind)")
            last = (float(e["t_sim"]), e["kind"])
        self._validate_meta(bad)
        return self

    def _validate_meta(self, bad):
        m = self.meta
        if not isinstance(m, dict):
            bad("meta must be a dict")

        def walk(x, path="meta"):
            if isinstance(x, dict):
                for k, v in x.items():
                    if not isinstance(k, str):
                        bad(f"{path}: dict keys must be str (JSON would turn {k!r} into a string)")
                    walk(v, f"{path}.{k}")
            elif isinstance(x, (list, tuple)):
                for j, v in enumerate(x):
                    walk(v, f"{path}[{j}]")
            elif isinstance(x, float):
                if not np.isfinite(x):
                    bad(f"{path}: non-finite float")
            elif not (x is None or isinstance(x, (str, int, bool))):
                bad(f"{path}: {type(x).__name__} is not JSON-able")
        walk(m)
        if "t_clip0_s" in m:
            bad("meta must not contain t_clip0_s (use sim_time_of_clip_zero_s; see the time-axis section)")
        missing = [k for k in REQUIRED_META if k not in m]
        if missing:
            bad(f"meta is missing required keys {missing}")
        if m["clamp_velocity_rule"] not in CLAMP_RULES:
            bad(f"meta.clamp_velocity_rule must be one of {CLAMP_RULES}")
        if m["clamp_velocity_rule"] == "zero_clamped":
            if self.clamped is None:
                bad("clamp_velocity_rule 'zero_clamped' needs the `clamped` mask")
            if (self.qvel[self.clamped] != 0.0).any() or (self.qacc is not None and (self.qacc[self.clamped] != 0.0).any()):
                bad("clamp_velocity_rule 'zero_clamped': qvel/qacc must be exactly 0 where `clamped` is set")
        if not isinstance(m["joint_names"], list) or not all(isinstance(s, str) for s in m["joint_names"]):
            bad("meta.joint_names must be a list of str")
        if len(m["joint_names"]) != self.q.shape[1] - 7:
            bad(f"meta.joint_names must list the {self.q.shape[1] - 7} hinges")
        mp = m["model_profile"]
        if not (isinstance(mp, dict) and isinstance(mp.get("legs"), str) and isinstance(mp.get("ranges"), str)):
            bad("meta.model_profile must be {legs: str, ranges: str}")
        if m["clip_sha256"] is not None and not (isinstance(m["clip_sha256"], str)
                                                 and re.fullmatch(r"[0-9a-f]{64}", m["clip_sha256"])):
            bad("meta.clip_sha256 must be null or a 64-char lower-case hex sha256")
        md = m["model_digest"]
        if md is not None:
            if not (isinstance(md, dict) and set(md) - {"json"} == {"format", "rev", "hash"}
                    and isinstance(md["format"], str) and isinstance(md["rev"], int) and not isinstance(md["rev"], bool)
                    and isinstance(md["hash"], str) and re.fullmatch(r"[0-9a-f]{64}", md["hash"])
                    and (("json" not in md) or isinstance(md["json"], str))):
                bad("meta.model_digest must be null or {format: str, rev: int, hash: 64-hex[, json: str]}")
            if md["format"] != DIGEST_FORMAT or md["rev"] != DIGEST_REV:
                bad(f"meta.model_digest is {md['format']}/{md['rev']}, this contract needs {DIGEST_FORMAT}/{DIGEST_REV}")
        if not isinstance(m["spline"], str) or not m["spline"]:
            bad("meta.spline must be a non-empty str")
        pad = m["pad_s"]
        if not (isinstance(pad, dict) and set(pad) == {"pre", "post"}
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in pad.values())):
            bad("meta.pad_s must be {pre: >= 0, post: >= 0}")
        for k in ("sim_time_of_clip_zero_s", "time_grid_max_dev_s"):
            if isinstance(m[k], bool) or not isinstance(m[k], (int, float)):
                bad(f"meta.{k} must be a number")
        if m["time_grid_max_dev_s"] < 0:
            bad("meta.time_grid_max_dev_s must be >= 0")

    # ------------------------------------------------------------------ storage
    def save(self, path) -> Path:
        """Write a ``.npz`` (arrays exact, events and meta as JSON strings); returns the path actually written
        (``.npz`` is appended when missing, as numpy does)."""
        self.validate()
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        events = [{"kind": e["kind"], "t_sim": float(e["t_sim"]), "frame_sub": int(e["frame_sub"])} for e in self.events]
        arrays = dict(
            format=np.array(FORMAT), rev=np.array(REVISION), rate_hz=np.array(RATE_HZ), t0=np.array(self.t0, np.float64),
            q=self.q, qvel=self.qvel, contact_flags=self.contact_flags, contact_names=np.array(self.contact_names, dtype=str),
            events_json=np.array(json.dumps(events, sort_keys=True)),
            meta_json=np.array(json.dumps(self.meta, sort_keys=True, allow_nan=False)))
        for name in ("qacc", "clamped", "key_mask", "strict_mask"):
            if getattr(self, name) is not None:
                arrays[name] = getattr(self, name)
        with open(path, "wb") as f:
            np.savez(f, **arrays)
        return path

    @classmethod
    def load(cls, path) -> "Reference600":
        try:
            with np.load(Path(path), allow_pickle=False) as z:
                if "format" not in z.files or str(z["format"]) != FORMAT:
                    raise ReferenceError(f"not a {FORMAT} file")
                if int(z["rev"]) != REVISION or int(z["rate_hz"]) != RATE_HZ:
                    raise ReferenceError(f"unsupported rev {int(z['rev'])} / rate {int(z['rate_hz'])} Hz")
                opt = {k: z[k] for k in ("qacc", "clamped", "key_mask", "strict_mask") if k in z.files}
                ref = cls(t0=float(z["t0"]), q=z["q"], qvel=z["qvel"], contact_flags=z["contact_flags"],
                          contact_names=tuple(str(s) for s in z["contact_names"]),
                          events=json.loads(str(z["events_json"])), meta=json.loads(str(z["meta_json"])), **opt)
        except ReferenceError:
            raise
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise ReferenceError(f"cannot read {path} as a {FORMAT} file: {exc!r}") from exc
        return ref.validate()
