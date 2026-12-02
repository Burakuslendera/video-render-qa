"""The generator interface (frozen with A6): ``SlotSpec``, ``Axis``, ``ParamSet``, ``Generated``, ``Generator``.

The engine names nothing of the domain a generator works in. A generator receives a ``SlotSpec`` whose ``hints`` are
opaque to the engine, declares its axes, and answers batches. There is no per-item ``run`` method: the engine
always calls ``run_batch`` (one batch = one GPU call for a GPU generator).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from ..errors import UsageError
from ..ids import canonical_json, find_floats, sha256_bytes

NAME_RE = re.compile(r"[a-z0-9-]+")
AXIS_RE = re.compile(r"[a-z0-9_]+")
DESCRIPTOR_RE = re.compile(r"[a-z0-9_]+")
MAX_AXES = 16
MAX_AXIS_VALUES = 1024


@dataclass(frozen=True)
class SlotSpec:
    video: str
    slot: str
    context: dict            # configured context vocabulary only
    base: list               # archive ids to vary; may be empty
    hints: dict              # opaque to the engine; the generator validates it

    def doc(self) -> dict:
        return {"video": self.video, "slot": self.slot, "context": dict(self.context), "base": list(self.base),
                "hints": dict(self.hints)}

    def sha256(self) -> str:
        d = self.doc()
        bad = find_floats(d)
        if bad:
            raise UsageError("a SlotSpec carries no floats (write decimals as repr strings)")
        return sha256_bytes(canonical_json(d))


@dataclass(frozen=True)
class Axis:
    name: str                # [a-z0-9_]+
    values: list             # str or int; decimals as repr strings


@dataclass(frozen=True)
class ParamSet:
    index: int               # position inside the sweep, 0 .. k-1 (every index comes back exactly once)
    values: dict             # axis name -> value
    seed: int                # derived per combination from the base seed


@dataclass
class Generated:
    index: int
    l1: Path | None          # None = the run failed (the candidate becomes NOTM)
    l0: dict
    run_json: Path | None
    parents: list
    compute_s: str           # repr string of a finite, non-negative float
    model: Path | None = None   # the model file of the clip; needed to run gates and to add the clip to the archive
    extra: dict = field(default_factory=dict)


class Generator(Protocol):
    name: str                # [a-z0-9-]+
    version: str
    needs_gpu: bool
    max_batch: int           # >= 1
    budget_s: int            # > 0
    niche: list              # two (descriptor name, bin count) pairs

    def axes(self, slot: SlotSpec) -> list: ...
    def run_batch(self, params: list, out_dir: Path) -> list: ...
    def descriptors(self, l1: Path) -> dict: ...                      # may return {}
    def quality(self, l1: Path, gates: dict) -> float | None: ...     # None = the engine default


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_generator(g: Any) -> None:
    """Interface violations are usage errors (exit 2): a generator that breaks the contract never runs."""
    name = getattr(g, "name", None)
    if not (isinstance(name, str) and NAME_RE.fullmatch(name)):
        raise UsageError("a generator needs a name matching [a-z0-9-]+")
    if not (isinstance(getattr(g, "version", None), str) and g.version):
        raise UsageError("a generator needs a non-empty version string")
    if not isinstance(getattr(g, "needs_gpu", None), bool):
        raise UsageError("generator.needs_gpu must be a boolean")
    if not (_is_int(getattr(g, "max_batch", None)) and g.max_batch >= 1):
        raise UsageError("generator.max_batch must be an integer >= 1")
    if not (_is_int(getattr(g, "budget_s", None)) and g.budget_s >= 1):
        raise UsageError("generator.budget_s must be an integer >= 1")
    niche = getattr(g, "niche", None)
    if not (isinstance(niche, (list, tuple)) and len(niche) == 2):
        raise UsageError("generator.niche must list exactly two (descriptor name, bin count) pairs")
    seen = set()
    for pair in niche:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and isinstance(pair[0], str)
                and DESCRIPTOR_RE.fullmatch(pair[0]) and _is_int(pair[1]) and pair[1] >= 1):
            raise UsageError("generator.niche entries must look like (name, bins) with bins >= 1")
        seen.add(pair[0])
    if len(seen) != 2:
        raise UsageError("generator.niche needs two different descriptor names")
    for meth in ("axes", "run_batch", "descriptors", "quality"):
        if not callable(getattr(g, meth, None)):
            raise UsageError(f"generator.{meth} is missing")


def validate_axes(axes: Any) -> list:
    if not (isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)) and axes):
        raise UsageError("generator.axes must return a non-empty list of Axis")
    if len(axes) > MAX_AXES:
        raise UsageError(f"a generator may declare at most {MAX_AXES} axes")
    names: set[str] = set()
    for a in axes:
        if not isinstance(a, Axis) or not (isinstance(a.name, str) and AXIS_RE.fullmatch(a.name)):
            raise UsageError("an axis needs a name matching [a-z0-9_]+")
        if a.name in names:
            raise UsageError("two axes have the same name")
        names.add(a.name)
        vals = a.values
        if not (isinstance(vals, (list, tuple)) and 1 <= len(vals) <= MAX_AXIS_VALUES):
            raise UsageError(f"axis {a.name} needs between 1 and {MAX_AXIS_VALUES} values")
        for v in vals:
            if not (isinstance(v, str) or _is_int(v)):
                raise UsageError(f"axis {a.name}: values are strings or integers (decimals as repr strings)")
        if len({(type(v).__name__, v) for v in vals}) != len(vals):
            raise UsageError(f"axis {a.name} has a repeated value")
    return list(axes)


def check_compute_s(v: Any) -> str:
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            f = math.nan
        if math.isfinite(f) and f >= 0 and v == repr(f):
            return v
    raise UsageError("Generated.compute_s must be the repr string of a finite, non-negative float")
