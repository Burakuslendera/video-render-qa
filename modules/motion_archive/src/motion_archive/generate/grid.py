"""The parameter grid of a sweep: full product of the axes, or a deterministic sub-sample of ``k`` combinations.

Sampling is a fixed-seed shuffle of the grid indices, done with SHA-256 only (no random-number library), so the
same axes, ``k`` and seed give the same combinations on any machine and any Python version. The seed is written
into the ``sweep/1`` recipe.
"""
from __future__ import annotations

import hashlib

from ..errors import UsageError
from ..ids import canonical_json, sha256_bytes
from .api import ParamSet

MAX_GRID = 2_000_000
SEED_MAX = 2 ** 31 - 1


def grid_size(axes: list) -> int:
    n = 1
    for a in axes:
        n *= len(a.values)
    return n


def _rank(seed: int, grid_index: int) -> bytes:
    return hashlib.sha256(f"sweep-order:{seed}:{grid_index}".encode("ascii")).digest()


def derive_seed(base_seed: int, grid_index: int) -> int:
    d = hashlib.sha256(f"combo-seed:{base_seed}:{grid_index}".encode("ascii")).digest()
    return int.from_bytes(d[:4], "big") % SEED_MAX


def grid_indices(total: int, k: int, seed: int) -> list:
    """The grid indices a sweep of size ``k`` covers, ascending. The whole grid when it has at most ``k`` points."""
    if total <= k:
        return list(range(total))
    order = sorted(range(total), key=lambda i: (_rank(seed, i), i))
    return sorted(order[:k])


def decode(axes: list, grid_index: int) -> dict:
    """Mixed-radix decode; the first axis varies slowest."""
    vals: dict = {}
    rem = grid_index
    for a in reversed(axes):
        rem, r = divmod(rem, len(a.values))
        vals[a.name] = a.values[r]
    return {a.name: vals[a.name] for a in axes}


def params_sha256(values: dict, seed: int) -> str:
    return sha256_bytes(canonical_json({"values": {k: values[k] for k in sorted(values)}, "seed": seed}))


def build_grid(axes: list, k: int, seed: int) -> tuple:
    """``(params, grid_size)``. ``params[i].index == i``."""
    if not (isinstance(k, int) and not isinstance(k, bool) and k >= 1):
        raise UsageError("the sweep size must be an integer >= 1")
    if not (isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed <= SEED_MAX):
        raise UsageError("the sweep seed must be an integer between 0 and 2**31 - 1")
    total = grid_size(axes)
    if total > MAX_GRID:
        raise UsageError(f"the grid has more than {MAX_GRID} combinations; narrow the axes")
    picks = grid_indices(total, k, seed)
    params = [ParamSet(index=i, values=decode(axes, g), seed=derive_seed(seed, g)) for i, g in enumerate(picks)]
    return params, total
