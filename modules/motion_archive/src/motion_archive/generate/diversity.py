"""Descriptor normalisation, the niche archive and diversity shortlisting.

Nothing here chooses a motion. The functions only order and shorten a list of candidates that already passed the
gates, so that a person is shown a few that differ from each other. The final choice is always the person's.

* Normalisation: per descriptor ``(x - median) / IQR`` over the candidates that passed; a descriptor with IQR = 0,
  or one that is not measured for every candidate, is dropped and listed (never replaced by zero).
* Niche archive (the "one elite per cell" part of MAP-Elites, Mouret and Clune 2015, arXiv 1504.04909): two
  descriptors split into bins; each filled cell keeps its best candidate. One pass, no mutation loop.
* Farthest-point shortlist (Gonzalez 1985): start from the best elite, then repeatedly add the elite farthest from
  those already taken. Ties go to the smaller combination index.
* Optional k-medoids (PAM, Kaufman and Rousseeuw 1990): BUILD, then SWAP while the total distance falls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..errors import UsageError


@dataclass
class Normalised:
    names: list              # descriptors that are kept, sorted
    matrix: np.ndarray       # shape (n, len(names)), float64
    stats: dict              # name -> (median, iqr) for every kept descriptor
    dropped: list            # [(name, reason)]


def normalise(rows: list) -> Normalised:
    """``rows``: one ``{descriptor: float}`` per candidate (same order as the returned matrix)."""
    n = len(rows)
    if n == 0:
        return Normalised([], np.zeros((0, 0)), {}, [])
    common = set(rows[0])
    union = set(rows[0])
    for r in rows[1:]:
        common &= set(r)
        union |= set(r)
    dropped = [(name, "not measured for every candidate") for name in sorted(union - common)]
    names, cols, stats = [], [], {}
    for name in sorted(common):
        col = np.array([float(r[name]) for r in rows], dtype=np.float64)
        if not np.all(np.isfinite(col)):
            raise UsageError("a descriptor value is not finite")
        q1, med, q3 = np.percentile(col, [25, 50, 75])
        iqr = float(q3 - q1)
        if iqr == 0.0:
            dropped.append((name, "IQR is 0"))
            continue
        names.append(name)
        stats[name] = (float(med), iqr)
        cols.append((col - med) / iqr)
    mat = np.stack(cols, axis=1) if cols else np.zeros((n, 0))
    return Normalised(names, mat, stats, sorted(dropped))


def niche_cells(raw: list, niche: list) -> list:
    """Cell ``(a, b)`` of every candidate. ``raw``: ``{descriptor: float}`` per candidate. Bin edges are equal-width
    over the min..max of the candidates passed in; a descriptor with no range puts everything in bin 0."""
    dims = []
    for name, bins in niche:
        vals = []
        for r in raw:
            if name not in r:
                raise UsageError("a niche descriptor is not measured for every candidate that passed")
            vals.append(float(r[name]))
        dims.append((vals, bins))
    out = [[0, 0] for _ in raw]
    for d, (vals, bins) in enumerate(dims):
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 0.0)
        for i, v in enumerate(vals):
            if hi > lo:
                out[i][d] = min(bins - 1, int(math.floor((v - lo) / (hi - lo) * bins)))
    return [(a, b) for a, b in out]


def elites(cells: list, score: list) -> list:
    """One best candidate per filled cell (higher score wins, ties to the smaller position). Positions, ascending."""
    best: dict = {}
    for i, c in enumerate(cells):
        cur = best.get(c)
        if cur is None or (-score[i], i) < (-score[cur], cur):
            best[c] = i
    return sorted(best.values())


def _dist(mat: np.ndarray) -> np.ndarray:
    diff = mat[:, None, :] - mat[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def farthest_point(mat: np.ndarray, cand: list, score: list, n: int) -> list:
    """``cand``: positions (rows of ``mat``). Returns up to ``n`` of them in selection order. A point at distance 0
from a taken point is never added (the list is shorter instead, and the shortfall is reported)."""
    if n < 1:
        raise UsageError("the number of representatives must be >= 1")
    if not cand:
        return []
    first = min(cand, key=lambda i: (-score[i], i))
    taken = [first]
    d = _dist(mat)
    near = {i: d[i, first] for i in cand}
    while len(taken) < min(n, len(cand)):
        rest = [i for i in cand if i not in taken]
        nxt = min(rest, key=lambda i: (-near[i], i))
        if near[nxt] <= 0.0:                    # everything left sits on a taken point: it would not be different
            break
        taken.append(nxt)
        for i in cand:
            near[i] = min(near[i], d[i, nxt])
    return taken


def pam(mat: np.ndarray, cand: list, k: int) -> list:
    """Partitioning Around Medoids on the rows ``cand`` of ``mat``. Returns the medoid positions, ascending."""
    if k < 1:
        raise UsageError("the number of medoids must be >= 1")
    cand = list(cand)
    if len(cand) <= k:
        return sorted(cand)
    sub = mat[cand]
    D = _dist(sub)
    m = len(cand)
    first = min(range(m), key=lambda c: (float(D[c].sum()), c))
    med = [first]
    while len(med) < k:
        near = D[med].min(axis=0)
        best, best_gain = None, -1.0
        for c in range(m):
            if c in med:
                continue
            gain = float(np.maximum(0.0, near - D[c]).sum())
            if best is None or gain > best_gain:
                best, best_gain = c, gain
        med.append(best)

    def cost(ms):
        return float(D[ms].min(axis=0).sum())

    cur = cost(med)
    while True:
        best_cost, best_swap = cur, None
        for p in range(len(med)):
            for h in range(m):
                if h in med:
                    continue
                trial = med[:p] + [h] + med[p + 1:]
                c = cost(trial)
                if c < best_cost:
                    best_cost, best_swap = c, (p, h)
        if best_swap is None:
            break
        med[best_swap[0]] = best_swap[1]
        cur = best_cost
    return sorted(cand[c] for c in med)
