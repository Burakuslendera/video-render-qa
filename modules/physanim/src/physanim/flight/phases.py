"""Phase times from 600 Hz contact flags (J1) and solve windows.

A flight is a maximal run of samples ``a..b`` with no foot flagged (:func:`physanim.flight_metrics.air_mask`).
Its take-off is sample ``a`` (the first airborne sample) and its landing sample ``b + 1``; the solver makes the
CoM ballistic over ``a - 1 .. b + 1`` (the last stance sample before and the first after are the junctions where
the contact force ends and starts), so the phase times are exactly the flag edges, at 1/600 s, with no time
scaling. A flight that touches either end of the record is open and cannot be solved (its neighbouring stance is
missing): :class:`PhaseError`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..flight_metrics import air_mask, phases_from_mask


class PhaseError(ValueError):
    """Contact flags that cannot be split into solvable flight phases."""


@dataclass(frozen=True)
class Flight:
    a: int           # first airborne sample (take-off)
    b: int           # last airborne sample; landing is b + 1

    @property
    def n_air(self) -> int:
        return self.b - self.a + 1


def check_flags(flags) -> np.ndarray:
    f = np.asarray(flags)
    if f.dtype != bool:
        raise PhaseError(f"contact flags must be bool, got {f.dtype}")
    if f.ndim != 2 or f.shape[0] < 1 or f.shape[1] < 1:
        raise PhaseError(f"contact flags must be (n, feet) with n, feet >= 1, got shape {f.shape}")
    return f


def flights(flags, min_air_samples: int = 6) -> list[Flight]:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples of a flight, 10 ms at 600 Hz)
    """Closed flights of a (n, feet) flag array. Raises :class:`PhaseError` for an open flight."""
    f = check_flags(flags)
    n = f.shape[0]
    out = []
    for a, b in phases_from_mask(air_mask(f), min_air_samples):
        if a == 0 or b == n - 1:
            raise PhaseError(f"flight {a}..{b} touches an end of the {n}-sample record: no stance to solve against")
        out.append(Flight(int(a), int(b)))
    return out


def windows(fl: list[Flight], n: int, pad: int, edge: int) -> list[tuple[int, int]]:
    """Sample ranges ``[lo, hi]`` (inclusive) of the joint flight + neighbouring stance windows: each flight
    padded by ``pad`` samples on both sides, overlapping windows merged, clipped so that ``edge`` fixed samples
    and the two finite-difference neighbours stay inside the record."""
    if pad < 1 or edge < 2:
        raise PhaseError("pad must be >= 1 and edge >= 2")
    out: list[list[int]] = []
    for f in sorted(fl, key=lambda x: x.a):
        lo = max(f.a - 1 - pad, 2)
        hi = min(f.b + 1 + pad, n - 3)
        if f.a - 1 - lo < edge + 2 or hi - (f.b + 1) < edge + 2:
            raise PhaseError(f"flight {f.a}..{f.b} is too close to an end of the record for a solve window")
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def shift_flags(flags, shifts: list[tuple[int, int]], min_air_samples: int = 6) -> np.ndarray:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; minimum airborne samples of a flight, 10 ms at 600 Hz)
    """Move the take-off and landing edge of every flight: ``shifts[i] = (dt_off, dt_land)`` in samples
    (negative = earlier). A sample that becomes airborne loses its flags; a sample that becomes stance takes
    the flags of the stance sample it now continues (the one before the old take-off, or after the old landing).
    Raises :class:`PhaseError` when a shifted flight would vanish, reach an end or swallow a neighbour."""
    f = check_flags(flags).copy()
    fl = flights(f, min_air_samples)
    if len(shifts) != len(fl):
        raise PhaseError(f"{len(shifts)} shifts for {len(fl)} flights")
    n = f.shape[0]
    out = f.copy()
    prev_end = -1
    for (fi, (s_off, s_land)) in zip(fl, shifts):
        if not (isinstance(s_off, (int, np.integer)) and isinstance(s_land, (int, np.integer))):
            raise PhaseError("shifts must be integers (samples)")
        a, b = fi.a + int(s_off), fi.b + int(s_land)
        if b - a + 1 < min_air_samples:
            raise PhaseError(f"flight {fi.a}..{fi.b} shifted by {s_off}/{s_land} is shorter than {min_air_samples} samples")
        if a < 2 or b > n - 3 or a <= prev_end + 2:
            raise PhaseError(f"flight {fi.a}..{fi.b} shifted by {s_off}/{s_land} leaves the record or meets its neighbour")
        before, after = f[fi.a - 1].copy(), f[fi.b + 1].copy()
        if a > fi.a:
            out[fi.a:a] = before
        out[a:b + 1] = False
        if b < fi.b:
            out[b + 1:fi.b + 1] = after
        prev_end = b
    got = flights(out, min_air_samples)
    if len(got) != len(fl):
        raise PhaseError("shifted flags do not keep the number of flights")
    return out
