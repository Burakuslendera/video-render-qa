"""Shared schema, validation, and matching for declared intended events."""
from __future__ import annotations

from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

SCHEMA_NAME = "intended-events/1"

FLICKER_KINDS: frozenset[str] = frozenset({"flash", "pop", "glitch"})
CUT_KINDS: frozenset[str] = frozenset({"cut"})
HOLD_KINDS: frozenset[str] = frozenset({"hold"})
OFFSCREEN_KINDS: frozenset[str] = frozenset({"offscreen", "cutaway"})
ALL_KINDS: frozenset[str] = FLICKER_KINDS | CUT_KINDS | HOLD_KINDS | OFFSCREEN_KINDS

# threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; abuse cap on declared intended-event span lengths)
DEFAULT_MAX_FRAMES: dict[str, int] = {
    "flash": 15,
    "pop": 15,
    "glitch": 15,
    "cut": 3,
    "hold": 180,
    "offscreen": 180,
    "cutaway": 180,
}

DEFAULT_MAX_COVERAGE_RATIO: float = 0.25  # threshold-source: S (provisional, agent-set 2026-12-06, pending owner label; abuse cap on declared intended-event coverage)

_ASCII_UINT_RE = re.compile(r"^[0-9]+$")


class IntendedError(ValueError):
    """Raised when an intended-events declaration is malformed or abusive."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class IntendedEvent:
    """Single declared intended event over an inclusive [start, end] frame range."""

    frame_range: tuple[int, int]
    kind: str
    reason: str
    id: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.frame_range, tuple)
            or len(self.frame_range) != 2
            or not _is_strict_int(self.frame_range[0])
            or not _is_strict_int(self.frame_range[1])
        ):
            raise IntendedError("frame_range must be a 2-tuple of ints")
        start, end = self.frame_range
        if start < 0 or end < start:
            raise IntendedError(
                f"frame_range must satisfy 0 <= start <= end, got {self.frame_range!r}"
            )
        if not isinstance(self.kind, str) or self.kind not in ALL_KINDS:
            raise IntendedError(f"unsupported intended event kind: {self.kind!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise IntendedError("reason must be a non-empty string")
        if self.id is not None and not isinstance(self.id, str):
            raise IntendedError("id must be a string or None")

    @property
    def start(self) -> int:
        return self.frame_range[0]

    @property
    def end(self) -> int:
        return self.frame_range[1]

    @property
    def length(self) -> int:
        return self.frame_range[1] - self.frame_range[0] + 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame_range": [self.start, self.end],
            "kind": self.kind,
            "reason": self.reason,
        }
        if self.id is not None:
            out["id"] = self.id
        return out


def _parse_frame_range(item: dict[str, Any], idx: int) -> tuple[int, int]:
    has_snake = "frame_range" in item
    has_camel = "frameRange" in item
    if has_snake and has_camel:
        raise IntendedError(
            f"event[{idx}] must not specify both 'frame_range' and 'frameRange'"
        )
    if not has_snake and not has_camel:
        raise IntendedError(f"event[{idx}] is missing 'frame_range'")
    raw = item["frame_range"] if has_snake else item["frameRange"]
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise IntendedError(
            f"event[{idx}] frame_range must be a 2-element list of ints"
        )
    start, end = raw
    if not _is_strict_int(start) or not _is_strict_int(end):
        raise IntendedError(
            f"event[{idx}] frame_range values must be ints (bool not allowed)"
        )
    if start < 0 or end < start:
        raise IntendedError(
            f"event[{idx}] frame_range must satisfy 0 <= start <= end, got [{start}, {end}]"
        )
    return (start, end)


def load_intended(
    src: Path | str | dict[str, Any] | list[Any],
    *,
    max_frames: dict[str, int] | None = None,
) -> list[IntendedEvent]:
    """Load and validate intended events from a JSON file path, dict, or list."""
    payload: Any
    if isinstance(src, (Path, str)):
        text = Path(src).read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IntendedError(f"invalid intended-events JSON: {exc}") from exc
    else:
        payload = src

    if isinstance(payload, dict):
        if "schema" in payload and payload["schema"] != SCHEMA_NAME:
            raise IntendedError(
                f"unsupported schema {payload['schema']!r}; expected {SCHEMA_NAME!r}"
            )
        if "events" not in payload:
            raise IntendedError("intended-events object must contain an 'events' list")
        raw_events = payload["events"]
        if not isinstance(raw_events, list):
            raise IntendedError("intended-events 'events' field must be a list")
    elif isinstance(payload, list):
        raw_events = payload
    else:
        raise IntendedError(
            f"intended-events payload must be a dict or list, got {type(payload).__name__}"
        )

    limits = dict(DEFAULT_MAX_FRAMES)
    if max_frames is not None:
        for k, v in max_frames.items():
            if not _is_strict_int(v) or v < 1:
                raise IntendedError(
                    f"max_frames[{k!r}] must be a positive int, got {v!r}"
                )
            limits[k] = v

    events: list[IntendedEvent] = []
    for idx, item in enumerate(raw_events):
        if not isinstance(item, dict):
            raise IntendedError(f"event[{idx}] must be an object")
        frame_range = _parse_frame_range(item, idx)

        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in ALL_KINDS:
            raise IntendedError(f"event[{idx}] has unsupported kind {kind!r}")

        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise IntendedError(f"event[{idx}] must have a non-empty string 'reason'")

        raw_id = item.get("id")
        if raw_id is not None and not isinstance(raw_id, str):
            raise IntendedError(f"event[{idx}] 'id' must be a string or null")

        length = frame_range[1] - frame_range[0] + 1
        limit = limits.get(kind)
        if limit is not None and length > limit:
            raise IntendedError(
                f"event[{idx}] kind={kind!r} length={length} exceeds max_frames={limit}"
            )

        events.append(
            IntendedEvent(
                frame_range=frame_range,
                kind=kind,
                reason=reason,
                id=raw_id,
            )
        )
    return events


def parse_cut_frames(spec: str) -> list[IntendedEvent]:
    """Parse a comma-separated list of non-negative frame indices into cut events."""
    if not isinstance(spec, str) or not spec.strip():
        raise IntendedError("cut frame spec must be a non-empty string")
    events: list[IntendedEvent] = []
    for raw_part in spec.split(","):
        token = raw_part.strip()
        if not token or not _ASCII_UINT_RE.match(token):
            raise IntendedError(f"invalid cut frame index: {raw_part!r}")
        frame = int(token)
        events.append(
            IntendedEvent(
                frame_range=(frame, frame),
                kind="cut",
                reason="declared source cut",
            )
        )
    return events


def validate_coverage(
    events: Sequence[IntendedEvent],
    total_frames: int,
    *,
    kinds: AbstractSet[str] | None = None,
    max_ratio: float = DEFAULT_MAX_COVERAGE_RATIO,
    offset: int = 0,
) -> float:
    """Return unique covered frame ratio in [offset, offset + total_frames - 1]; raise if > max_ratio."""
    if total_frames <= 0:
        return 0.0

    intervals: list[tuple[int, int]] = []
    last_frame = offset + total_frames - 1
    for ev in events:
        if kinds is not None and ev.kind not in kinds:
            continue
        lo = max(ev.start, offset)
        hi = min(ev.end, last_frame)
        if lo <= hi:
            intervals.append((lo, hi))

    if not intervals:
        covered = 0
    else:
        intervals.sort()
        covered = 0
        cur_lo, cur_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= cur_hi + 1:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                covered += cur_hi - cur_lo + 1
                cur_lo, cur_hi = lo, hi
        covered += cur_hi - cur_lo + 1

    ratio = covered / total_frames
    if ratio > max_ratio:
        raise IntendedError(
            f"intended event coverage {covered}/{total_frames} ({ratio:.4f}) "
            f"exceeds max_ratio={max_ratio:.4f}"
        )
    return ratio


def classify_span(
    start: int,
    end: int,
    events: Sequence[IntendedEvent],
    *,
    intended_kinds: AbstractSet[str] = FLICKER_KINDS,
    cut_kinds: AbstractSet[str] = CUT_KINDS,
) -> tuple[str, IntendedEvent | None]:
    """Classify [start, end] as 'intended', 'source_cut', or 'defect' by full containment."""
    for ev in events:
        if ev.kind in intended_kinds and ev.start <= start and end <= ev.end:
            return ("intended", ev)
    for ev in events:
        if ev.kind in cut_kinds and ev.start <= start and end <= ev.end:
            return ("source_cut", ev)
    return ("defect", None)


def covered_mask(
    n: int,
    events: Sequence[IntendedEvent],
    *,
    kinds: AbstractSet[str],
    offset: int = 0,
) -> list[bool]:
    """Return a length-n boolean mask where index i is True if offset + i is covered."""
    if n <= 0:
        return []
    mask = [False] * n
    for ev in events:
        if ev.kind not in kinds:
            continue
        lo = max(0, ev.start - offset)
        hi = min(n - 1, ev.end - offset)
        for i in range(lo, hi + 1):
            mask[i] = True
    return mask
