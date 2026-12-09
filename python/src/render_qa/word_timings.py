"""Shared loader and speech-interval helpers for narration word timings.

Schema ``word-timings/1``::

    {"schema": "word-timings/1",
     "words": [{"start_s": 0.42, "end_s": 0.81, "word": "hello"}, ...]}

A bare list of word objects is accepted as well. Times are seconds from the start of the video (the narration track
is assumed to start with the picture). Overlapping words are allowed; they are merged when speech intervals are built.

Public API (reused by other tools, keep it stable):

  load_word_timings(src)            file path, dict or list -> list[WordTiming] sorted by start
  speech_intervals(words, pad_s)    merged, padded [start, end] intervals in seconds (validates the words)
  overlap_mask(starts, ends, ivs)   per-span bool: does [start, end) overlap any interval (positive overlap)
  speech_mask(n, fps, ivs)          per-frame/step bool (index i covers [i/fps, (i+1)/fps))

Overlap is strict: a span that only touches an interval at a single instant does not overlap it.
Word text is validated as a string but never copied into tool output.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .pathscrub import scrub_text

SCHEMA_NAME = "word-timings/1"


class WordTimingsError(ValueError):
    """Raised when a word-timings file or object is malformed."""


@dataclass(frozen=True)
class WordTiming:
    start_s: float
    end_s: float
    word: str


def _is_number(v: Any) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # an int too large for a float
        return False


def _parse_word(idx: int, item: Any) -> WordTiming:
    if not isinstance(item, dict):
        raise WordTimingsError(f"word[{idx}] must be an object")
    for key in ("start_s", "end_s"):
        if not _is_number(item.get(key)):
            raise WordTimingsError(f"word[{idx}] '{key}' must be a finite number")
    start, end = float(item["start_s"]), float(item["end_s"])
    if start < 0 or end < 0:
        raise WordTimingsError(f"word[{idx}] times must be non-negative")
    if start > end:
        raise WordTimingsError(f"word[{idx}] start_s must not exceed end_s")
    if not isinstance(item.get("word"), str):
        raise WordTimingsError(f"word[{idx}] 'word' must be a string")
    return WordTiming(start, end, item["word"])


def _check_word(idx: int, w: Any) -> None:
    """Validate a ready-made WordTiming object the way a parsed JSON word is validated."""
    if not isinstance(w, WordTiming):
        raise WordTimingsError(f"word[{idx}] must be a WordTiming")
    _parse_word(idx, {"start_s": w.start_s, "end_s": w.end_s, "word": w.word})


def load_word_timings(src: Path | str | dict | list) -> list[WordTiming]:
    """Load and validate word timings from a JSON file path, a dict or a list; sorted by start time."""
    payload: Any
    if isinstance(src, (Path, str)):
        try:
            payload = json.loads(Path(src).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise WordTimingsError(f"invalid word-timings JSON: {type(exc).__name__}") from exc
    else:
        payload = src
    if isinstance(payload, dict):
        if "schema" in payload and payload["schema"] != SCHEMA_NAME:
            shown = scrub_text(repr(str(payload["schema"])[:40]))
            raise WordTimingsError(f"unsupported schema {shown}; expected {SCHEMA_NAME!r}")
        if "words" not in payload:
            raise WordTimingsError("word-timings object must contain a 'words' list")
        raw = payload["words"]
        if not isinstance(raw, list):
            raise WordTimingsError("word-timings 'words' field must be a list")
    elif isinstance(payload, list):
        raw = payload
    else:
        raise WordTimingsError(f"word-timings payload must be an object or a list, got {type(payload).__name__}")
    words = [_parse_word(i, item) for i, item in enumerate(raw)]
    words.sort(key=lambda w: (w.start_s, w.end_s))
    return words


def speech_intervals(words: Sequence[WordTiming], pad_s: float = 0.0) -> list[tuple[float, float]]:
    """Each word widened by ``pad_s`` on both sides (start clipped at 0), then overlapping or touching intervals merged."""
    if not _is_number(pad_s) or pad_s < 0:
        raise WordTimingsError("pad_s must be a finite non-negative number")
    for i, w in enumerate(words):
        _check_word(i, w)
    spans = sorted((max(0.0, w.start_s - pad_s), w.end_s + pad_s) for w in words)
    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def overlap_mask(starts: Sequence[float], ends: Sequence[float],
                 intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    """For each span [start, end): True when it overlaps any merged, sorted interval by a positive amount."""
    st = np.asarray(starts, float)
    en = np.asarray(ends, float)
    out = np.zeros(len(st), dtype=bool)
    if len(st) == 0 or not intervals:
        return out
    i_starts = np.asarray([s for s, _ in intervals], float)
    i_ends = np.asarray([e for _, e in intervals], float)
    # last interval that begins before the span ends; ends are increasing for merged intervals
    idx = np.searchsorted(i_starts, en, side="left") - 1
    ok = idx >= 0
    out[ok] = i_ends[idx[ok]] > st[ok]
    return out


def speech_mask(n: int, fps: float, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    """Per-frame (or per-step) bool of length ``n``: index i covers [i/fps, (i+1)/fps)."""
    if n < 0 or not _is_number(fps) or fps <= 0:
        raise WordTimingsError("n must be non-negative and fps positive")
    idx = np.arange(n, dtype=float)
    return overlap_mask(idx / fps, (idx + 1) / fps, intervals)
