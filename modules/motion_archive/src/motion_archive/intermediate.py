"""The intermediate file of ``export``: a resampled motion as a ``physanim-clip`` **rev 1** ``.npz`` + ``.json``.

Rev 1 is the only revision the Blender importer path reads today (rev 2 is the Rust plugin's own format and has its
own reader, package D5). The file is written to a temporary name in the same folder and renamed, so a crash never
leaves a half-written clip. Nothing here needs MuJoCo: the layout of ``qpos`` comes from the rig description
(``joints[].qposadr``).
"""
from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import UsageError
from .store import replace_with_retry
from .timebase import Fps, ResampledClip

FORMAT = "physanim-clip"
REVISION = 1
_LEFT = re.compile(r"(^|[^a-z])(l|left)([^a-z]|$)")
_RIGHT = re.compile(r"(^|[^a-z])(r|right)([^a-z]|$)")


def hinges_of(rig: Mapping[str, Any]) -> list[dict]:
    """The hinge joints of a rig description, in MuJoCo order: ``[{name, qposadr}]``."""
    out = [{"name": j["name"], "qposadr": int(j["qposadr"])} for j in rig["joints"] if j.get("type") == "hinge"]
    return sorted(out, key=lambda h: h["qposadr"])


def foot_flags(contact_flags: np.ndarray | None, names: Sequence[str] | None, n: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Left and right foot flags per frame from the contact columns whose name says left or right.
    Returns ``(left, right, named)``; ``named`` is False when no column could be assigned (the flags are all
    False then, and the caller says so)."""
    left = np.zeros(n, bool)
    right = np.zeros(n, bool)
    if contact_flags is None or names is None:
        return left, right, False
    named = False
    for k, nm in enumerate(names):
        nm = str(nm).lower()
        col = np.asarray(contact_flags)[:, k].astype(bool)
        if _LEFT.search(nm) and not _RIGHT.search(nm):
            left |= col
            named = True
        elif _RIGHT.search(nm) and not _LEFT.search(nm):
            right |= col
            named = True
    return left, right, named


def events_to_markers(events: Sequence[Mapping[str, Any]], tick_start: int, fps: Fps, n: int) -> tuple[list[dict], int]:
    """``events/1`` rows -> ``[{frame, name}]`` on the frame grid (nearest frame, exact integer arithmetic).
    Returns ``(markers, dropped)``; an event outside the clip is counted in ``dropped``, never silently lost."""
    marks, dropped = [], 0
    for e in events:
        dt = int(e["t_tick"]) - int(tick_start)
        num2 = 2 * dt * fps.num + 600 * fps.den
        frame = num2 // (2 * 600 * fps.den)
        if 0 <= frame < n and dt >= 0:
            marks.append({"frame": int(frame), "name": str(e["kind"])})
        else:
            dropped += 1
    marks.sort(key=lambda m: (m["frame"], m["name"]))
    return marks, dropped


def build_arrays(rs: ResampledClip, rig: Mapping[str, Any], *, flags: tuple[np.ndarray, np.ndarray],
                 site: str | None = None) -> dict[str, np.ndarray]:
    hinges = hinges_of(rig)
    nq = int(rig["nq"])
    q = np.asarray(rs.qpos, np.float64)
    if q.ndim != 2 or q.shape[1] != nq:
        raise UsageError("the rig description and the clip disagree on the number of coordinates")
    n = q.shape[0]
    fps = rs.fps.num / rs.fps.den
    arrays: dict[str, np.ndarray] = {
        "fps": np.array(fps, np.float64),
        "t": np.arange(n, dtype=np.float64) / fps,
        "root_pos": q[:, 0:3].copy(),
        "root_quat": q[:, 3:7].copy(),
        "contact_frame": np.array(-1, np.int64),
        "site_pos": np.full(3, np.nan),
        "foot_contact_left": np.asarray(flags[0], bool),
        "foot_contact_right": np.asarray(flags[1], bool),
        "qpos": q.copy(),
        "joint_names": np.array([h["name"] for h in hinges]),
    }
    for h in hinges:
        arrays["q_" + h["name"]] = q[:, h["qposadr"]].copy()
    return arrays


def write(path: Path | str, arrays: Mapping[str, np.ndarray], *, name: str, site: str | None,
          markers: Sequence[Mapping[str, Any]], meta: Mapping[str, Any] | None = None) -> tuple[Path, Path]:
    """Write ``<name>.npz`` and ``<name>.json`` (rev 1) atomically."""
    p = Path(path)
    n = len(arrays["t"])
    fps = float(arrays["fps"])
    side = {"format": FORMAT, "rev": REVISION, "name": name, "fps": fps, "frames": n, "duration_s": (n - 1) / fps,
            "contact_frame": -1, "site": site or "", "markers": [dict(m) for m in markers],
            "joints": sorted(k[2:] for k in arrays if k.startswith("q_"))}
    if meta:
        side["meta"] = dict(meta)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{secrets.token_hex(4)}.partial"
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **{k: arrays[k] for k in sorted(arrays)})
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    js = p.with_suffix(".json")
    js.write_text(json.dumps(side, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    return p, js
