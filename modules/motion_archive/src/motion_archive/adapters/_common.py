"""Helpers shared by the built-in adapters."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from . import AdapterError

ALIAS_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def find_model(npz: Path) -> Path:
    """``<stem>.model.xml`` beside the file, else ``model.xml`` in the same folder."""
    for cand in (npz.with_name(npz.stem + ".model.xml"), npz.with_name("model.xml")):
        if cand.is_file():
            return cand
    raise AdapterError("no model file next to the record (<stem>.model.xml or model.xml)")


def alias_of(stem: str) -> str:
    s = stem.lower().replace(" ", "-")
    return s if ALIAS_RE.fullmatch(s) else ""


def ticks_of(t_seconds: np.ndarray, rate: int = 600) -> np.ndarray:
    """Exact 600 Hz ticks of a time axis; an off-grid axis is an adapter error (it would be resampled data)."""
    x = np.asarray(t_seconds, dtype=np.float64) * rate
    r = np.rint(x)
    if not np.all(np.abs(x - r) <= 1e-6):
        raise AdapterError("the time axis is not on the 600 Hz grid (frame rate does not divide 600)")
    return r.astype(np.int64)


def qvel_from_keys(qpos: np.ndarray, t: np.ndarray) -> np.ndarray:
    """MuJoCo-layout qvel from sampled qpos by central differences on the sample grid: root linear velocity in the
    world frame, root angular velocity in the body frame, hinge rates. This is a numerical derivative of keys,
    not a producer's analytic value; adapters record that fact in L0."""
    n, nq = qpos.shape
    d = np.gradient(qpos, t, axis=0, edge_order=1) if n >= 2 else np.zeros_like(qpos)
    out = np.zeros((n, nq - 1))
    out[:, 0:3] = d[:, 0:3]
    q = qpos[:, 3:7]
    dq = d[:, 3:7]
    w, x, y, z = q.T
    dw, dx, dy, dz = dq.T
    # omega_body = 2 * vec(conj(q) * dq)
    out[:, 3] = 2 * (w * dx - x * dw - y * dz + z * dy)
    out[:, 4] = 2 * (w * dy + x * dz - y * dw - z * dx)
    out[:, 5] = 2 * (w * dz - x * dy + y * dx - z * dw)
    out[:, 6:] = d[:, 7:]
    return out


def sha8(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:8]
