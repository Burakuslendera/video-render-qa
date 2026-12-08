"""Clip format (rev 1): read, write, validate, and convert to and from MuJoCo qpos tables.

A clip is a pair of files with the same base name:

* ``<name>.npz``: the arrays below (NumPy ``savez``),
* ``<name>.json``: metadata (optional when reading; written by :func:`save_clip`).

Required arrays (N = number of frames):

========================  ==============  ====================================================
key                       shape / dtype   meaning
========================  ==============  ====================================================
``fps``                   () float64      frames per second
``t``                     (N,) float64    time of each frame in seconds, ``t[i] = t[0] + i / fps``
``root_pos``              (N, 3) float64  root body position (free joint qpos[0:3]), metres
``root_quat``             (N, 4) float64  root body orientation, unit quaternion, w x y z
``q_<joint>``             (N,) float64    one array per hinge joint, radians
``contact_frame``         () int64        frame of the clip's key contact, ``-1`` for none
``site_pos``              (3,) float64    contact site position at ``contact_frame``, root-local; NaN if no
                                          contact frame or no site
``foot_contact_left``     (N,) bool       left foot is meant to be on the ground
``foot_contact_right``    (N,) bool       right foot is meant to be on the ground
========================  ==============  ====================================================

Optional arrays: ``qpos`` (N, nq) in MuJoCo order, ``site_world`` (N, 3) contact site position in the
clip frame, ``joint_names`` (J,) str. The contact site is a MuJoCo site chosen by the producer (for example
a hand or tool tip); its name is stored in the metadata as ``site``. See ``docs/CLIP_FORMAT.md``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FORMAT = "physanim-clip"
REVISION = 1

REQUIRED = ("fps", "t", "root_pos", "root_quat", "contact_frame", "site_pos",
            "foot_contact_left", "foot_contact_right")
OPTIONAL = ("qpos", "site_world", "joint_names")
JOINT_PREFIX = "q_"


class ClipError(ValueError):
    """The clip does not follow the format."""


def joint_keys(clip) -> list[str]:
    """Joint names with a ``q_<joint>`` array, in sorted order."""
    return sorted(k[len(JOINT_PREFIX):] for k in clip if k.startswith(JOINT_PREFIX))


def validate(clip, *, quat_tol: float = 1e-3, time_tol: float = 1e-6) -> list[str]:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; clip validation bounds for unit-quaternion norm and time-step regularity)
    """Return a list of problems (empty when the clip is valid). Never raises for bad content."""
    problems = []
    for k in REQUIRED:
        if k not in clip:
            problems.append(f"missing array '{k}'")
    if problems:
        return problems
    fps = float(np.asarray(clip["fps"]))
    t = np.asarray(clip["t"], float)
    n = len(t)
    if not np.isfinite(fps) or fps <= 0:
        problems.append("fps must be a positive number")
    if t.ndim != 1 or n < 2:
        problems.append("t must be 1-D with at least 2 frames")
        return problems
    if fps > 0 and np.abs(np.diff(t) - 1.0 / fps).max() > time_tol:
        problems.append("t is not uniformly spaced at 1/fps")
    shapes = {"root_pos": (n, 3), "root_quat": (n, 4), "foot_contact_left": (n,), "foot_contact_right": (n,),
              "site_pos": (3,)}
    for k, s in shapes.items():
        if np.asarray(clip[k]).shape != s:
            problems.append(f"{k} has shape {np.asarray(clip[k]).shape}, expected {s}")
    for k in joint_keys(clip):
        a = np.asarray(clip[JOINT_PREFIX + k])
        if a.shape != (n,):
            problems.append(f"{JOINT_PREFIX}{k} has shape {a.shape}, expected {(n,)}")
        elif not np.isfinite(a).all():
            problems.append(f"{JOINT_PREFIX}{k} has non-finite values")
    if not joint_keys(clip):
        problems.append("no q_<joint> arrays")
    if np.asarray(clip["root_quat"]).shape == (n, 4):
        qn = np.linalg.norm(np.asarray(clip["root_quat"], float), axis=1)
        if not np.isfinite(qn).all() or np.abs(qn - 1).max() > quat_tol:
            problems.append("root_quat is not a unit quaternion in every frame")
    if np.asarray(clip["root_pos"]).shape == (n, 3) and not np.isfinite(np.asarray(clip["root_pos"], float)).all():
        problems.append("root_pos has non-finite values")
    cf = int(np.asarray(clip["contact_frame"]))
    if cf < -1 or cf >= n:
        problems.append(f"contact_frame {cf} is outside [-1, {n - 1}]")
    fsp = np.asarray(clip["site_pos"], float)
    if fsp.shape == (3,) and not (np.isfinite(fsp).all() or np.isnan(fsp).all()):
        problems.append("site_pos must be all finite or all NaN (no site)")
    for k in ("foot_contact_left", "foot_contact_right"):
        if np.asarray(clip[k]).dtype != bool:
            problems.append(f"{k} must be bool")
    if "qpos" in clip and np.asarray(clip["qpos"]).shape[:1] != (n,):
        problems.append("qpos must have one row per frame")
    if "site_world" in clip and np.asarray(clip["site_world"]).shape != (n, 3):
        problems.append(f"site_world must have shape {(n, 3)}")
    return problems


def check(clip) -> None:
    """Raise :class:`ClipError` listing every problem."""
    p = validate(clip)
    if p:
        raise ClipError("; ".join(p))


def sidecar_path(npz_path) -> Path:
    return Path(os.path.splitext(str(npz_path))[0] + ".json")


def load_clip(path) -> dict:
    """Load ``<name>.npz`` (and ``<name>.json`` when present, as ``clip["_meta"]``)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    js = sidecar_path(path)
    clip["_meta"] = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    clip["_path"] = str(path)
    return clip


def arrays_of(clip) -> dict:
    return {k: v for k, v in clip.items() if not k.startswith("_")}


def save_clip(path, clip, meta: dict | None = None, *, validate_first: bool = True) -> tuple[Path, Path]:
    """Write ``<name>.npz`` (sorted keys) and ``<name>.json``. Returns both paths."""
    arrays = arrays_of(clip)
    if validate_first:
        check(arrays)
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **dict(sorted(arrays.items())))
    n = len(arrays["t"])
    fps = float(arrays["fps"])
    info = {"format": FORMAT, "rev": REVISION, "name": path.stem, "fps": fps, "frames": n,
            "duration_s": (n - 1) / fps, "contact_frame": int(arrays["contact_frame"]),
            "joints": joint_keys(arrays)}
    info.update(meta or clip.get("_meta", {}) or {})
    js = sidecar_path(path)
    js.write_text(json.dumps(info, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8",
                  newline="\n")
    return path, js


def continuous_quats(quat) -> np.ndarray:
    """Flip signs so consecutive quaternions are on the same hemisphere (q and -q are the same rotation)."""
    q = np.array(quat, float, copy=True)
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def root_local(root_pos, root_quat_wxyz, p_world) -> np.ndarray:
    """Express a world point in the root frame."""
    return quat_to_mat(root_quat_wxyz).T @ (np.asarray(p_world, float) - np.asarray(root_pos, float))


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_clip(fps: float, root_pos, root_quat, joints: dict, *, foot_contact_left=None, foot_contact_right=None,
              contact_frame: int = -1, site_pos=None, **extra) -> dict:
    """Assemble a clip dict from plain arrays (no MuJoCo needed)."""
    root_pos = np.asarray(root_pos, float)
    n = len(root_pos)
    clip = {"fps": np.float64(fps), "t": np.arange(n) / float(fps), "root_pos": root_pos,
            "root_quat": np.asarray(root_quat, float), "contact_frame": np.int64(contact_frame),
            "site_pos": np.full(3, np.nan) if site_pos is None else np.asarray(site_pos, float),
            "foot_contact_left": np.zeros(n, bool) if foot_contact_left is None else np.asarray(foot_contact_left, bool),
            "foot_contact_right": np.zeros(n, bool) if foot_contact_right is None else np.asarray(foot_contact_right, bool)}
    for name, v in joints.items():
        clip[JOINT_PREFIX + name] = np.asarray(v, float)
    clip.update(extra)
    return clip
