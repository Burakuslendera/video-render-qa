"""``reuse/1`` metadata, pose/loop/contact extraction, and generic descriptors.

All quaternions follow the MuJoCo / ``mjbx-core`` convention ``[w, x, y, z]``
(scalar first) in ``float64``. Root linear velocity ``qvel[0:3]`` is in world
frame; root angular velocity ``qvel[3:6]`` is in root body frame and is rotated
to world frame before projecting into yaw-local frame.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import UsageError
from .ids import HEX64_RE, canonical_json, find_floats, sha256_bytes

SCHEMA = "reuse/1"
RATE_HZ = 600
READY_POSES = ("stand_ready", "split_step", "wide_stance", "crouch", "recovery", "airborne")
DEFAULT_FPS = {"num": 30000, "den": 1001}
DEFAULT_LOOP_POS_TOL_M = 0.05
DEFAULT_LOOP_ROT_TOL_RAD = 0.1
DEFAULT_LOOP_HINGE_TOL_RAD = 0.1

_READY_POSE_SET = frozenset(READY_POSES)
_TOP_KEYS = frozenset({
    "schema",
    "in_tick",
    "out_tick",
    "poses",
    "contacts",
    "ready_poses",
    "loop",
    "default_fps",
    "descriptors",
    "mm_features",
})
_POSE_KEYS = frozenset({
    "tick",
    "root_height_m",
    "root_yaw_rad",
    "root_vel_local",
    "root_angvel_local",
    "pose_key",
})
_LOOP_KEYS = frozenset({"loopable", "pos_err_m", "rot_err_rad"})
_FPS_KEYS = frozenset({"num", "den"})
_READY_ENTRY_KEYS = frozenset({"label", "tick"})


# ---------------------------------------------------------------- helpers


def _clean_float(value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise UsageError("non-finite floating-point value")
    return 0.0 if f == 0.0 else f


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_py_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """True for a decimal stored as a ``repr`` string (hashed JSON carries no floats)."""
    if not isinstance(value, str):
        return False
    try:
        f = float(value)
    except ValueError:
        return False
    return math.isfinite(f) and value == repr(f) and value != "-0.0"


def _dec(value: Any) -> str:
    """Decimal value as the ``repr`` string that enters hashed JSON (contract 4.2)."""
    return repr(_clean_float(float(value)))


def _require_int(value: Any, name: str) -> int:
    if not _is_int(value):
        raise UsageError(f"{name}: must be an integer")
    return int(value)


def _require_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise UsageError(f"{name}: must be a finite non-negative number")
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise UsageError(f"{name}: must be a finite non-negative number")
    return f


def _as_numeric_array(arr: Any, name: str, *, allow_int: bool = True) -> np.ndarray:
    a = np.asarray(arr)
    allowed = ("i", "u", "f") if allow_int else ("f",)
    if a.dtype.kind not in allowed:
        raise UsageError(f"{name}: must be a numeric array")
    return a.astype(np.float64, copy=False)


def _unit_quat(q: Any, name: str = "quaternion") -> np.ndarray:
    arr = _as_numeric_array(q, name)
    if arr.shape != (4,):
        raise UsageError(f"{name}: must have shape (4,)")
    if not np.all(np.isfinite(arr)):
        raise UsageError(f"{name}: must be finite")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise UsageError(f"{name}: must have non-zero norm")
    return arr / norm


def _as_vec3(v: Any, name: str = "vector") -> np.ndarray:
    arr = _as_numeric_array(v, name)
    if arr.shape != (3,):
        raise UsageError(f"{name}: must have shape (3,)")
    if not np.all(np.isfinite(arr)):
        raise UsageError(f"{name}: must be finite")
    return arr


def _validate_t_tick(t_tick: Any, *, min_len: int = 1) -> np.ndarray:
    t = np.asarray(t_tick)
    if t.ndim != 1 or t.dtype.kind not in ("i", "u") or t.shape[0] < min_len:
        raise UsageError(f"t_tick: must be a 1-D integer array with at least {min_len} sample(s)")
    if t.shape[0] > 1 and not np.all(np.diff(t) > 0):
        raise UsageError("t_tick: must be strictly increasing")
    return t


def _resolve_index(idx: Any, length: int, name: str = "idx") -> int:
    i = _require_int(idx, name)
    if i < -length or i >= length:
        raise UsageError(f"{name}: index out of range")
    return i + length if i < 0 else i


# ---------------------------------------------------------------- math helpers


def quat_yaw(q: np.ndarray) -> float:
    """ZYX yaw angle in ``(-pi, pi]`` for a unit quaternion ``[w, x, y, z]``."""
    u = _unit_quat(q)
    w, x, y, z = float(u[0]), float(u[1]), float(u[2]), float(u[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    if siny == 0.0:
        siny = 0.0
    yaw = math.atan2(siny, cosy)
    if yaw == -math.pi:
        yaw = math.pi
    return _clean_float(yaw)


def quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Geodesic rotation angle in ``[0, pi]`` between two quaternions, ignoring sign."""
    a = _unit_quat(q0, "q0")
    b = _unit_quat(q1, "q1")
    if float(np.dot(a, b)) < 0.0:
        b = -b
    d_norm = float(np.linalg.norm(a - b))
    s_norm = float(np.linalg.norm(a + b))
    angle = 4.0 * math.atan2(d_norm, s_norm)
    if angle > math.pi:
        angle = math.pi
    return _clean_float(angle)


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector ``v`` from root-body frame to world frame by unit quaternion ``[w, x, y, z]``."""
    u = _unit_quat(q)
    vec = _as_vec3(v)
    w = float(u[0])
    qv = u[1:4]
    t = 2.0 * np.cross(qv, vec)
    out = vec + w * t + np.cross(qv, t)
    return np.asarray(out, dtype=np.float64) + 0.0


def rotate_z_inv(vec3: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate world 3-vector by ``-yaw`` around +Z into the yaw-local frame."""
    vec = _as_vec3(vec3, "vec3")
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float, np.integer, np.floating)):
        raise UsageError("yaw: must be a repr decimal string")
    y = float(yaw)
    if not math.isfinite(y):
        raise UsageError("yaw: must be finite")
    c = math.cos(y)
    s = math.sin(y)
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    out = np.array([c * vx + s * vy, -s * vx + c * vy, vz], dtype=np.float64)
    return out + 0.0


def pose_key(hinges: np.ndarray) -> str:
    """Deterministic 64-hex hash of hinge angles quantized to integer milliradians."""
    arr = _as_numeric_array(hinges, "hinges")
    if arr.ndim != 1:
        raise UsageError("hinges: must be a 1-D array")
    if not np.all(np.isfinite(arr)):
        raise UsageError("hinges: must be finite")
    quantized = [
        int(math.floor(float(x) * 1000.0 + 0.5))
        if x >= 0.0
        else -int(math.floor(-float(x) * 1000.0 + 0.5))
        for x in arr
    ]
    return sha256_bytes(canonical_json(quantized))


# ---------------------------------------------------------------- extraction


def extract_contacts(
    t_tick: np.ndarray,
    contact_flags: np.ndarray | None,
    contact_names: np.ndarray | None,
) -> dict[str, list[list[int]]]:
    """Extract half-open ``[start, end)`` 600 Hz tick intervals for each contact channel."""
    t = _validate_t_tick(t_tick, min_len=1)
    if (contact_flags is None) != (contact_names is None):
        raise UsageError("contact_flags and contact_names must come together")
    if contact_flags is None:
        return {}

    cf = np.asarray(contact_flags)
    if cf.dtype != np.bool_ or cf.ndim != 2 or cf.shape[0] != t.shape[0]:
        raise UsageError("contact_flags: must be a 2-D bool array matching t_tick length")

    cn = np.asarray(contact_names)
    if cn.ndim != 1 or cn.shape[0] != cf.shape[1]:
        raise UsageError("contact_names: must be a 1-D string array matching contact_flags width")
    if cn.dtype.kind == "U":
        names = [str(x) for x in cn]
    elif cn.dtype.kind == "O" and all(isinstance(x, str) for x in cn.tolist()):
        names = list(cn.tolist())
    else:
        raise UsageError("contact_names: must contain strings")
    if any(not name for name in names) or len(set(names)) != len(names):
        raise UsageError("contact_names: must be unique non-empty strings")

    result: dict[str, list[list[int]]] = {}
    for j, name in enumerate(names):
        true_idx = np.flatnonzero(cf[:, j])
        if true_idx.size == 0:
            result[name] = []
            continue
        ticks = t[true_idx]
        breaks = np.flatnonzero(np.diff(ticks) != 1)
        starts = np.empty(breaks.size + 1, dtype=np.intp)
        ends = np.empty(breaks.size + 1, dtype=np.intp)
        starts[0] = 0
        starts[1:] = breaks + 1
        ends[:-1] = breaks
        ends[-1] = ticks.size - 1
        result[name] = [[int(ticks[s]), int(ticks[e]) + 1] for s, e in zip(starts, ends)]
    return result


def compute_pose(
    t_tick: np.ndarray,
    qpos: np.ndarray,
    qvel: np.ndarray,
    idx: int,
) -> dict[str, Any]:
    """Compute a ``reuse/1`` boundary pose dict at sample index ``idx``."""
    t = _validate_t_tick(t_tick, min_len=1)
    q_arr = _as_numeric_array(qpos, "qpos", allow_int=False)
    v_arr = _as_numeric_array(qvel, "qvel", allow_int=False)
    n = t.shape[0]
    if q_arr.ndim != 2 or q_arr.shape[0] != n or q_arr.shape[1] < 7:
        raise UsageError("qpos: must be a 2-D float array (n, nq) with nq >= 7")
    if v_arr.ndim != 2 or v_arr.shape[0] != n or v_arr.shape[1] != q_arr.shape[1] - 1:
        raise UsageError("qvel: must be a 2-D float array (n, nq - 1)")

    i = _resolve_index(idx, n, "idx")
    q = np.asarray(q_arr[i], dtype=np.float64)
    v = np.asarray(v_arr[i], dtype=np.float64)
    if not np.all(np.isfinite(q)):
        raise UsageError("qpos: sample must be finite")
    if not np.all(np.isfinite(v)):
        raise UsageError("qvel: sample must be finite")

    quat = q[3:7]
    yaw = quat_yaw(quat)
    vel_local = rotate_z_inv(v[0:3], yaw)
    angvel_world = quat_rotate_vec(quat, v[3:6])
    angvel_local = rotate_z_inv(angvel_world, yaw)
    return {
        "tick": int(t[i]),
        "root_height_m": _clean_float(float(q[2])),
        "root_yaw_rad": _clean_float(yaw),
        "root_vel_local": [_clean_float(float(x)) for x in vel_local],
        "root_angvel_local": [_clean_float(float(x)) for x in angvel_local],
        "pose_key": pose_key(q[7:]),
    }


def compute_loop(
    qpos: np.ndarray,
    i0: int,
    i1: int,
    *,
    pos_tol_m: float = DEFAULT_LOOP_POS_TOL_M,
    rot_tol_rad: float = DEFAULT_LOOP_ROT_TOL_RAD,
    hinge_tol_rad: float = DEFAULT_LOOP_HINGE_TOL_RAD,
) -> dict[str, Any]:
    """Evaluate loopability between sample indices ``i0`` and ``i1``."""
    q_arr = _as_numeric_array(qpos, "qpos", allow_int=False)
    if q_arr.ndim != 2 or q_arr.shape[0] < 1 or q_arr.shape[1] < 7:
        raise UsageError("qpos: must be a 2-D float array (n, nq) with n >= 1 and nq >= 7")
    p_tol = _require_nonneg_float(pos_tol_m, "pos_tol_m")
    r_tol = _require_nonneg_float(rot_tol_rad, "rot_tol_rad")
    h_tol = _require_nonneg_float(hinge_tol_rad, "hinge_tol_rad")

    n = q_arr.shape[0]
    a = _resolve_index(i0, n, "i0")
    b = _resolve_index(i1, n, "i1")
    q0 = np.asarray(q_arr[a], dtype=np.float64)
    q1 = np.asarray(q_arr[b], dtype=np.float64)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        raise UsageError("qpos: samples must be finite")

    pos_err_m = _clean_float(float(np.linalg.norm(q1[0:3] - q0[0:3])))
    rot_err_rad = _clean_float(quat_angle(q0[3:7], q1[3:7]))
    hinge_err = float(np.max(np.abs(q1[7:] - q0[7:]))) if q_arr.shape[1] > 7 else 0.0
    loopable = bool(pos_err_m <= p_tol and rot_err_rad <= r_tol and hinge_err <= h_tol)
    return {
        "loopable": loopable,
        "pos_err_m": pos_err_m,
        "rot_err_rad": rot_err_rad,
    }


# ---------------------------------------------------------------- L1 slicing & descriptors


def _slice_l1(
    l1: Any,
    *,
    in_tick: int | None = None,
    out_tick: int | None = None,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if isinstance(l1, Mapping):
        arrays = l1
    elif hasattr(l1, "arrays") and isinstance(l1.arrays, Mapping):
        arrays = l1.arrays
    else:
        raise UsageError("l1: must be an L1Info object or an arrays mapping")

    for req in ("t_tick", "qpos", "qvel"):
        if req not in arrays:
            raise UsageError(f"l1.{req}: required array is missing")

    t = _validate_t_tick(arrays["t_tick"], min_len=2)
    n = t.shape[0]
    q = _as_numeric_array(arrays["qpos"], "qpos", allow_int=False)
    v = _as_numeric_array(arrays["qvel"], "qvel", allow_int=False)
    if q.ndim != 2 or q.shape[0] != n or q.shape[1] < 7:
        raise UsageError("qpos: must be a 2-D float array (n, nq) with nq >= 7")
    if v.ndim != 2 or v.shape[0] != n or v.shape[1] != q.shape[1] - 1:
        raise UsageError("qvel: must be a 2-D float array (n, nq - 1)")
    if not np.all(np.isfinite(q)):
        raise UsageError("qpos: must be finite")
    if not np.all(np.isfinite(v)):
        raise UsageError("qvel: must be finite")

    cf = arrays.get("contact_flags")
    cn = arrays.get("contact_names")
    if (cf is None) != (cn is None):
        raise UsageError("contact_flags and contact_names must come together")

    t_first = int(t[0])
    t_end = int(t[-1]) + 1
    in_t = t_first if in_tick is None else _require_int(in_tick, "in_tick")
    out_t = t_end if out_tick is None else _require_int(out_tick, "out_tick")
    if in_t >= out_t:
        raise UsageError("in_tick must be less than out_tick")
    if in_t < t_first or out_t > t_end:
        raise UsageError("in_tick/out_tick out of clip tick range")

    lo = int(np.searchsorted(t, in_t, side="left"))
    hi = int(np.searchsorted(t, out_t, side="left"))
    if hi - lo < 2:
        raise UsageError("slice must contain at least 2 samples")

    t_sub = t[lo:hi]
    q_sub = q[lo:hi]
    v_sub = v[lo:hi]
    cf_sub: np.ndarray | None = None
    cn_arr: np.ndarray | None = None
    if cf is not None:
        cf_full = np.asarray(cf)
        if cf_full.ndim != 2 or cf_full.shape[0] != n:
            raise UsageError("contact_flags: must be a 2-D bool array matching t_tick length")
        cf_sub = cf_full[lo:hi]
        cn_arr = np.asarray(cn)
    return in_t, out_t, t_sub, q_sub, v_sub, cf_sub, cn_arr


def _descriptors_from_slice(
    t_sub: np.ndarray,
    q_sub: np.ndarray,
    v_sub: np.ndarray,
    contacts: Mapping[str, list[list[int]]],
    end_pose: Mapping[str, Any],
) -> dict[str, float]:
    end_vel = end_pose["root_vel_local"]
    raw = {
        "duration_s": float(int(t_sub[-1]) - int(t_sub[0])) / RATE_HZ,
        "root_displacement_m": float(np.linalg.norm(q_sub[-1, 0:3] - q_sub[0, 0:3])),
        "peak_root_height_m": float(np.max(q_sub[:, 2])),
        "peak_root_speed_mps": float(np.max(np.linalg.norm(v_sub[:, 0:3], axis=1))),
        "contact_count": float(sum(len(iv) for iv in contacts.values())),
        "end_root_height_m": float(q_sub[-1, 2]),
        "end_local_vx_mps": float(end_vel[0]),
        "end_local_vy_mps": float(end_vel[1]),
        "end_local_vz_mps": float(end_vel[2]),
        "end_hinge_norm_rad": float(np.linalg.norm(q_sub[-1, 7:])) if q_sub.shape[1] > 7 else 0.0,
    }
    return {k: _clean_float(val) for k, val in raw.items()}


def compute_descriptors_numeric(
    l1: Any,
    *,
    in_tick: int | None = None,
    out_tick: int | None = None,
) -> dict[str, float]:
    """Compute generic numeric motion descriptors over ``[in_tick, out_tick)``."""
    _, _, t_sub, q_sub, v_sub, cf_sub, cn = _slice_l1(l1, in_tick=in_tick, out_tick=out_tick)
    contacts = extract_contacts(t_sub, cf_sub, cn)
    end_pose = compute_pose(t_sub, q_sub, v_sub, len(t_sub) - 1)
    return _descriptors_from_slice(t_sub, q_sub, v_sub, contacts, end_pose)


def compute_descriptors(
    l1: Any,
    *,
    in_tick: int | None = None,
    out_tick: int | None = None,
) -> dict[str, str]:
    """Compute generic motion descriptors formatted as exact Python ``repr(float)`` strings."""
    numeric = compute_descriptors_numeric(l1, in_tick=in_tick, out_tick=out_tick)
    return {k: repr(float(v)) for k, v in numeric.items()}


# ---------------------------------------------------------------- reuse/1 document


def _validate_ready_poses_arg(
    ready_poses: Sequence[Mapping[str, Any]] | None,
    in_t: int,
    out_t: int,
) -> list[dict[str, Any]]:
    if ready_poses is None:
        return []
    if isinstance(ready_poses, (str, bytes, bytearray, Mapping)) or not isinstance(ready_poses, Sequence):
        raise UsageError("ready_poses: must be a sequence of objects")
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(ready_poses):
        if not isinstance(entry, Mapping):
            raise UsageError(f"ready_poses[{idx}]: must be an object")
        if set(entry.keys()) != _READY_ENTRY_KEYS:
            raise UsageError(f"ready_poses[{idx}]: must have exact keys label and tick")
        label = entry["label"]
        if not isinstance(label, str) or label not in _READY_POSE_SET:
            raise UsageError(f"ready_poses[{idx}].label: is not an allowed ready pose")
        tick = _require_int(entry["tick"], f"ready_poses[{idx}].tick")
        if tick < in_t or tick >= out_t:
            raise UsageError(f"ready_poses[{idx}].tick: must be within [in_tick, out_tick)")
        out.append({"label": label, "tick": tick})
    return out


def _validate_fps_arg(default_fps: Mapping[str, int] | None) -> dict[str, int]:
    if default_fps is None:
        return dict(DEFAULT_FPS)
    if not isinstance(default_fps, Mapping):
        raise UsageError("default_fps: must be an object")
    if set(default_fps.keys()) != _FPS_KEYS:
        raise UsageError("default_fps: must have exact keys num and den")
    num = _require_int(default_fps["num"], "default_fps.num")
    den = _require_int(default_fps["den"], "default_fps.den")
    if num <= 0 or den <= 0:
        raise UsageError("default_fps: num and den must be positive integers")
    g = math.gcd(num, den)
    return {"num": num // g, "den": den // g}


def compute_reuse(
    l1: Any,
    *,
    in_tick: int | None = None,
    out_tick: int | None = None,
    ready_poses: Sequence[Mapping[str, Any]] | None = None,
    default_fps: Mapping[str, int] | None = None,
    mm_features: Mapping[str, Any] | None = None,
    pos_tol_m: float = DEFAULT_LOOP_POS_TOL_M,
    rot_tol_rad: float = DEFAULT_LOOP_ROT_TOL_RAD,
    hinge_tol_rad: float = DEFAULT_LOOP_HINGE_TOL_RAD,
) -> dict[str, Any]:
    """Compute a complete ``reuse/1`` document for ``l1`` over ``[in_tick, out_tick)``."""
    in_t, out_t, t_sub, q_sub, v_sub, cf_sub, cn = _slice_l1(l1, in_tick=in_tick, out_tick=out_tick)
    validated_ready = _validate_ready_poses_arg(ready_poses, in_t, out_t)
    fps_dict = _validate_fps_arg(default_fps)
    if mm_features is not None and not isinstance(mm_features, Mapping):
        raise UsageError("mm_features: must be an object or null")

    start_pose = compute_pose(t_sub, q_sub, v_sub, 0)
    end_pose = compute_pose(t_sub, q_sub, v_sub, len(t_sub) - 1)
    contacts = extract_contacts(t_sub, cf_sub, cn)
    loop_info = compute_loop(
        q_sub,
        0,
        len(q_sub) - 1,
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
        hinge_tol_rad=hinge_tol_rad,
    )
    numeric = _descriptors_from_slice(t_sub, q_sub, v_sub, contacts, end_pose)
    descriptors = {k: repr(float(v)) for k, v in numeric.items()}

    def _hashable_pose(p: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(p)
        out["root_height_m"] = _dec(p["root_height_m"])
        out["root_yaw_rad"] = _dec(p["root_yaw_rad"])
        out["root_vel_local"] = [_dec(x) for x in p["root_vel_local"]]
        out["root_angvel_local"] = [_dec(x) for x in p["root_angvel_local"]]
        return out

    loop_doc = {
        "loopable": loop_info["loopable"],
        "pos_err_m": _dec(loop_info["pos_err_m"]),
        "rot_err_rad": _dec(loop_info["rot_err_rad"]),
    }
    if mm_features is not None and find_floats(mm_features):
        raise UsageError("mm_features: must not contain floats (write decimals as repr strings)")

    return {
        "schema": SCHEMA,
        "in_tick": int(in_t),
        "out_tick": int(out_t),
        "poses": {"start": _hashable_pose(start_pose), "end": _hashable_pose(end_pose)},
        "contacts": contacts,
        "ready_poses": validated_ready,
        "loop": loop_doc,
        "default_fps": fps_dict,
        "descriptors": descriptors,
        "mm_features": dict(mm_features) if mm_features is not None else None,
    }


# ---------------------------------------------------------------- validation


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], prefix: str, errs: list[str]) -> None:
    for k in obj:
        if k not in allowed:
            errs.append(f"{prefix}.{k}: unknown key" if prefix else f"{k}: unknown key")
    for k in sorted(allowed):
        if k not in obj:
            errs.append(f"{prefix}.{k}: is required" if prefix else f"{k}: is required")


def _validate_vec3_field(val: Any, path: str, errs: list[str]) -> None:
    if not isinstance(val, list) or len(val) != 3:
        errs.append(f"{path}: must be a list of 3 repr decimal strings")
        return
    for idx, item in enumerate(val):
        if not _is_finite_number(item):
            errs.append(f"{path}[{idx}]: must be a repr decimal string")


def _validate_pose_doc(
    pose: Any,
    path: str,
    errs: list[str],
    in_tick: int | None,
    out_tick: int | None,
) -> int | None:
    if not isinstance(pose, Mapping):
        errs.append(f"{path}: must be an object")
        return None
    _check_keys(pose, _POSE_KEYS, path, errs)
    tick_val: int | None = None
    if "tick" in pose:
        if not _is_py_int(pose["tick"]):
            errs.append(f"{path}.tick: must be an integer")
        else:
            tick_val = pose["tick"]
            if in_tick is not None and out_tick is not None and not (in_tick <= tick_val < out_tick):
                errs.append(f"{path}.tick: must be within [in_tick, out_tick)")
    if "root_height_m" in pose and not _is_finite_number(pose["root_height_m"]):
        errs.append(f"{path}.root_height_m: must be a repr decimal string")
    if "root_yaw_rad" in pose:
        yaw = pose["root_yaw_rad"]
        if not _is_finite_number(yaw) or not (-math.pi <= float(yaw) <= math.pi):
            errs.append(f"{path}.root_yaw_rad: must be a finite angle in [-pi, pi]")
    if "root_vel_local" in pose:
        _validate_vec3_field(pose["root_vel_local"], f"{path}.root_vel_local", errs)
    if "root_angvel_local" in pose:
        _validate_vec3_field(pose["root_angvel_local"], f"{path}.root_angvel_local", errs)
    if "pose_key" in pose:
        pk = pose["pose_key"]
        if not (isinstance(pk, str) and HEX64_RE.fullmatch(pk)):
            errs.append(f"{path}.pose_key: must be 64 hex characters")
    return tick_val


def validate_reuse(doc: Any) -> list[str]:
    """Validate a ``reuse/1`` document. Returns a list of error strings (empty if valid)."""
    if not isinstance(doc, Mapping):
        return ["reuse document must be an object"]

    errs: list[str] = []
    _check_keys(doc, _TOP_KEYS, "", errs)

    if "schema" in doc and doc["schema"] != SCHEMA:
        errs.append("schema: must be reuse/1")

    in_t: int | None = None
    out_t: int | None = None
    if "in_tick" in doc:
        if _is_py_int(doc["in_tick"]):
            in_t = doc["in_tick"]
        else:
            errs.append("in_tick: must be an integer")
    if "out_tick" in doc:
        if _is_py_int(doc["out_tick"]):
            out_t = doc["out_tick"]
        else:
            errs.append("out_tick: must be an integer")
    bounds_ok = in_t is not None and out_t is not None and in_t < out_t
    if in_t is not None and out_t is not None and in_t >= out_t:
        errs.append("out_tick: must be greater than in_tick")
    bound_in = in_t if bounds_ok else None
    bound_out = out_t if bounds_ok else None

    if "poses" in doc:
        poses = doc["poses"]
        if not isinstance(poses, Mapping):
            errs.append("poses: must be an object")
        else:
            _check_keys(poses, frozenset({"start", "end"}), "poses", errs)
            start_tick = (
                _validate_pose_doc(poses["start"], "poses.start", errs, bound_in, bound_out)
                if "start" in poses
                else None
            )
            end_tick = (
                _validate_pose_doc(poses["end"], "poses.end", errs, bound_in, bound_out)
                if "end" in poses
                else None
            )
            if start_tick is not None and end_tick is not None and start_tick >= end_tick:
                errs.append("poses.end.tick: must be greater than poses.start.tick")

    if "contacts" in doc:
        contacts = doc["contacts"]
        if not isinstance(contacts, Mapping):
            errs.append("contacts: must be an object")
        else:
            for name, intervals in contacts.items():
                if not isinstance(name, str) or not name:
                    errs.append("contacts: channel name must be a non-empty string")
                    continue
                if not isinstance(intervals, list):
                    errs.append(f"contacts.{name}: must be a list of intervals")
                    continue
                prev_end: int | None = None
                for idx, iv in enumerate(intervals):
                    ip = f"contacts.{name}[{idx}]"
                    if not isinstance(iv, list) or len(iv) != 2:
                        errs.append(f"{ip}: must be a [start, end] pair")
                        continue
                    s_t, e_t = iv[0], iv[1]
                    if not (_is_py_int(s_t) and _is_py_int(e_t)):
                        errs.append(f"{ip}: interval bounds must be integers")
                        continue
                    if s_t >= e_t:
                        errs.append(f"{ip}: start must be less than end")
                    if bound_in is not None and bound_out is not None:
                        if s_t < bound_in or e_t > bound_out:
                            errs.append(f"{ip}: interval must lie within [in_tick, out_tick]")
                    if prev_end is not None and s_t < prev_end:
                        errs.append(f"{ip}: intervals must be ordered and non-overlapping")
                    prev_end = e_t

    if "ready_poses" in doc:
        rp = doc["ready_poses"]
        if not isinstance(rp, list):
            errs.append("ready_poses: must be a list")
        else:
            for idx, entry in enumerate(rp):
                ep = f"ready_poses[{idx}]"
                if not isinstance(entry, Mapping):
                    errs.append(f"{ep}: must be an object")
                    continue
                _check_keys(entry, _READY_ENTRY_KEYS, ep, errs)
                if "label" in entry:
                    lbl = entry["label"]
                    if not isinstance(lbl, str) or lbl not in _READY_POSE_SET:
                        errs.append(f"{ep}.label: is not an allowed ready pose")
                if "tick" in entry:
                    tk = entry["tick"]
                    if not _is_py_int(tk):
                        errs.append(f"{ep}.tick: must be an integer")
                    elif bound_in is not None and bound_out is not None and not (bound_in <= tk < bound_out):
                        errs.append(f"{ep}.tick: must be within [in_tick, out_tick)")

    if "loop" in doc:
        lp = doc["loop"]
        if not isinstance(lp, Mapping):
            errs.append("loop: must be an object")
        else:
            _check_keys(lp, _LOOP_KEYS, "loop", errs)
            if "loopable" in lp and not isinstance(lp["loopable"], bool):
                errs.append("loop.loopable: must be a boolean")
            if "pos_err_m" in lp:
                pe = lp["pos_err_m"]
                if not _is_finite_number(pe) or float(pe) < 0.0:
                    errs.append("loop.pos_err_m: must be a finite non-negative number")
            if "rot_err_rad" in lp:
                re_val = lp["rot_err_rad"]
                if not _is_finite_number(re_val) or not (0.0 <= float(re_val) <= math.pi):
                    errs.append("loop.rot_err_rad: must be a finite angle in [0, pi]")

    if "default_fps" in doc:
        fps = doc["default_fps"]
        if not isinstance(fps, Mapping):
            errs.append("default_fps: must be an object")
        else:
            _check_keys(fps, _FPS_KEYS, "default_fps", errs)
            for k in ("num", "den"):
                if k in fps:
                    val = fps[k]
                    if not _is_py_int(val) or val <= 0:
                        errs.append(f"default_fps.{k}: must be a positive integer")
            if (all(k in fps and _is_py_int(fps[k]) and fps[k] > 0 for k in ("num", "den"))
                    and math.gcd(fps["num"], fps["den"]) != 1):
                errs.append("default_fps: must be in lowest terms")

    if "descriptors" in doc:
        desc = doc["descriptors"]
        if not isinstance(desc, Mapping):
            errs.append("descriptors: must be an object")
        else:
            for k, v in desc.items():
                if not isinstance(k, str) or not k:
                    errs.append("descriptors: key must be a non-empty string")
                    continue
                dp = f"descriptors.{k}"
                if not isinstance(v, str):
                    errs.append(f"{dp}: must be a repr float string")
                    continue
                try:
                    fv = float(v)
                except ValueError:
                    errs.append(f"{dp}: must parse as a finite float")
                    continue
                if not math.isfinite(fv) or v != repr(fv):
                    errs.append(f"{dp}: must equal repr(float(value)) and be finite")

    if "mm_features" in doc:
        mm = doc["mm_features"]
        if mm is not None and not isinstance(mm, Mapping):
            errs.append("mm_features: must be an object or null")
        elif mm is not None and find_floats(mm):
            errs.append("mm_features: must not contain floats")

    return errs
