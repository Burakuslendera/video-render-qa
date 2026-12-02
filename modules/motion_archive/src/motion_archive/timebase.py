"""Exact rational frame rates, 600 Hz tick mapping, quaternion SLERP, and clip resampling.

All time arithmetic uses exact integers (reduced fractions ``num/den`` frames per second on the
600 Hz ``Reference600`` tick grid) to prevent floating-point drift. Mirrors ``mjbx_core::time`` and
``mjbx_core::quat::Quat::slerp``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
import struct
from typing import Any, ClassVar

import numpy as np

from .errors import UsageError

RATE_HZ: int = 600

_U32_MAX: int = 0xFFFFFFFF
_PACK_F32 = struct.Struct("f").pack
_FPS_STR_RE = re.compile(r"([1-9][0-9]*)(?:/([1-9][0-9]*))?", re.ASCII)
_PLAIN_ARRAY_TYPES = (np.ndarray, np.memmap)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise UsageError(f"{name} must be an integer")
    return int(value)


def _require_positive_int(value: Any, name: str) -> int:
    v = _require_int(value, name)
    if v <= 0:
        raise UsageError(f"{name} must be a positive integer")
    return v


def _require_finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise UsageError(f"{name} must be a finite real number")
    v = float(value)
    if not math.isfinite(v):
        raise UsageError(f"{name} must be a finite real number")
    return v


def _round_half_away_from_zero_pos(x: float) -> int:
    """Exact mirror of Rust ``f64::round()`` for non-negative finite floats."""
    fx = math.floor(x)
    return int(fx) + (1 if (x - fx) >= 0.5 else 0)


@dataclass(frozen=True)
class Fps:
    """Exact rational frame rate ``num/den`` frames per second in lowest terms."""

    num: int
    den: int = 1

    F24: ClassVar[Fps]
    F25: ClassVar[Fps]
    F30: ClassVar[Fps]
    F50: ClassVar[Fps]
    F60: ClassVar[Fps]
    F120: ClassVar[Fps]
    NTSC24: ClassVar[Fps]
    NTSC30: ClassVar[Fps]
    NTSC60: ClassVar[Fps]
    NTSC120: ClassVar[Fps]

    def __post_init__(self) -> None:
        num = _require_positive_int(self.num, "fps.num")
        den = _require_positive_int(self.den, "fps.den")
        g = math.gcd(num, den)
        if num // g > _U32_MAX or den // g > _U32_MAX:
            raise UsageError("fps num and den must fit in u32 (mirrors mjbx-core)")
        object.__setattr__(self, "num", num // g)
        object.__setattr__(self, "den", den // g)

    @classmethod
    def new(cls, num: int, den: int = 1) -> Fps:
        return cls(num, den)

    @classmethod
    def parse(cls, value: Fps | str | int | Mapping[str, Any]) -> Fps:
        if isinstance(value, cls):
            return value
        if isinstance(value, (bool, np.bool_)):
            raise UsageError("fps must not be a boolean")
        if isinstance(value, (int, np.integer)):
            return cls(int(value), 1)
        if isinstance(value, str):
            s = value.strip()
            m = _FPS_STR_RE.fullmatch(s)
            if m is None:
                raise UsageError("fps string must be a positive integer or 'num/den' fraction")
            num = int(m.group(1))
            den = int(m.group(2)) if m.group(2) is not None else 1
            return cls(num, den)
        if isinstance(value, Mapping):
            if set(value.keys()) != {"num", "den"}:
                raise UsageError("fps mapping must have exact keys 'num' and 'den'")
            return cls(value["num"], value["den"])
        raise UsageError("fps must be an Fps, positive integer, 'num/den' string, or {'num', 'den'} mapping")

    def to_dict(self) -> dict[str, int]:
        return {"num": self.num, "den": self.den}

    def to_str(self) -> str:
        return f"{self.num}/{self.den}"

    def __str__(self) -> str:
        return self.to_str()

    def as_float(self) -> float:
        """Frame rate as float for display only; never accumulate with it."""
        return self.num / self.den

    def divides_600(self) -> bool:
        return (RATE_HZ * self.den) % self.num == 0

    def tick_step(self) -> int | None:
        if not self.divides_600():
            return None
        return (RATE_HZ * self.den) // self.num

    def frame_to_tick_pos(self, k: int, tick_start: int = 0) -> tuple[int, int, int]:
        """Exact Euclidean floor tick position ``(floor_tick, rem, div)`` for frame ``k``.

        Guarantees ``0 <= rem < div``, ``math.gcd(rem, div) == 1``, and ``rem == 0 => div == 1``.
        """
        k_int = _require_int(k, "k")
        start_int = _require_int(tick_start, "tick_start")
        n = k_int * self.den * RATE_HZ
        floor_rel, rem = divmod(n, self.num)
        g = math.gcd(rem, self.num)
        floor_tick = start_int + floor_rel
        if not (-(1 << 63) <= floor_tick < (1 << 63)):
            raise UsageError("frame position does not fit in i64 ticks (mirrors mjbx-core TimeRange)")
        return (floor_tick, rem // g, self.num // g)

    def frame_count(self, tick_count: int) -> int:
        tc = _require_positive_int(tick_count, "tick_count")
        return ((tc - 1) * self.num) // (RATE_HZ * self.den) + 1

    def to_blender(self) -> tuple[int, float]:
        fps_int = max(1, (2 * self.num + self.den) // (2 * self.den))
        fps_base = (fps_int * self.den) / self.num
        return (fps_int, fps_base)

    def fps_base_f32_deviation(self, duration_s: float) -> float:
        dur = _require_finite_real(duration_s, "duration_s")
        if dur < 0.0:
            raise UsageError("duration_s must be non-negative")
        _, fps_base = self.to_blender()
        b32 = float(np.float32(fps_base))
        return abs(dur * (b32 / fps_base - 1.0))

    @classmethod
    def from_blender(cls, fps: int, fps_base: float) -> tuple[Fps, bool]:
        """Recover rational ``(Fps, approximate)`` from Blender's ``(fps, fps_base)``.

        Exact mirror of ``mjbx_core::time::Fps::from_blender``.
        """
        fps_int = _require_int(fps, "fps")
        if fps_int <= 0 or fps_int > _U32_MAX:
            raise UsageError("fps must be in 1..=4294967295")
        base = _require_finite_real(fps_base, "fps_base")
        if base <= 0.0 or base > 1.0e6:
            raise UsageError("fps_base must be finite and in (0, 1e6]")
        b32_bytes = _PACK_F32(base)
        found: tuple[int, int] | None = None
        for d in range(1, 10_001):
            n = _round_half_away_from_zero_pos(base * d)
            if n >= 1 and _PACK_F32(n / d) == b32_bytes:
                found = (n, d)
                break
        if found is None:
            raise UsageError("fps_base is not a simple fraction")
        n, d = found
        num = fps_int * d
        g = math.gcd(num, n)
        num //= g
        den = n // g
        if num > _U32_MAX or den > _U32_MAX:
            raise UsageError("fps fraction overflows u32")
        f = cls(num, den)
        known = (f.den == 1) or (
            f.den == 1001 and f.num in (24000, 30000, 60000, 120000)
        )
        return (f, not known)


Fps.F24 = Fps(24, 1)
Fps.F25 = Fps(25, 1)
Fps.F30 = Fps(30, 1)
Fps.F50 = Fps(50, 1)
Fps.F60 = Fps(60, 1)
Fps.F120 = Fps(120, 1)
Fps.NTSC24 = Fps(24000, 1001)
Fps.NTSC30 = Fps(30000, 1001)
Fps.NTSC60 = Fps(60000, 1001)
Fps.NTSC120 = Fps(120000, 1001)


def quat_slerp(
    q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray | float
) -> np.ndarray:
    """Shortest-arc quaternion SLERP in ``w x y z`` order using the half-chord angle formula.

    Supports both single ``(4,)`` and batched ``(M, 4)`` (or ``(..., 4)``) inputs.
    """
    a0 = np.asarray(q0, dtype=np.float64)
    a1 = np.asarray(q1, dtype=np.float64)
    if a0.ndim < 1 or a0.shape[-1] != 4 or a1.shape != a0.shape:
        raise UsageError("q0 and q1 must have identical shape (..., 4)")
    if not (np.all(np.isfinite(a0)) and np.all(np.isfinite(a1))):
        raise UsageError("quaternions must be finite")
    if a0.size > 0:
        if np.any(np.linalg.norm(a0, axis=-1) <= 1e-300) or np.any(
            np.linalg.norm(a1, axis=-1) <= 1e-300
        ):
            raise UsageError("degenerate zero-norm quaternion")

    if isinstance(alpha, (bool, np.bool_)):
        raise UsageError("alpha must not be a boolean")
    alpha_raw = np.asarray(alpha)
    if alpha_raw.dtype == np.bool_:
        raise UsageError("alpha must not be boolean")
    try:
        alpha_arr = alpha_raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise UsageError("alpha must be numeric") from exc
    if not np.all(np.isfinite(alpha_arr)):
        raise UsageError("alpha must be finite")

    batch_shape = a0.shape[:-1]
    if alpha_arr.ndim == 0:
        t = alpha_arr.reshape((1,) * a0.ndim)
    elif alpha_arr.shape == batch_shape:
        t = alpha_arr[..., None]
    elif a0.ndim >= 2 and alpha_arr.shape == batch_shape + (1,):
        t = alpha_arr
    else:
        try:
            t = np.broadcast_to(alpha_arr, batch_shape)[..., None]
        except ValueError as exc:
            raise UsageError("alpha shape is not broadcastable to quaternion batch shape") from exc

    if a0.size == 0:
        return np.empty(a0.shape, dtype=np.float64)

    dot = np.sum(a0 * a1, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -a1, a1)

    d_norm = np.linalg.norm(a0 - b, axis=-1, keepdims=True)
    s_norm = np.linalg.norm(a0 + b, axis=-1, keepdims=True)
    phi = 2.0 * np.arctan2(d_norm, s_norm)
    sphi = np.sin(phi)

    small = sphi < 1e-8
    safe_sphi = np.where(small, 1.0, sphi)
    ca = np.where(small, 1.0 - t, np.sin((1.0 - t) * phi) / safe_sphi)
    cb = np.where(small, t, np.sin(t * phi) / safe_sphi)

    q = ca * a0 + cb * b
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(q_norm <= 1e-300):
        raise UsageError("degenerate zero-norm interpolated quaternion")
    return q / q_norm


@dataclass
class ResampledClip:
    """Resampled clip arrays and error-bound diagnostics."""

    fps: Fps
    frame_count: int
    t_s: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray | None
    act_force: np.ndarray | None
    contact_flags: np.ndarray | None
    contact_names: np.ndarray | None
    method: str
    max_abs_acc: float | None
    bound_m: float | None


def _is_plain_array(obj: Any) -> bool:
    return type(obj) in _PLAIN_ARRAY_TYPES


def _gather_rows(arr: Any, indices: list[int] | np.ndarray, dtype: Any) -> np.ndarray:
    if _is_plain_array(arr):
        return np.array(arr[indices], dtype=dtype, copy=True)
    rows = [np.asarray(arr[int(i)], dtype=dtype) for i in indices]
    return np.stack(rows, axis=0)


def _validate_2d_float_array(arr: np.ndarray, tick_count: int, name: str, min_cols: int = 0) -> None:
    if arr.ndim != 2 or arr.shape[0] != tick_count:
        raise UsageError(f"{name} must be 2-D with length matching t_tick")
    if arr.shape[1] < min_cols:
        raise UsageError(f"{name} must have at least {min_cols} columns")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise UsageError(f"{name} must have numeric dtype")
    if not np.all(np.isfinite(arr)):
        raise UsageError(f"{name} must be finite")


def _compute_root_acc_bound(qpos: np.ndarray) -> tuple[float | None, float | None]:
    if qpos.shape[0] < 3:
        return (None, None)
    pos = np.asarray(qpos[:, 0:3], dtype=np.float64)
    acc = np.diff(pos, n=2, axis=0) * float(RATE_HZ * RATE_HZ)
    max_abs_acc = float(np.max(np.linalg.norm(acc, axis=1)))
    bound_m = ((1.0 / float(RATE_HZ)) ** 2) / 8.0 * max_abs_acc
    return (max_abs_acc, bound_m)


def _exact_frame_times(fps: Fps, n: int) -> np.ndarray:
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if (n - 1) * fps.den <= (1 << 53) and fps.num <= (1 << 53):
        k_arr = np.arange(n, dtype=np.int64)
        return (k_arr * fps.den).astype(np.float64) / float(fps.num)
    return np.array([(k * fps.den) / fps.num for k in range(n)], dtype=np.float64)


def sample_frame(
    qpos: Any, fps: Fps | str | int | Mapping[str, Any], k: int, tick_start: int = 0
) -> np.ndarray:
    """Sample a single ``qpos`` frame ``k`` without reading ``floor + 1`` when ``rem == 0``."""
    fps_obj = Fps.parse(fps)
    floor_idx, rem, div = fps_obj.frame_to_tick_pos(k, tick_start=tick_start)
    n_ticks = len(qpos)
    if floor_idx < 0 or floor_idx >= n_ticks:
        raise UsageError("frame index out of range for qpos")
    q0 = np.array(qpos[floor_idx], dtype=np.float64, copy=True)
    if q0.ndim != 1 or q0.shape[0] < 7:
        raise UsageError("qpos row must be 1-D with nq >= 7")
    if not np.all(np.isfinite(q0)):
        raise UsageError("qpos sample must be finite")
    if rem == 0:
        return q0
    if floor_idx + 1 >= n_ticks:
        raise UsageError("frame interpolation requires tick beyond qpos length")
    q1 = np.asarray(qpos[floor_idx + 1], dtype=np.float64)
    if q1.shape != q0.shape or not np.all(np.isfinite(q1)):
        raise UsageError("qpos next sample is invalid or non-finite")
    alpha = rem / div
    out = (1.0 - alpha) * q0 + alpha * q1
    out[3:7] = quat_slerp(q0[3:7], q1[3:7], alpha)
    return out


def _resample_linear_optional(
    arr: Any,
    floors: list[int],
    nz: list[int],
    nz_idx: np.ndarray,
    f1: list[int],
    a_col: np.ndarray,
) -> np.ndarray:
    out = _gather_rows(arr, floors, np.float64)
    if out.ndim != 2 or not np.all(np.isfinite(out)):
        raise UsageError("resampled array must be finite 2-D float64")
    if nz:
        v1 = _gather_rows(arr, f1, np.float64)
        if v1.ndim != 2 or v1.shape[1] != out.shape[1] or not np.all(np.isfinite(v1)):
            raise UsageError("resampled next-tick array must be finite 2-D float64")
        out[nz_idx] = (1.0 - a_col) * out[nz_idx] + a_col * v1
    return out


def resample_arrays(
    t_tick: Any,
    qpos: Any,
    qvel: Any,
    fps: Fps | str | int | Mapping[str, Any],
    *,
    ctrl: Any = None,
    act_force: Any = None,
    contact_flags: Any = None,
    contact_names: Any = None,
) -> ResampledClip:
    """Resample 600 Hz L1 arrays to exact rational ``fps``."""
    fps_obj = Fps.parse(fps)

    t_arr = np.asarray(t_tick)
    if (
        t_arr.ndim != 1
        or t_arr.shape[0] < 2
        or t_arr.dtype == np.bool_
        or not np.issubdtype(t_arr.dtype, np.integer)
    ):
        raise UsageError("t_tick must be contiguous 600 Hz ticks (step == 1) for resampling")
    if not bool(np.all(np.diff(t_arr) == 1)):
        raise UsageError("t_tick must be contiguous 600 Hz ticks (step == 1) for resampling")
    tick_count = int(t_arr.shape[0])

    if len(qpos) != tick_count:
        raise UsageError("qpos length must match t_tick")
    if len(qvel) != tick_count:
        raise UsageError("qvel length must match t_tick")
    if ctrl is not None and len(ctrl) != tick_count:
        raise UsageError("ctrl length must match t_tick")
    if act_force is not None and len(act_force) != tick_count:
        raise UsageError("act_force length must match t_tick")
    if (contact_flags is None) != (contact_names is None):
        raise UsageError("contact_flags and contact_names must be provided together")
    if contact_flags is not None and len(contact_flags) != tick_count:
        raise UsageError("contact_flags length must match t_tick")

    qpos_plain = _is_plain_array(qpos)
    if qpos_plain:
        _validate_2d_float_array(qpos, tick_count, "qpos", min_cols=7)
        max_abs_acc, bound_m = _compute_root_acc_bound(qpos)
    else:
        max_abs_acc, bound_m = (None, None)

    if _is_plain_array(qvel):
        _validate_2d_float_array(qvel, tick_count, "qvel")
    if ctrl is not None and _is_plain_array(ctrl):
        _validate_2d_float_array(ctrl, tick_count, "ctrl")
    if act_force is not None and _is_plain_array(act_force):
        _validate_2d_float_array(act_force, tick_count, "act_force")
    if contact_flags is not None and _is_plain_array(contact_flags):
        if contact_flags.ndim != 2 or contact_flags.dtype != np.bool_:
            raise UsageError("contact_flags must be 2-D bool array")

    n = fps_obj.frame_count(tick_count)
    t_s = _exact_frame_times(fps_obj, n)

    if fps_obj.divides_600():
        step = fps_obj.tick_step()
        assert step is not None
        method = "slice"
        if qpos_plain:
            qpos_out = np.array(qpos[::step], dtype=np.float64, copy=True)
        else:
            slice_idx = list(range(0, tick_count, step))
            qpos_out = _gather_rows(qpos, slice_idx, np.float64)
            _validate_2d_float_array(qpos_out, n, "qpos", min_cols=7)

        if _is_plain_array(qvel):
            qvel_out = np.array(qvel[::step], dtype=np.float64, copy=True)
        else:
            qvel_out = _gather_rows(qvel, list(range(0, tick_count, step)), np.float64)
            _validate_2d_float_array(qvel_out, n, "qvel")

        if ctrl is None:
            ctrl_out = None
        elif _is_plain_array(ctrl):
            ctrl_out = np.array(ctrl[::step], dtype=np.float64, copy=True)
        else:
            ctrl_out = _gather_rows(ctrl, list(range(0, tick_count, step)), np.float64)
            _validate_2d_float_array(ctrl_out, n, "ctrl")

        if act_force is None:
            act_force_out = None
        elif _is_plain_array(act_force):
            act_force_out = np.array(act_force[::step], dtype=np.float64, copy=True)
        else:
            act_force_out = _gather_rows(act_force, list(range(0, tick_count, step)), np.float64)
            _validate_2d_float_array(act_force_out, n, "act_force")

        if contact_flags is None:
            contact_flags_out = None
            contact_names_out = None
        else:
            if _is_plain_array(contact_flags):
                contact_flags_out = np.array(contact_flags[::step], dtype=np.bool_, copy=True)
            else:
                contact_flags_out = _gather_rows(
                    contact_flags, list(range(0, tick_count, step)), np.bool_
                )
            cn_arr = np.asarray(contact_names)
            if cn_arr.ndim != 1 or cn_arr.shape[0] != contact_flags_out.shape[1]:
                raise UsageError("contact_names must be 1-D with length matching contact_flags columns")
            contact_names_out = np.array(cn_arr, dtype="<U32", copy=True)

        return ResampledClip(
            fps=fps_obj,
            frame_count=n,
            t_s=t_s,
            qpos=qpos_out,
            qvel=qvel_out,
            ctrl=ctrl_out,
            act_force=act_force_out,
            contact_flags=contact_flags_out,
            contact_names=contact_names_out,
            method=method,
            max_abs_acc=max_abs_acc,
            bound_m=bound_m,
        )

    method = "linear_slerp"
    floors: list[int] = []
    rems: list[int] = []
    divs: list[int] = []
    for k in range(n):
        fl, rm, dv = fps_obj.frame_to_tick_pos(k, tick_start=0)
        if fl < 0 or fl >= tick_count:
            raise UsageError("computed floor tick is out of range")
        if rm != 0 and fl + 1 >= tick_count:
            raise UsageError("computed interpolation tick is out of range")
        floors.append(fl)
        rems.append(rm)
        divs.append(dv)

    nz = [k for k in range(n) if rems[k] != 0]
    nz_idx = np.asarray(nz, dtype=np.intp)
    f1 = [floors[k] + 1 for k in nz]
    alpha = np.asarray([rems[k] / divs[k] for k in nz], dtype=np.float64)
    a_col = alpha[:, None]

    qpos_out = _gather_rows(qpos, floors, np.float64)
    _validate_2d_float_array(qpos_out, n, "qpos", min_cols=7)
    if nz:
        q0_nz = qpos_out[nz_idx]
        q1_nz = _gather_rows(qpos, f1, np.float64)
        if q1_nz.shape != q0_nz.shape or not np.all(np.isfinite(q1_nz)):
            raise UsageError("qpos interpolation samples must be finite with matching width")
        interp_q = (1.0 - a_col) * q0_nz + a_col * q1_nz
        interp_q[:, 3:7] = quat_slerp(q0_nz[:, 3:7], q1_nz[:, 3:7], alpha)
        qpos_out[nz_idx] = interp_q

    qvel_out = _resample_linear_optional(qvel, floors, nz, nz_idx, f1, a_col)
    ctrl_out = (
        None
        if ctrl is None
        else _resample_linear_optional(ctrl, floors, nz, nz_idx, f1, a_col)
    )
    act_force_out = (
        None
        if act_force is None
        else _resample_linear_optional(act_force, floors, nz, nz_idx, f1, a_col)
    )

    if contact_flags is None:
        contact_flags_out = None
        contact_names_out = None
    else:
        cf_idx = [
            floors[k] if 2 * rems[k] < divs[k] else floors[k] + 1
            for k in range(n)
        ]
        contact_flags_out = _gather_rows(contact_flags, cf_idx, np.bool_)
        if contact_flags_out.ndim != 2:
            raise UsageError("contact_flags must be 2-D")
        cn_arr = np.asarray(contact_names)
        if cn_arr.ndim != 1 or cn_arr.shape[0] != contact_flags_out.shape[1]:
            raise UsageError("contact_names must be 1-D with length matching contact_flags columns")
        contact_names_out = np.array(cn_arr, dtype="<U32", copy=True)

    return ResampledClip(
        fps=fps_obj,
        frame_count=n,
        t_s=t_s,
        qpos=qpos_out,
        qvel=qvel_out,
        ctrl=ctrl_out,
        act_force=act_force_out,
        contact_flags=contact_flags_out,
        contact_names=contact_names_out,
        method=method,
        max_abs_acc=max_abs_acc,
        bound_m=bound_m,
    )


def resample(l1: Any, fps: Fps | str | int | Mapping[str, Any]) -> ResampledClip:
    """Resample an ``L1Info`` (or compatible object with an ``arrays`` mapping) to ``fps``."""
    arrays = getattr(l1, "arrays", None)
    if not isinstance(arrays, Mapping):
        raise UsageError("l1 must provide an 'arrays' mapping")
    for key in ("t_tick", "qpos", "qvel"):
        if key not in arrays:
            raise UsageError(f"l1.arrays is missing required member '{key}'")
    return resample_arrays(
        arrays["t_tick"],
        arrays["qpos"],
        arrays["qvel"],
        fps,
        ctrl=arrays.get("ctrl"),
        act_force=arrays.get("act_force"),
        contact_flags=arrays.get("contact_flags"),
        contact_names=arrays.get("contact_names"),
    )


__all__ = [
    "RATE_HZ",
    "Fps",
    "ResampledClip",
    "quat_slerp",
    "sample_frame",
    "resample_arrays",
    "resample",
]
