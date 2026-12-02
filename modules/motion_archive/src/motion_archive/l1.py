"""Full ``motion-l1/1`` reader, validator, writer, and quaternion hemisphere helper.

Validates the full member table of ``motion-l1/1`` (names, dtypes, shapes, finiteness,
strictly increasing ticks, unit root quaternion, hemisphere continuity, header fields,
joint count, and contact names). Validation messages name the member and the rule,
never user values.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import UsageError
from .ids import HEX64_RE, canonical_json, motion_digest
from .store import replace_with_retry

FORMAT = "motion-l1"
REV = 1
RATE_HZ = 600
DIGEST_REV = 2
REQUIRED = ("t_tick", "qpos", "qvel", "header_json")
OPTIONAL = ("ctrl", "act_force", "contact_flags", "contact_names")
NAME_RE = re.compile(r"[a-z][a-z0-9_]*")

_HEADER_KEYS = frozenset({
    "format",
    "rev",
    "rate_hz",
    "joint_names",
    "root",
    "model_sha256",
    "synthetic",
})
_ALLOWED_MEMBERS = frozenset(REQUIRED) | frozenset(OPTIONAL)
_BODY_REQUIRED = ("t_tick", "qpos", "qvel")


class L1Invalid(UsageError, ValueError):
    """Raised when a ``motion-l1/1`` clip violates the format contract (exit 2)."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class L1Info:
    arrays: dict[str, np.ndarray]  # every member except header_json
    header: dict[str, Any]
    tick_start: int
    tick_count: int
    nq: int
    nv: int
    qvel_dtype: str
    digest: str

    @property
    def t_tick(self) -> np.ndarray:
        return self.arrays["t_tick"]

    @property
    def qpos(self) -> np.ndarray:
        return self.arrays["qpos"]

    @property
    def qvel(self) -> np.ndarray:
        return self.arrays["qvel"]

    @property
    def ctrl(self) -> np.ndarray | None:
        return self.arrays.get("ctrl")

    @property
    def act_force(self) -> np.ndarray | None:
        return self.arrays.get("act_force")

    @property
    def contact_flags(self) -> np.ndarray | None:
        return self.arrays.get("contact_flags")

    @property
    def contact_names(self) -> np.ndarray | None:
        return self.arrays.get("contact_names")

    @property
    def joint_names(self) -> list[str]:
        return list(self.header["joint_names"])

    @property
    def model_sha256(self) -> str:
        return str(self.header["model_sha256"])

    @property
    def synthetic(self) -> bool:
        return bool(self.header["synthetic"])

    @property
    def rate_hz(self) -> int:
        return int(self.header["rate_hz"])

    @property
    def duration_s(self) -> float:
        t = self.t_tick
        return (int(t[-1]) - int(t[0])) / float(self.rate_hz)


def _to_little_endian(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and sys.byteorder == "big"):
        return arr.astype(arr.dtype.newbyteorder("<"))
    return arr


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {token}")


def validate_arrays(arrays: Mapping[str, Any], header: Mapping[str, Any]) -> L1Info:
    """Validate ``motion-l1/1`` body arrays and header dict, returning ``L1Info``."""
    if not isinstance(arrays, Mapping):
        raise L1Invalid(["arrays: must be a mapping"])
    if not isinstance(header, Mapping):
        raise L1Invalid(["header_json: not an object"])

    errs: list[str] = []
    for name in arrays:
        if name not in _ALLOWED_MEMBERS:
            errs.append(f"{name}: member is not part of motion-l1/1")
    for name in _BODY_REQUIRED:
        if name not in arrays:
            errs.append(f"{name}: required member is missing")
    if errs:
        raise L1Invalid(errs)

    # Convert body entries to ndarrays cleanly (exclude header_json if caller included it).
    body: dict[str, np.ndarray] = {}
    for name, val in arrays.items():
        if name == "header_json":
            continue
        try:
            body[name] = np.asarray(val)
        except Exception:
            errs.append(f"{name}: must be a valid array")
    if errs:
        raise L1Invalid(errs)

    # Header validation.
    if set(header) != _HEADER_KEYS:
        errs.append("header_json: keys are not the motion-l1/1 header keys")
    if (header.get("format") != FORMAT
            or isinstance(header.get("rev"), bool)
            or header.get("rev") != REV):
        errs.append("header_json: format/rev must be motion-l1 / 1")
    if isinstance(header.get("rate_hz"), bool) or header.get("rate_hz") != RATE_HZ:
        errs.append("header_json: rate_hz must be 600")
    jn = header.get("joint_names")
    jn_valid = (
        isinstance(jn, list)
        and all(isinstance(x, str) and x and x.isascii() for x in jn)
        and len(set(jn)) == len(jn)
    )
    if not jn_valid:
        errs.append("header_json: joint_names must be unique non-empty ASCII strings")
    if header.get("root") != "free":
        errs.append("header_json: root must be 'free'")
    ms = header.get("model_sha256")
    if not (isinstance(ms, str) and HEX64_RE.fullmatch(ms)):
        errs.append("header_json: model_sha256 must be 64 hex")
    if not isinstance(header.get("synthetic"), bool):
        errs.append("header_json: synthetic must be a boolean")

    # Array validation.
    t = body["t_tick"]
    q = body["qpos"]
    v = body["qvel"]

    n = 0
    if t.dtype.kind != "i" or t.dtype.itemsize != 8 or t.ndim != 1 or t.shape[0] < 2:
        errs.append("t_tick: must be int64, 1-D, at least 2 samples")
    else:
        n = int(t.shape[0])
        if not np.all(t[1:] > t[:-1]):
            errs.append("t_tick: must be strictly increasing")

    nq = nv = 0
    if (q.dtype.kind != "f" or q.dtype.itemsize != 8 or q.ndim != 2
            or q.shape[0] < 2 or (n and q.shape[0] != n) or q.shape[1] < 7):
        errs.append("qpos: must be float64 (n, nq) with nq >= 7")
    else:
        nq = int(q.shape[1])
        if jn_valid and len(jn) != nq - 7:
            errs.append("header_json: joint_names length must equal nq - 7")
        if not np.all(np.isfinite(q)):
            errs.append("qpos: must be finite")
        else:
            quat = q[:, 3:7]
            norms = np.linalg.norm(quat, axis=1)
            if float(np.max(np.abs(norms - 1.0))) > 1e-6:
                errs.append("qpos: root quaternion must be unit length (1e-6)")
            elif q.shape[0] > 1 and bool(np.any(np.sum(quat[1:] * quat[:-1], axis=1) < 0.0)):
                errs.append("qpos: root quaternion flips hemisphere between samples")

    if (v.dtype.kind != "f" or v.dtype.itemsize not in (4, 8) or v.ndim != 2
            or v.shape[0] < 2 or (n and v.shape[0] != n)):
        errs.append("qvel: must be float32 or float64 (n, nv)")
    else:
        nv = int(v.shape[1])
        if nq and nv != nq - 1:
            errs.append("qvel: nv must equal nq - 1")
        if not np.all(np.isfinite(v)):
            errs.append("qvel: must be finite")

    nu: int | None = None
    for name in ("ctrl", "act_force"):
        if name in body:
            a = body[name]
            if (a.dtype.kind != "f" or a.dtype.itemsize not in (4, 8) or a.ndim != 2
                    or a.shape[0] < 2 or (n and a.shape[0] != n)):
                errs.append(f"{name}: must be float32 or float64 (n, nu)")
            elif not np.all(np.isfinite(a)):
                errs.append(f"{name}: must be finite")
            elif nu is not None and a.shape[1] != nu:
                errs.append(f"{name}: width differs from the other actuator array")
            else:
                nu = int(a.shape[1])

    if ("contact_flags" in body) != ("contact_names" in body):
        errs.append("contact_flags and contact_names must come together")
    elif "contact_flags" in body:
        cf = body["contact_flags"]
        cn = body["contact_names"]
        if cf.dtype != np.bool_ or cf.ndim != 2 or cf.shape[0] < 2 or (n and cf.shape[0] != n):
            errs.append("contact_flags: must be bool (n, F)")
        if (cn.dtype.kind != "U" or cn.dtype.itemsize != 128 or cn.ndim != 1
                or (cf.ndim == 2 and cn.shape[0] != cf.shape[1])):
            errs.append("contact_names: must be <U32 (F,)")
        else:
            cnames = [str(x) for x in cn]
            if any(not NAME_RE.fullmatch(x) for x in cnames) or len(set(cnames)) != len(cnames):
                errs.append("contact_names: must be unique [a-z][a-z0-9_]* names")

    if errs:
        raise L1Invalid(errs)

    norm_body = {k: _to_little_endian(a) for k, a in body.items()}
    hdr_copy = dict(header)
    hdr_copy["joint_names"] = list(jn)
    qvel_dtype = "float32" if v.dtype.itemsize == 4 else "float64"
    dig = motion_digest(
        norm_body,
        model_sha256=hdr_copy["model_sha256"],
        joint_names=hdr_copy["joint_names"],
        rate_hz=RATE_HZ,
    )
    return L1Info(
        arrays=norm_body,
        header=hdr_copy,
        tick_start=int(norm_body["t_tick"][0]),
        tick_count=int(n),
        nq=int(nq),
        nv=int(nv),
        qvel_dtype=qvel_dtype,
        digest=dig,
    )


def load_l1(path: Path | str) -> L1Info:
    """Load and validate a ``motion-l1/1`` ``.npz`` file."""
    p = Path(path)
    try:
        with np.load(p, allow_pickle=False) as z:
            if not hasattr(z, "files"):
                raise ValueError("not an npz archive")
            names = list(z.files)
            arrays = {n: z[n] for n in names}
    except Exception as e:  # corrupt zip, pickle refused, missing file, non-npz
        raise L1Invalid([f"not a readable npz ({type(e).__name__})"]) from None

    errs: list[str] = []
    for n in arrays:
        if n not in _ALLOWED_MEMBERS:
            errs.append(f"{n}: member is not part of motion-l1/1")
    for n in REQUIRED:
        if n not in arrays:
            errs.append(f"{n}: required member is missing")
    if errs:
        raise L1Invalid(errs)

    hj = arrays["header_json"]
    if hj.dtype != np.uint8 or hj.ndim != 1:
        raise L1Invalid(["header_json: must be a 1-D uint8 array"])
    try:
        hdr = json.loads(hj.tobytes().decode("ascii"), parse_constant=_reject_json_constant)
    except Exception:
        raise L1Invalid(["header_json: not ASCII JSON"]) from None
    if not isinstance(hdr, dict):
        raise L1Invalid(["header_json: not an object"])

    body = {k: a for k, a in arrays.items() if k != "header_json"}
    return validate_arrays(body, hdr)


def validate_l1(path: Path | str) -> tuple[bool, list[str], L1Info | None]:
    """Validate a ``motion-l1/1`` file, returning ``(ok, errors, info)``."""
    try:
        info = load_l1(path)
    except L1Invalid as e:
        return False, list(e.errors), None
    return True, [], info


def digest_l1(path: Path | str) -> str:
    """Return the ``motion-digest/2`` hex digest of a ``motion-l1/1`` file."""
    return load_l1(path).digest


def write_l1(
    path: Path | str,
    *,
    t_tick: Any,
    qpos: Any,
    qvel: Any,
    model_sha256: str,
    joint_names: Sequence[str],
    synthetic: bool = False,
    ctrl: Any = None,
    act_force: Any = None,
    contact_flags: Any = None,
    contact_names: Any = None,
    rate_hz: int = RATE_HZ,
) -> L1Info:
    """Validate and write a canonical ``motion-l1/1`` ``.npz`` file (ZIP_STORED, sorted members)."""
    jn_val: Any = (
        list(joint_names)
        if isinstance(joint_names, Sequence) and not isinstance(joint_names, (str, bytes, bytearray))
        else joint_names
    )
    hdr: dict[str, Any] = {
        "format": FORMAT,
        "rev": REV,
        "rate_hz": rate_hz,
        "joint_names": jn_val,
        "root": "free",
        "model_sha256": model_sha256,
        "synthetic": synthetic,
    }
    raw_arrays: dict[str, Any] = {
        "t_tick": t_tick,
        "qpos": qpos,
        "qvel": qvel,
    }
    if ctrl is not None:
        raw_arrays["ctrl"] = ctrl
    if act_force is not None:
        raw_arrays["act_force"] = act_force
    if contact_flags is not None:
        raw_arrays["contact_flags"] = contact_flags
    if contact_names is not None:
        raw_arrays["contact_names"] = contact_names

    # Validate before touching disk so invalid inputs never create a file.
    info = validate_arrays(raw_arrays, hdr)

    out_body = {k: np.ascontiguousarray(_to_little_endian(v)) for k, v in info.arrays.items()}
    info.arrays = out_body

    out_arrays = dict(out_body)
    out_arrays["header_json"] = np.frombuffer(canonical_json(info.header), dtype=np.uint8).copy()

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{secrets.token_hex(4)}.partial"
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **{k: out_arrays[k] for k in sorted(out_arrays)})
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return info


def fix_quaternion_hemisphere(
    qpos: np.ndarray,
    *,
    enforce_sample0_lead: bool = False,
) -> tuple[np.ndarray, int]:
    """Return a float64 copy of ``qpos`` with a hemisphere-continuous root quaternion and flip count."""
    arr = np.asarray(qpos)
    if arr.dtype.kind != "f" or arr.ndim != 2 or arr.shape[1] < 7:
        raise L1Invalid(["qpos: must be a 2-D float array (n, nq) with nq >= 7"])
    q = np.array(arr, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(q)):
        raise L1Invalid(["qpos: must be finite"])

    flips = 0
    n = q.shape[0]
    if n == 0:
        return q, 0

    if enforce_sample0_lead:
        q0 = q[0, 3:7]
        nz = np.flatnonzero(q0 != 0.0)
        if nz.size > 0 and float(q0[nz[0]]) < 0.0:
            q[0, 3:7] = -q0
            flips += 1

    for k in range(1, n):
        if float(np.dot(q[k, 3:7], q[k - 1, 3:7])) < 0.0:
            q[k, 3:7] = -q[k, 3:7]
            flips += 1

    return q, flips
