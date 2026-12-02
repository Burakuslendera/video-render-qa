"""Canonical JSON, event ids, motion digests and identifier shapes.

Canonical JSON: keys sorted, separators ``,`` and ``:``, ASCII only (``ensure_ascii``), one trailing LF.
JSON that derives an identity contains no floats: decimal values are written as Python ``repr`` strings.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sys
from typing import Any, Iterator, Mapping, Sequence

from .errors import UsageError

HEX64_RE = re.compile(r"[0-9a-f]{64}")
HEX16_RE = re.compile(r"[0-9a-f]{16}")
SHA_REF_RE = re.compile(r"sha256:[0-9a-f]{64}")
ENTRY_ID_RE = re.compile(r"[mtl]_[0-9a-f]{24}")
ALIAS_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


def canonical_json(obj: Any) -> bytes:
    """Canonical bytes of ``obj`` without the trailing LF."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def canonical_line(obj: Any) -> bytes:
    return canonical_json(obj) + b"\n"


def find_floats(obj: Any, path: str = "$") -> list[str]:
    """Paths of every float in ``obj`` (hashed JSON must not contain any)."""
    out: list[str] = []
    if isinstance(obj, float):
        out.append(path)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            out.extend(find_floats(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(find_floats(v, f"{path}[{i}]"))
    return out


def repr_number(v: Any) -> str | None:
    """Decimal values enter hashed JSON as ``repr`` strings. ``None`` stays ``None``."""
    if v is None:
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def event_id(event: Mapping[str, Any]) -> str:
    """sha256 of the canonical line with ``"event_id": ""``. The single definition of an event id."""
    body = dict(event)
    body["event_id"] = ""
    return hashlib.sha256(canonical_line(body)).hexdigest()


def new_nonce() -> str:
    return secrets.token_hex(8)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ref(hexdigest: str) -> str:
    return "sha256:" + hexdigest


def ref_hex(ref: str) -> str:
    if not SHA_REF_RE.fullmatch(ref):
        raise ValueError("not a sha256 reference")
    return ref[7:]


def motion_id(digest: str) -> str:
    return "m_" + digest[:24]


def take_id(sha256_hex: str) -> str:
    return "t_" + sha256_hex[:24]


def look_id(sha256_hex: str) -> str:
    return "l_" + sha256_hex[:24]


# ---------------------------------------------------------------- motion digest (motion-digest/2)

class DigestError(UsageError, ValueError):
    """Raised when an input to ``motion_digest`` violates the digest contract (exit 2)."""


def motion_digest(arrays: Mapping[str, Any], *, model_sha256: str, joint_names: Sequence[str],
                  rate_hz: int = 600) -> str:
    """``motion-digest/2``: header (model hash, joint names, rate) plus every array, little-endian,
    ``-0.0`` normalized to ``+0.0``, ``<U32`` names only, length-prefixed so member boundaries are unambiguous.
    ``arrays`` must not contain ``header_json``."""
    import numpy as np

    if not isinstance(arrays, Mapping):
        raise DigestError("arrays must be a mapping")
    if not (isinstance(model_sha256, str) and HEX64_RE.fullmatch(model_sha256)):
        raise DigestError("model_sha256 must be 64 hex")
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, int) or rate_hz <= 0:
        raise DigestError("rate_hz must be a positive integer")
    if (not isinstance(joint_names, Sequence)
            or isinstance(joint_names, (str, bytes, bytearray))
            or not all(isinstance(x, str) and x for x in joint_names)):
        raise DigestError("joint_names must be a sequence of non-empty strings")
    for name in arrays:
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name) or name == "header_json":
            raise DigestError("array name not allowed in a digest")

    h = hashlib.sha256()
    h.update(b"motion-digest/2\n")
    hdr = canonical_json({"model_sha256": model_sha256, "joint_names": list(joint_names), "rate_hz": rate_hz})
    h.update(len(hdr).to_bytes(8, "little") + hdr)
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        if a.dtype.kind in ("O", "V"):
            raise DigestError(f"{name}: object and void dtypes are not allowed in a digest")
        if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and sys.byteorder == "big"):
            a = a.astype(a.dtype.newbyteorder("<"))
        if a.dtype.kind == "f":
            if not np.all(np.isfinite(a)):
                raise DigestError(f"{name}: non-finite float values are not allowed in a digest")
            a = (a + np.asarray(0, dtype=a.dtype)).astype(a.dtype, copy=False)
        if a.dtype.kind == "U" and a.dtype != np.dtype("<U32"):
            raise DigestError(f"{name}: string arrays must be <U32")
        a = np.ascontiguousarray(a)
        raw = a.tobytes(order="C")
        h.update(name.encode("ascii") + b"\0" + a.dtype.str.encode("ascii") + b"\0"
                 + ",".join(map(str, a.shape)).encode("ascii") + b"\0")
        h.update(len(raw).to_bytes(8, "little") + raw)
    return h.hexdigest()


def iter_strings(obj: Any, path: tuple = ()) -> Iterator[tuple[tuple, str, bool]]:
    """Yield ``(path, string, is_key)`` for every string leaf and every mapping key."""
    if isinstance(obj, str):
        yield path, obj, False
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield path + (k,), str(k), True
            yield from iter_strings(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from iter_strings(v, path + (i,))
