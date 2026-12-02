"""Minimal ``motion-l1/1`` reader and validator used by ``add`` (gate AR14) and the digest check (AR10).

It checks the member table of the format (names, dtypes, shapes, finiteness, strictly increasing ticks,
unit root quaternion, hemisphere continuity, header fields, contact names). Messages name the member and
the rule, never values. The full reader and writer (including resampling) belong to package A2.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .ids import HEX64_RE, motion_digest

REQUIRED = ("t_tick", "qpos", "qvel", "header_json")
OPTIONAL = ("ctrl", "act_force", "contact_flags", "contact_names")
NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
DIGEST_REV = 2


class L1Invalid(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class L1Info:
    arrays: dict            # every member except header_json
    header: dict
    tick_start: int
    tick_count: int
    nq: int
    nv: int
    qvel_dtype: str
    digest: str


def load_l1(path: Path) -> L1Info:
    errs: list[str] = []
    try:
        z = np.load(path, allow_pickle=False)
        names = list(z.files)
        arrays = {n: z[n] for n in names}
    except Exception as e:                        # corrupt zip, pickle refused, missing file
        raise L1Invalid([f"not a readable npz ({type(e).__name__})"]) from None
    for n in arrays:
        if n not in REQUIRED and n not in OPTIONAL:
            errs.append(f"{n}: member is not part of motion-l1/1")
    for n in REQUIRED:
        if n not in arrays:
            errs.append(f"{n}: required member is missing")
    if errs:
        raise L1Invalid(errs)
    # header
    try:
        hdr = json.loads(bytes(arrays["header_json"].astype(np.uint8).tolist()).decode("ascii"))
    except Exception:
        raise L1Invalid(["header_json: not ASCII JSON"]) from None
    if arrays["header_json"].dtype != np.uint8 or arrays["header_json"].ndim != 1:
        errs.append("header_json: must be a 1-D uint8 array")
    if not isinstance(hdr, dict):
        raise L1Invalid(["header_json: not an object"])
    want = {"format", "rev", "rate_hz", "joint_names", "root", "model_sha256", "synthetic"}
    if set(hdr) != want:
        errs.append("header_json: keys are not the motion-l1/1 header keys")
    if hdr.get("format") != "motion-l1" or hdr.get("rev") != 1:
        errs.append("header_json: format/rev must be motion-l1 / 1")
    if hdr.get("rate_hz") != 600 or isinstance(hdr.get("rate_hz"), bool):
        errs.append("header_json: rate_hz must be 600")
    jn = hdr.get("joint_names")
    if not (isinstance(jn, list) and all(isinstance(x, str) and x for x in jn) and len(set(jn)) == len(jn)):
        errs.append("header_json: joint_names must be unique non-empty strings")
    if hdr.get("root") != "free":
        errs.append("header_json: root must be 'free'")
    if not (isinstance(hdr.get("model_sha256"), str) and HEX64_RE.fullmatch(hdr["model_sha256"])):
        errs.append("header_json: model_sha256 must be 64 hex")
    if not isinstance(hdr.get("synthetic"), bool):
        errs.append("header_json: synthetic must be a boolean")
    # arrays
    t, q, v = arrays["t_tick"], arrays["qpos"], arrays["qvel"]
    n = 0
    if t.dtype != np.int64 or t.ndim != 1 or t.shape[0] < 2:
        errs.append("t_tick: must be int64, 1-D, at least 2 samples")
    else:
        n = t.shape[0]
        if not np.all(np.diff(t) > 0):
            errs.append("t_tick: must be strictly increasing")
    nq = nv = 0
    if q.dtype != np.float64 or q.ndim != 2 or (n and q.shape[0] != n) or q.shape[1] < 7:
        errs.append("qpos: must be float64 (n, nq) with nq >= 7")
    else:
        nq = q.shape[1]
        if not np.all(np.isfinite(q)):
            errs.append("qpos: must be finite")
        else:
            quat = q[:, 3:7]
            if np.max(np.abs(np.linalg.norm(quat, axis=1) - 1.0)) > 1e-6:
                errs.append("qpos: root quaternion must be unit length (1e-6)")
            elif n > 1 and np.any(np.sum(quat[1:] * quat[:-1], axis=1) < 0):
                errs.append("qpos: root quaternion flips hemisphere between samples")
    if v.dtype not in (np.float32, np.float64) or v.ndim != 2 or (n and v.shape[0] != n):
        errs.append("qvel: must be float32 or float64 (n, nv)")
    else:
        nv = v.shape[1]
        if nq and nv != nq - 1:
            errs.append("qvel: nv must equal nq - 1")
        if not np.all(np.isfinite(v)):
            errs.append("qvel: must be finite")
    nu = None
    for name in ("ctrl", "act_force"):
        if name in arrays:
            a = arrays[name]
            if a.dtype not in (np.float32, np.float64) or a.ndim != 2 or (n and a.shape[0] != n):
                errs.append(f"{name}: must be float32 or float64 (n, nu)")
            elif not np.all(np.isfinite(a)):
                errs.append(f"{name}: must be finite")
            elif nu is not None and a.shape[1] != nu:
                errs.append(f"{name}: width differs from the other actuator array")
            else:
                nu = a.shape[1]
    if ("contact_flags" in arrays) != ("contact_names" in arrays):
        errs.append("contact_flags and contact_names must come together")
    elif "contact_flags" in arrays:
        cf, cn = arrays["contact_flags"], arrays["contact_names"]
        if cf.dtype != np.bool_ or cf.ndim != 2 or (n and cf.shape[0] != n):
            errs.append("contact_flags: must be bool (n, F)")
        if cn.dtype != np.dtype("<U32") or cn.ndim != 1 or (cf.ndim == 2 and cn.shape[0] != cf.shape[1]):
            errs.append("contact_names: must be <U32 (F,)")
        else:
            names = [str(x) for x in cn]
            if any(not NAME_RE.fullmatch(x) for x in names) or len(set(names)) != len(names):
                errs.append("contact_names: must be unique [a-z][a-z0-9_]* names")
    if errs:
        raise L1Invalid(errs)
    body = {k: a for k, a in arrays.items() if k != "header_json"}
    dig = motion_digest(body, model_sha256=hdr["model_sha256"], joint_names=hdr["joint_names"], rate_hz=600)
    return L1Info(arrays=body, header=hdr, tick_start=int(t[0]), tick_count=int(n), nq=int(nq), nv=int(nv),
                  qvel_dtype=str(v.dtype), digest=dig)
