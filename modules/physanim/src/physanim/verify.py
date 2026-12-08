"""Round-trip check of a clip against MuJoCo forward kinematics.

For every frame the clip's root and ``q_<joint>`` values are put on the model and ``mj_kinematics`` is run.
Compared with the clip:

* ``site_world`` (if present): the contact site position per frame (as exported, e.g. by Blender);
* ``site_pos`` at ``contact_frame``: the contact site in the root frame;
* ``qpos`` (if present): the stored qpos table against the named arrays;
* joint ranges: samples outside a limited hinge's range are counted;
* an optional key table (``{"qpos": [[...], ...]}``, the input the clip was made from).
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from . import __version__
from .clip import load_clip, root_local, validate
from .model import clip_qpos, layout

# threshold-source: M (FK round-trip site position tolerance in mm across Blender/MuJoCo export)
DEFAULT_TOL_MM = 1.0


def verify(m: mujoco.MjModel, clip, *, site: str | None = None, keys=None, tol_mm: float = DEFAULT_TOL_MM,
           range_tol: float = 1e-6) -> dict:  # threshold-source: S (provisional, agent-set 2026-12-07, pending owner label; joint range violation tolerance in radians)
    problems = validate({k: v for k, v in clip.items() if not k.startswith("_")})
    meta = clip.get("_meta", {}) or {}
    site = site or meta.get("site") or None          # no default: without a site only joints are checked
    lay = layout(m)
    Q, missing = clip_qpos(m, clip)
    n = len(Q)
    d = mujoco.MjData(m)
    out_of_range = {}
    for name in lay.hinges:
        j = m.joint(name).id
        if not m.jnt_limited[j]:
            continue
        lo, hi = m.jnt_range[j]
        v = Q[:, lay.qposadr[name]]
        c = int(((v < lo - range_tol) | (v > hi + range_tol)).sum())
        if c:
            out_of_range[name] = c
    rep = dict(tool="physanim.verify", version=__version__,
               clip=meta.get("name") or Path(str(clip.get("_path", "clip"))).stem, frames=n, site=site,
               format_problems=problems, missing_joints=missing, joints_out_of_range=out_of_range)
    checks = {}
    sid = m.site(site).id if site else None
    if sid is not None:
        fw = np.zeros((n, 3))
        for i in range(n):
            d.qpos[:] = Q[i]
            mujoco.mj_kinematics(m, d)
            fw[i] = d.site_xpos[sid]
        if "site_world" in clip:
            err = np.linalg.norm(fw - np.asarray(clip["site_world"], float), axis=1) * 1000
            rep["site_world_err_max_mm"] = round(float(err.max()), 4)
            rep["site_world_err_mean_mm"] = round(float(err.mean()), 4)
            checks["site_world_err_max_mm"] = rep["site_world_err_max_mm"] <= tol_mm
        cf = int(np.asarray(clip["contact_frame"]))
        if cf >= 0 and np.isnan(np.asarray(clip["site_pos"], float)).all():
            rep["site_pos_skipped"] = (f"site_pos is NaN in the clip (no site was exported), so the contact-frame "
                                       f"position of site '{site}' is not checked")
        elif cf >= 0:
            loc = root_local(Q[cf, 0:3], Q[cf, 3:7], fw[cf])
            e = float(np.linalg.norm(loc - np.asarray(clip["site_pos"], float))) * 1000
            rep["site_pos_err_mm"] = round(e, 4)
            checks["site_pos_err_mm"] = e <= tol_mm
    if "qpos" in clip:
        Z = np.array(clip["qpos"], float)
        if Z.shape == Q.shape:
            Z[:, 3:7] *= np.sign(np.sum(Z[:, 3:7] * Q[:, 3:7], axis=1))[:, None]
            rep["qpos_vs_named_max"] = float(np.abs(Z - Q).max())
            checks["qpos_vs_named_max"] = rep["qpos_vs_named_max"] <= 1e-6
        else:
            rep["qpos_vs_named_max"] = None
            checks["qpos_vs_named_max"] = False
    if keys is not None:
        K = np.asarray(keys["qpos"] if isinstance(keys, dict) else keys, float)
        if K.shape == Q.shape:
            Zq = Q.copy()
            Zq[:, 3:7] *= np.sign(np.sum(K[:, 3:7] * Zq[:, 3:7], axis=1))[:, None]
            rep["keys_vs_clip_qpos_max"] = float(np.abs(K - Zq).max())
            checks["keys_vs_clip_qpos_max"] = rep["keys_vs_clip_qpos_max"] <= 1e-4
        else:
            rep["keys_vs_clip_qpos_max"] = None
            checks["keys_vs_clip_qpos_max"] = False
    checks["format"] = not problems
    checks["joints_in_range"] = not out_of_range
    rep["tolerance_mm"] = tol_mm
    rep["checks"] = checks
    rep["result"] = "PASS" if all(checks.values()) else "FAIL"
    return rep


def verify_files(model_path, clip_path, *, site=None, keys_path=None, tol_mm=DEFAULT_TOL_MM) -> dict:
    from .model import load_model
    keys = json.loads(Path(keys_path).read_text(encoding="utf-8")) if keys_path else None
    return verify(load_model(model_path), load_clip(clip_path), site=site, keys=keys, tol_mm=tol_mm)
