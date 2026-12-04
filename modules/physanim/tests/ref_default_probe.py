"""Fixed input for the default-path proof of the reference backend switch (package D9).

``probe()`` runs the old code (``resample_free_root`` and ``feasibility.check``) on a small fixed clip and returns the
sha256 of the dense arrays and of the report JSON. The values in test_ref_backend_shadow.py were produced by running
this function against the unchanged ``main`` sources; the test runs it against the working tree.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

import toy_model
from helpers import clip, grounded, pose_table
from physanim.feasibility import CheckConfig, check
from physanim.model import load_model
from physanim.spline import resample_free_root


def fixed_clip(m, n=24):
    t = np.arange(n)
    Q = pose_table(m, n)
    from physanim.model import layout
    lay = layout(m)
    Q[:, lay.qposadr["knee_r"]] = 0.4 + 0.3 * np.sin(t / 3.0)
    Q[:, lay.qposadr["knee_l"]] = 0.5 + 0.2 * np.cos(t / 4.0)
    Q[:, lay.qposadr["shoulder"]] = 0.6 * np.sin(t / 5.0)
    Q[:, 0] = 0.02 * t
    return grounded(m, Q)


def report() -> dict:
    """The feasibility report of the fixed clip (rounded values, small)."""
    m = load_model(toy_model.xml())
    c = clip(m, fixed_clip(m))
    cfg = CheckConfig.from_dict(dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"], rate_hz=600))
    return check(m, c, cfg)


def dense():
    """The dense resample (``physanim.spline.Dense``) of the fixed clip: ts, q, v, a, key_index."""
    from physanim.model import clip_qpos, layout
    m = load_model(toy_model.xml())
    c = clip(m, fixed_clip(m))
    lay = layout(m)
    tk = np.asarray(c["t"], float)
    Qk, _ = clip_qpos(m, c, None)
    return resample_free_root(tk, Qk, 1.0 / 600.0, [lay.qposadr[h] for h in lay.hinges],
                              [lay.dofadr[h] for h in lay.hinges], m.nv, "not-a-knot", None)


def probe() -> dict:
    rep = report()
    d = dense()
    h = hashlib.sha256()
    for a in (d.ts, d.q, d.v, d.a, d.key_index):
        h.update(np.ascontiguousarray(a).tobytes())
    return {"dense_sha256": h.hexdigest(),
            "report_sha256": hashlib.sha256(json.dumps(rep, sort_keys=True, default=str).encode()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(probe()))
