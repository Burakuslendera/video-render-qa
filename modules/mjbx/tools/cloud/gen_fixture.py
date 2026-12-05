"""Fixture for smoke.sh: the D7 toy rig and its 600 Hz motion (24 scene frames at 30 fps, 480 ticks), built as
modules/mjbx/blender/tests/test_d7_adaptive.py::_make600 builds them. Needs MuJoCo and numpy (the dev venv);
no private data. The repo root is found from this file's location.

usage: python -I gen_fixture.py <out_dir>        # writes <out_dir>/rig.json and <out_dir>/in/probe.npz
"""
import json
import sys
from pathlib import Path

repo, out = Path(__file__).resolve().parents[4], Path(sys.argv[1])
for p in (repo / "modules" / "physanim" / "src", repo / "modules" / "physanim" / "tests", repo / "python" / "src"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import toy_model  # noqa: E402
from helpers import pose_table  # noqa: E402
from physanim.clip import save_clip  # noqa: E402
from physanim.model import clip_from_qpos, dump_rig, load_model  # noqa: E402

TICKS_PER_FRAME, FRAMES = 20, 24


def motion600(m, n=FRAMES * TICKS_PER_FRAME):
    t = np.arange(n) / 600.0
    Q = pose_table(m, n, shoulder=np.linspace(-1.2, 1.4, n), spine=0.3 * np.sin(4 * t),
                   hip_pitch_r=0.5 * np.sin(5 * t), hip_roll_r=0.2 * t, knee_r=0.8 * t, ankle_l=-0.3 * t)
    Q[:, 0] = 0.4 * t
    Q[:, 2] += 0.05 * np.sin(6 * t)
    yaw = 1.5 * t
    Q[:, 3], Q[:, 4], Q[:, 6] = np.cos(yaw / 2), 0.05 * np.sin(yaw), np.sin(yaw / 2)
    Q[:, 3:7] /= np.linalg.norm(Q[:, 3:7], axis=1, keepdims=True)
    return Q


m = load_model(toy_model.xml())
out.mkdir(parents=True, exist_ok=True)
(out / "rig.json").write_text(json.dumps(dump_rig(m, source="toy")), encoding="utf-8")
npz, js = save_clip(out / "in" / "probe.npz", clip_from_qpos(m, motion600(m), 600.0, site="tip"), {"site": "tip"})
print("wrote", out / "rig.json", npz, js)
