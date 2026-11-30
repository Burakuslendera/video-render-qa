"""Generate crates/mjbx-io/tests/golden/check_golden.json: reference values for `mjbx check` from MuJoCo and physanim.

Run (repository root, a Python with numpy and mujoco):
    python -I modules/mjbx/tools/gen_check_golden.py

What the file holds and who produced each number:
  * `fk`      : a small MJCF model (angles in radians, a default class, a joint with ref and an off-centre
                anchor, two stacked hinges on one body), 24 poses and the site world position that
                `mujoco.mj_kinematics` gives for each (the same call physanim.verify uses). The Rust reader
                must match to 1e-9 m. `fk_degrees` is the same model written in MuJoCo's default unit.
  * `digest`  : `physanim.model.model_digest` of that model as JSON, and `digest_hash` of it. A second model
                moves one density by 1e-6 relative (the lesson behind gate X03); its hash and digest follow.
                The Rust code must reproduce both hashes from the JSON and tell the models apart.
Seeded and deterministic; the output is ASCII JSON.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "modules" / "physanim" / "src"))
from physanim import model as pm  # noqa: E402

OUT = ROOT / "modules" / "mjbx" / "crates" / "mjbx-io" / "tests" / "golden" / "check_golden.json"


def model_xml(radian=True, density=1000.0):
    k = 1.0 if radian else 180.0 / np.pi

    def a(x):  # angles in the file's unit
        return f"{x * k:.17g}"

    comp = '<compiler angle="radian"/>' if radian else ""
    return f"""<mujoco model="t">
  {comp}
  <default>
    <joint limited="true" damping="0.5"/>
    <geom type="capsule" size="0.03 0.1" density="{density!r}"/>
    <site size="0.01"/>
    <default class="big"><joint damping="2" range="{a(-1.0)} {a(1.0)}"/></default>
    <default class="tipsite"><site pos="0.1 0.2 0.3"/></default>
  </default>
  <worldbody>
    <body name="pelvis" pos="0 0 0.9">
      <joint name="root" type="free"/>
      <geom name="g0"/>
      <body name="thigh" pos="0.05 0.02 -0.1" quat="0.9238795325112867 0 0.3826834323650898 0">
        <joint name="hip" class="big" axis="0 1 0" pos="0 0 0.02"/>
        <geom name="g1"/>
        <body name="shank" pos="0 0 -0.4">
          <joint name="knee" range="{a(-1.0)} {a(1.0)}" ref="{a(0.5)}" axis="0 1 0"/>
          <geom name="g2"/>
          <body name="arm" pos="0 0.1 0.2">
            <joint name="elbow" range="{a(-1.5)} {a(1.5)}" axis="1 0 0" pos="0.01 0 0"/>
            <joint name="wrist" range="{a(-1.2)} {a(1.2)}" axis="0 0.6 0.8"/>
            <geom name="g3"/>
            <site name="tip" class="tipsite"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def poses(m, n, rng):
    hinges = [m.joint(i).name for i in range(1, m.njnt)]
    rows = []
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        rows.append({
            "root_pos": [float(x) for x in rng.uniform(-1, 1, 3)],
            "root_quat": [float(x) for x in q],
            "hinges": {h: float(rng.uniform(-0.9, 0.9)) for h in hinges},
        })
    return rows


def fk(m, pose):
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = pose["root_pos"]
    d.qpos[3:7] = pose["root_quat"]
    for name, v in pose["hinges"].items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = v
    mujoco.mj_kinematics(m, d)
    return [float(x) for x in d.site_xpos[m.site("tip").id]]


def build():
    rng = np.random.default_rng(20261130)
    out = {"format": "mjbx-check-golden", "rev": 1, "mujoco": str(mujoco.__version__), "fk_tolerance_m": 1e-9}
    for key, radian in (("fk", True), ("fk_degrees", False)):
        xml = model_xml(radian)
        m = mujoco.MjModel.from_xml_string(xml)
        ps = poses(m, 24, rng)
        out[key] = {"xml": xml, "site": "tip", "poses": ps, "site_world": [fk(m, p) for p in ps]}
    xml = model_xml(True)
    m = mujoco.MjModel.from_xml_string(xml)
    xml2 = model_xml(True, density=1000.0 * (1 + 1e-6))
    m2 = mujoco.MjModel.from_xml_string(xml2)
    out["digest"] = {
        "xml": xml, "hash": pm.digest_hash(m), "digest": json.loads(pm.digest_to_json(pm.model_digest(m))),
        "xml_moved": xml2, "hash_moved": pm.digest_hash(m2),
        "digest_moved": json.loads(pm.digest_to_json(pm.model_digest(m2))),
        "compare_moved_ok": pm.compare_digests(pm.model_digest(m), pm.model_digest(m2))["ok"],
    }
    return out


if __name__ == "__main__":
    doc = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=True) + "\n", encoding="ascii")
    print("wrote", OUT, OUT.stat().st_size, "bytes; moved-mass digests compare ok:", doc["digest"]["compare_moved_ok"])
