"""Generate crates/mjbx-io/tests/golden/fk_random_golden.json: random MJCF models and MuJoCo site positions.

Run (repository root, a Python with numpy and mujoco):
    python -I modules/mjbx/tools/gen_fk_random_golden.py

Eight random models use every construct the Rust reader claims to support: degrees and radians, nested default
classes, `childclass`, joint `pos`, `axis`, `ref` and `range` from classes, unnormalised body quaternions and
axes, one or two hinges per body, sites on the world body and with a class `pos`. Poses leave some hinges out
(MuJoCo holds them at `qpos0`). The site positions come from `mujoco.mj_kinematics`. The Rust reader must match
to 1e-9 m (`tests/check_x10_mjcf.rs`). Independent of `gen_check_golden.py` (other models, other structure).
Seeded and deterministic; the output is ASCII JSON.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "crates" / "mjbx-io" / "tests" / "golden" / "fk_random_golden.json"
POSES = 6


def f(x):
    return f"{x:.17g}"


def rand_model(rng, radian):
    k = 1.0 if radian else 180.0 / np.pi
    comp = '<compiler angle="radian"/>' if radian else '<compiler angle="degree"/>'
    lines = [f'<mujoco model="a">', comp, "<default>",
             f'  <joint limited="true" damping="0.1" range="{f(-2.0*k)} {f(2.0*k)}"/>',
             f'  <default class="c1"><joint axis="{f(rng.normal())} {f(rng.normal())} {f(rng.normal())}" '
             f'pos="{f(rng.normal()*0.05)} 0 {f(rng.normal()*0.05)}"/>',
             f'    <default class="c2"><joint ref="{f(0.3*k)}" range="{f(-1.2*k)} {f(1.1*k)}"/>'
             f'<site pos="0.01 0.02 0.03"/></default>',
             '  </default>',
             '</default>', "<worldbody>",
             '<site name="wsite" pos="0.3 0.2 0.1"/>']
    hinges = []
    depth = [0]
    counter = [0]

    def body(level, cls):
        counter[0] += 1
        bid = counter[0]
        p = rng.normal(size=3) * 0.2
        q = rng.normal(size=4) * rng.uniform(0.5, 2.0)  # unnormalised on purpose
        attrs = f'name="b{bid}" pos="{f(p[0])} {f(p[1])} {f(p[2])}" quat="{f(q[0])} {f(q[1])} {f(q[2])} {f(q[3])}"'
        child_cls = None
        if level == 1 and rng.uniform() < 0.7:
            child_cls = "c2"
            attrs += ' childclass="c2"'
        out = [f"<body {attrs}>"]
        if level == 0:
            out.append('<freejoint name="root"/>')
        else:
            for _ in range(int(rng.integers(1, 3))):
                name = f"j{len(hinges)}"
                ax = rng.normal(size=3) * rng.uniform(0.5, 3.0)
                jp = rng.normal(size=3) * 0.05
                choice = rng.uniform()
                if choice < 0.33:
                    j = f'<joint name="{name}" class="c1"/>'
                    ref = 0.0
                    eff_cls = "c1"
                elif choice < 0.66 and child_cls is None:
                    ref = float(rng.uniform(-0.5, 0.5))
                    j = (f'<joint name="{name}" axis="{f(ax[0])} {f(ax[1])} {f(ax[2])}" pos="{f(jp[0])} {f(jp[1])} {f(jp[2])}" '
                         f'ref="{f(ref*k)}" range="{f(-1.5*k)} {f(1.5*k)}"/>')
                    eff_cls = None
                else:
                    j = f'<joint name="{name}" axis="{f(ax[0])} {f(ax[1])} {f(ax[2])}"/>'
                    eff_cls = child_cls
                out.append(j)
                hinges.append(name)
        if rng.uniform() < 0.5 or level == 3:
            out.append(f'<site name="s{bid}" pos="{f(rng.normal()*0.1)} {f(rng.normal()*0.1)} {f(rng.normal()*0.1)}"/>')
        else:
            out.append(f'<site name="s{bid}"/>')  # pos from the class chain (c2 under childclass)
        out.append('<geom type="sphere" size="0.02"/>')
        if level < 3:
            for _ in range(int(rng.integers(1, 3))):
                out += body(level + 1, child_cls)
        out.append("</body>")
        return out

    lines += body(0, None)
    lines += ["</worldbody>", "</mujoco>"]
    return "\n".join(lines)


def fk_cases(rng):
    cases = []
    for i in range(8):
        radian = i % 2 == 0
        xml = rand_model(rng, radian)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        sites = [m.site(s).name for s in range(m.nsite)]
        hinges = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        model_info = {h: {"ref": float(m.qpos0[m.jnt_qposadr[m.joint(h).id]]),
                          "range": [float(x) for x in m.jnt_range[m.joint(h).id]] if m.jnt_limited[m.joint(h).id] else None}
                      for h in hinges}
        poses = []
        for _ in range(POSES):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            # some hinges left out of the pose: MuJoCo keeps them at qpos0 (= ref)
            pose = {"root_pos": [float(x) for x in rng.uniform(-1, 1, 3)], "root_quat": [float(x) for x in q],
                    "hinges": {h: float(rng.uniform(-1.4, 1.4)) for h in hinges if rng.uniform() < 0.85}}
            d.qpos[:] = m.qpos0
            d.qpos[0:3] = pose["root_pos"]
            d.qpos[3:7] = pose["root_quat"]
            for h, v in pose["hinges"].items():
                d.qpos[m.jnt_qposadr[m.joint(h).id]] = v
            mujoco.mj_kinematics(m, d)
            pose["site_world"] = {s: [float(x) for x in d.site_xpos[m.site(s).id]] for s in sites}
            poses.append(pose)
        cases.append({"xml": xml, "hinges": model_info, "poses": poses})
    return cases



def main():
    rng = np.random.default_rng(1201)
    doc = {"mujoco": mujoco.__version__, "fk": fk_cases(rng)}
    OUT.write_text(json.dumps(doc, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="ascii")
    print("wrote", OUT, "cases", len(doc["fk"]))


if __name__ == "__main__":
    main()
