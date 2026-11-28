import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from helpers import pose_table  # noqa: E402
from physanim.clip import ClipError  # noqa: E402
from physanim.model import ModelError, clip_from_qpos, clip_qpos, dump_rig, layout, load_model  # noqa: E402


def test_layout(model):
    lay = layout(model)
    assert model.body(lay.root_body).name == "pelvis"
    assert lay.hinges[:2] == ("spine", "shoulder")
    assert len(lay.hinges) == 10
    assert lay.qposadr["spine"] == 7


def test_layout_rejects_other_joints():
    with pytest.raises(ModelError):
        layout(load_model('<mujoco><worldbody><body><joint type="slide"/><geom size="0.1"/></body></worldbody></mujoco>'))
    with pytest.raises(ModelError):
        layout(load_model('<mujoco><worldbody><body><freejoint/><geom size="0.1"/>'
                          '<body><joint name="b" type="ball"/><geom size="0.1"/></body></body></worldbody></mujoco>'))


def test_clip_qpos_roundtrip(model):
    Q = pose_table(model, 5, spine=np.linspace(0, 0.3, 5), knee_r=0.4)
    c = clip_from_qpos(model, Q, 30.0, site="tip", contact_frame=2)
    Q2, missing = clip_qpos(model, c)
    np.testing.assert_allclose(Q2, Q)
    assert missing == []
    assert c["face_world"].shape == (5, 3) and np.isfinite(c["face_site_pos"]).all()
    del c["q_knee_r"]
    Q3, missing = clip_qpos(model, c)
    assert missing == ["knee_r"] and np.allclose(Q3[:, model.joint("knee_r").qposadr[0]], 0)
    c["q_nope"] = np.zeros(5)
    with pytest.raises(ClipError):
        clip_qpos(model, c)


def test_dump_rig(model):
    rig = dump_rig(model, source="toy")
    assert rig["root_body"] == "pelvis" and rig["nq"] == model.nq
    names = [b["name"] for b in rig["bodies"]]
    assert "prop" not in names and names[0] == "pelvis"
    assert rig["bodies"][0]["parent"] is None
    assert {g["name"] for g in rig["geoms"]}.isdisjoint({"floor", "prop_geom"})
    j = {x["name"]: x for x in rig["joints"]}
    assert j["root"]["type"] == "free" and j["shoulder"]["type"] == "hinge"
    # the arm body is rotated 45 deg about z: the rest axis is the local y axis rotated
    np.testing.assert_allclose(j["shoulder"]["rest_axis"], [-np.sqrt(0.5), np.sqrt(0.5), 0], atol=1e-6)
    np.testing.assert_allclose(j["shoulder"]["rest_anchor"], [0, 0.15, 0.45], atol=1e-9)
    assert j["knee_r"]["range"] == [0.0, 2.5]
    site = next(s for s in rig["sites"] if s["name"] == "tip")
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    d.qpos[0:3] = 0
    mujoco.mj_kinematics(model, d)
    np.testing.assert_allclose(site["pos"], d.site_xpos[model.site("tip").id])
    assert all(len(g["rgba"]) == 4 for g in rig["geoms"])
    assert rig["qpos0"] == [float(x) for x in model.qpos0] and j["shoulder"]["qpos0"] == 0.0
    assert j["root"]["qpos0"] is None


def test_dump_rig_ref():
    import toy_model
    m = load_model(toy_model.xml(shoulder_joint_attrs='ref="0.5"'))
    j = {x["name"]: x for x in dump_rig(m)["joints"]}
    assert j["shoulder"]["qpos0"] == pytest.approx(0.5) and j["shoulder"]["range"] == [-3.0, 3.0]
