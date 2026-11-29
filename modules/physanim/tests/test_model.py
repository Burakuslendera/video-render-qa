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
    assert c["site_world"].shape == (5, 3) and np.isfinite(c["site_pos"]).all()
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


# --- model_digest (C4) ---
import toy_model  # noqa: E402
from physanim.model import (DIGEST_TOL, check_to_xml_equals_compile, check_xml_matches_model,  # noqa: E402
                            compare_digests, digest_hash, model_digest)

# awkward decimals so that the limited precision of to_xml actually shows
_XML = toy_model.xml().replace('mass="10"', 'mass="10.123456789012"').replace(
    'size="0.08" mass="15"', 'size="0.0812345678901" mass="15.987654321098"')


def test_digest_self_equal_and_stable():
    m = mujoco.MjModel.from_xml_string(_XML)
    r = compare_digests(model_digest(m), model_digest(mujoco.MjModel.from_xml_string(_XML)))
    assert r["ok"] and all(v == 0.0 for v in r["fields"].values())
    assert digest_hash(m) == digest_hash(mujoco.MjModel.from_xml_string(_XML))
    other = mujoco.MjModel.from_xml_string(_XML.replace('range="0 2.5"', 'range="0 2.4"'))
    assert digest_hash(m) != digest_hash(other)


def test_to_xml_roundtrip_is_not_compile():
    """The lesson: to_xml then compile differs from a direct compile by far more than 1e-9; reported per field."""
    r = check_to_xml_equals_compile(mujoco.MjSpec.from_string(_XML))
    assert not r["ok"]
    assert 1e-9 < r["fields"]["body_mass"] < 1e-3
    assert any(f.startswith("body_mass") for f in r["failures"])
    assert r["fields"]["body_parentid"] == 0.0


def test_to_xml_roundtrip_exact_values_pass():
    # the default arm quaternion is a rounded (non-unit) one that to_xml normalises: a real 5e-7 difference,
    # so the exact-value case uses the identity rotation
    r = check_to_xml_equals_compile(mujoco.MjSpec.from_string(toy_model.xml(arm_quat="1 0 0 0")))
    assert r["ok"], r["failures"]
    assert max(r["fields"].values()) <= DIGEST_TOL


def test_mass_perturbation_1e6_fails():
    ref = mujoco.MjModel.from_xml_string(toy_model.xml())
    ok = check_xml_matches_model(toy_model.xml(), ref)
    assert ok["ok"] and ok["fields"]["body_mass"] == 0.0
    bad = check_xml_matches_model(toy_model.xml().replace('mass="10"', 'mass="10.000001"'), ref)
    assert not bad["ok"] and bad["fields"]["body_mass"] == pytest.approx(1e-6, rel=1e-3)


@pytest.mark.parametrize("old,new,field", [
    ('range="0 2.5"', 'range="0 2.5000001"', "jnt_range"),
    ('size="0.05" mass="5"', 'size="0.0500001" mass="5"', "geom_size"),
    ('pos="0 0 0.1"', 'pos="0 0 0.1000001"', "body_pos"),
])
def test_other_fields_detected(old, new, field):
    ref = mujoco.MjModel.from_xml_string(toy_model.xml())
    r = check_xml_matches_model(toy_model.xml().replace(old, new, 1), ref)
    assert not r["ok"] and r["fields"][field] > 1e-9


def test_structure_change_fails():
    ref = mujoco.MjModel.from_xml_string(toy_model.xml())
    r = check_xml_matches_model(toy_model.xml().replace('<geom name="badge"', '<geom name="badge2"'), ref)
    assert not r["ok"] and r["fields"]["names_geom"] == float("inf")


def test_quaternion_sign_is_not_a_difference():
    m = mujoco.MjModel.from_xml_string(toy_model.xml())
    a, b = model_digest(m), model_digest(m)
    b["floats"]["body_quat"] = -b["floats"]["body_quat"]
    assert compare_digests(a, b)["ok"]
