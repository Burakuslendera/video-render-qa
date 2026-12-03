import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

import toy_model  # noqa: E402
from helpers import pose_table  # noqa: E402
from physanim.clip import ClipError  # noqa: E402
from physanim.model import (DIGEST_ATOL, ModelError, canonical_quats, check_to_xml_equals_compile,  # noqa: E402
                            check_xml_matches_model, clip_from_qpos, clip_qpos, compare_digests, digest_from_json,
                            digest_hash, digest_to_json, dump_rig, layout, load_model, model_digest)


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

# awkward decimals so that the limited precision of to_xml actually shows
_XML = toy_model.xml().replace('mass="10"', 'mass="10.123456789012"').replace(
    'size="0.08" mass="15"', 'size="0.0812345678901" mass="15.987654321098"')
_BASE = toy_model.xml()
_FLOOR = '<geom name="floor" type="plane" size="5 5 0.1"/>'
_SPINE = '<joint name="spine" axis="0 1 0"'


def _floor(attrs):
    return ('replace', _FLOOR, f'<geom name="floor" type="plane" size="5 5 0.1" {attrs}/>')


# the 20 mutations from the independent audit of PR #26: every one must FAIL (before the fix 19 of 20 passed)
_MUTATIONS = {
    "floor solref": _floor('solref="0.005 1"'),
    "floor solimp": _floor('solimp="0.8 0.9 0.01"'),
    "floor margin": _floor('margin="0.01"'),
    "floor gap": _floor('margin="0.01" gap="0.005"'),
    "floor condim": _floor('condim="6"'),
    "floor priority": _floor('priority="2"'),
    "timestep": ('replace', 'timestep="0.002"', 'timestep="0.001"'),
    "integrator": ('replace', 'timestep="0.002"', 'timestep="0.002" integrator="implicitfast"'),
    "gravity": ('replace', 'gravity="0 0 -9.81"', 'gravity="0 0 -9.80665"'),
    "ctrlrange": ('replace', 'ctrlrange="-200 200"', 'ctrlrange="-150 150"'),
    "gear": ('replace', '<motor name="m_spine" joint="spine"', '<motor name="m_spine" joint="spine" gear="2"'),
    "damping": ('replace', _SPINE, _SPINE + ' damping="5"'),
    "armature": ('replace', _SPINE, _SPINE + ' armature="0.1"'),
    "stiffness": ('replace', _SPINE, _SPINE + ' stiffness="50"'),
    "joint solreflimit": ('replace', _SPINE, _SPINE + ' solreflimit="0.05 1"'),
    "extra actuator": ('replace', "</actuator>", '<motor name="extra" joint="spine"/>\n</actuator>'),
    "equality weld": ('replace', "</actuator>", '</actuator><equality><weld body1="prop"/></equality>'),
    "site moved": ('replace', '<site name="tip" pos="0.42 0 0"/>', '<site name="tip" pos="0.5 0 0"/>'),
    "default class friction": ('replace', '<compiler angle="radian"/>',
                               '<compiler angle="radian"/><default><geom friction="0.5 0.01 0.001"/></default>'),
    "default class solref": ('replace', '<compiler angle="radian"/>',
                             '<compiler angle="radian"/><default><geom solref="0.01 1"/></default>'),
}


def _mutate(spec):
    _, old, new = spec
    assert old in _BASE, old
    return _BASE.replace(old, new, 1)


# the option fields of issue #33 item 1: each silently PASSED before A2 (equal hash, ok comparison)
_OPT = 'timestep="0.002"'
_OPTION_MUTATIONS = {
    "impratio": ('replace', _OPT, _OPT + ' impratio="10"'),
    "noslip_iterations": ('replace', _OPT, _OPT + ' noslip_iterations="5"'),
    "iterations": ('replace', _OPT, _OPT + ' iterations="7"'),
    "tolerance": ('replace', _OPT, _OPT + ' tolerance="1e-6"'),
    "solver": ('replace', _OPT, _OPT + ' solver="CG"'),
    "flag override": ('replace', '<option timestep="0.002" gravity="0 0 -9.81"/>',
                      '<option timestep="0.002" gravity="0 0 -9.81"><flag override="enable"/></option>'),
    "o_solref": ('replace', _OPT, _OPT + ' o_solref="0.05 1"'),
    "o_solimp": ('replace', _OPT, _OPT + ' o_solimp="0.5 0.6 0.01 0.5 2"'),
    "o_margin": ('replace', _OPT, _OPT + ' o_margin="0.01"'),
    "density": ('replace', _OPT, _OPT + ' density="1.2"'),
    "wind": ('replace', _OPT, _OPT + ' wind="1 0 0"'),
}


@pytest.mark.parametrize("name", list(_OPTION_MUTATIONS))
def test_option_mutation_fails(name):
    ref = mujoco.MjModel.from_xml_string(_BASE)
    xml = _mutate(_OPTION_MUTATIONS[name])
    r = check_xml_matches_model(xml, ref)
    assert not r["ok"], f"{name}: silent PASS"
    assert digest_hash(ref) != digest_hash(mujoco.MjModel.from_xml_string(xml))


def test_every_numeric_option_field_is_in_the_digest():
    """A future MuJoCo option field must be added to the digest or listed here as not covered on purpose."""
    from physanim import model as M
    m = mujoco.MjModel.from_xml_string(_BASE)
    covered = set(M._OPT_FLOATS) | set(M._OPT_EXACT)
    fields = {n for n in dir(m.opt) if not n.startswith("_") and not callable(getattr(m.opt, n))}
    assert fields - covered == set(), f"mjOption fields missing from the digest: {sorted(fields - covered)}"


def test_digest_json_rejects_nan_and_inf_tokens_in_both_directions():
    dg = model_digest(mujoco.MjModel.from_xml_string(_BASE))
    for bad in (float("nan"), float("inf"), -float("inf")):
        d2 = digest_from_json(digest_to_json(dg))
        d2["floats"]["opt_impratio"] = np.array(bad)
        with pytest.raises(ModelError):
            digest_to_json(d2)
    text = digest_to_json(dg).replace('"data": [0.002]', '"data": [NaN]')
    assert "NaN" in text
    with pytest.raises(ModelError, match="NaN"):
        digest_from_json(text)


def test_mujoco_version_mismatch_is_a_warning_not_a_failure():
    a = model_digest(mujoco.MjModel.from_xml_string(_BASE))
    b = digest_from_json(digest_to_json(a))
    assert compare_digests(a, b)["warnings"] == []
    b["mujoco"] = "0.0.0"
    r = compare_digests(a, b)
    assert r["ok"] and len(r["warnings"]) == 1 and "0.0.0" in r["warnings"][0]


def test_there_are_20_mutations():
    assert len(_MUTATIONS) == 20


@pytest.mark.parametrize("name", list(_MUTATIONS))
def test_mutation_fails(name):
    ref = mujoco.MjModel.from_xml_string(_BASE)
    xml = _mutate(_MUTATIONS[name])
    r = check_xml_matches_model(xml, ref)
    assert not r["ok"], f"{name}: silent PASS"
    assert digest_hash(ref) != digest_hash(mujoco.MjModel.from_xml_string(xml))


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


def test_to_xml_loses_timestep_and_solref():
    """What the audit measured on the studio player: DT = 1/600 and FOOT_SOLREF lose digits in to_xml."""
    xml = _BASE.replace('timestep="0.002"', f'timestep="{1.0 / 600.0!r}"').replace(
        _FLOOR, f'<geom name="floor" type="plane" size="5 5 0.1" solref="{0.00512345678901!r} 1" priority="1"/>')
    r = check_to_xml_equals_compile(mujoco.MjSpec.from_string(xml))
    assert not r["ok"]
    assert r["fields"]["opt_timestep"] > 0 and r["fields"]["geom_solref"] > 0
    assert any(f.startswith("opt_timestep") for f in r["failures"])
    assert any(f.startswith("geom_solref") for f in r["failures"])


def test_to_xml_roundtrip_exact_values_pass():
    # the default arm quaternion is a rounded (non-unit) one that to_xml normalises: a real 5e-7 difference,
    # so the exact-value case uses the identity rotation
    r = check_to_xml_equals_compile(mujoco.MjSpec.from_string(toy_model.xml(arm_quat="1 0 0 0")))
    assert r["ok"], r["failures"]
    assert max(r["fields"].values()) <= 1e-9


def test_mass_perturbation_1e6_fails():
    ref = mujoco.MjModel.from_xml_string(_BASE)
    ok = check_xml_matches_model(_BASE, ref)
    assert ok["ok"] and ok["fields"]["body_mass"] == 0.0
    bad = check_xml_matches_model(_BASE.replace('mass="10"', 'mass="10.000001"'), ref)
    assert not bad["ok"] and bad["fields"]["body_mass"] == pytest.approx(1e-6, rel=1e-3)


@pytest.mark.parametrize("old,new,field", [
    ('range="0 2.5"', 'range="0 2.5000001"', "jnt_range"),
    ('size="0.05" mass="5"', 'size="0.0500001" mass="5"', "geom_size"),
    ('pos="0 0 0.1"', 'pos="0 0 0.1000001"', "body_pos"),
])
def test_other_fields_detected(old, new, field):
    ref = mujoco.MjModel.from_xml_string(_BASE)
    r = check_xml_matches_model(_BASE.replace(old, new, 1), ref)
    assert not r["ok"] and r["fields"][field] > 1e-9


def test_structure_change_fails():
    ref = mujoco.MjModel.from_xml_string(_BASE)
    r = check_xml_matches_model(_BASE.replace('<geom name="badge"', '<geom name="badge2"'), ref)
    assert not r["ok"] and r["fields"]["names_geom"] == float("inf")


def test_relative_tolerance_catches_small_magnitudes():
    """diaginertia ~1e-4 changed by 1e-6 relative is ~1e-10 absolute: invisible to a pure absolute 1e-9."""
    x = ('<mujoco><worldbody><body name="b"><freejoint/><inertial pos="0 0 0" mass="1" '
         'diaginertia="{d} {d} {d}"/><geom size="0.1"/></body></worldbody></mujoco>')
    ref = mujoco.MjModel.from_xml_string(x.format(d="0.000123"))
    r = check_xml_matches_model(x.format(d=repr(0.000123 * (1 + 1e-6))), ref)
    assert r["fields"]["body_inertia"] < 1e-9 and not r["ok"]
    assert check_xml_matches_model(x.format(d=repr(0.000123 * (1 + 1e-10))), ref)["ok"]


def test_quaternion_sign_is_not_a_difference():
    m = mujoco.MjModel.from_xml_string(_BASE)
    xq = _BASE.replace('quat="0.9238795 0 0 0.3826834"', 'quat="-0.9238795 0 0 -0.3826834"')
    m2 = mujoco.MjModel.from_xml_string(xq)
    assert compare_digests(model_digest(m), model_digest(m2))["ok"]
    assert digest_hash(m) == digest_hash(m2)
    a, b = model_digest(m), model_digest(m)
    b["floats"]["body_quat"] = -b["floats"]["body_quat"]
    assert compare_digests(a, b)["ok"]


def test_free_joint_qpos0_quaternion_sign():
    ref = mujoco.MjModel.from_xml_string(_BASE)
    xml = _BASE.replace('<body name="pelvis" pos="0 0 0.86">', '<body name="pelvis" pos="0 0 0.86" quat="-1 0 0 0">')
    assert xml != _BASE
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.qpos0[3] == -1.0 or m.qpos0[3] == 1.0
    assert canonical_quats(m.qpos0[3:7])[0] == 1.0
    r = compare_digests(model_digest(ref), model_digest(m))
    assert r["ok"], r["failures"]
    assert digest_hash(ref) == digest_hash(m)


def test_json_round_trip_and_stored_hash():
    m = mujoco.MjModel.from_xml_string(_XML)
    dg = model_digest(m)
    assert dg["format"] == "physanim-model-digest" and dg["rev"] == 1 and dg["mujoco"] == mujoco.__version__
    text = digest_to_json(dg)
    back = digest_from_json(text)
    assert compare_digests(dg, back)["ok"] and all(v == 0.0 for v in compare_digests(dg, back)["fields"].values())
    assert digest_hash(back) == digest_hash(m)
    with pytest.raises(ModelError):
        digest_from_json('{"format": "other"}')


def test_missing_and_extra_fields_are_failures_not_errors():
    dg = model_digest(mujoco.MjModel.from_xml_string(_BASE))
    back = digest_from_json(digest_to_json(dg))
    del back["floats"]["body_mass"]
    back["exact"]["bogus"] = np.array([1])
    back["names"].pop("site")
    r = compare_digests(dg, back)
    assert not r["ok"]
    assert r["fields"]["body_mass"] == float("inf") and r["fields"]["bogus"] == float("inf")
    assert r["fields"]["names_site"] == float("inf")
    r2 = compare_digests(dg, {})                      # empty document: failures, no exception
    assert not r2["ok"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_fail(bad):
    dg = model_digest(mujoco.MjModel.from_xml_string(_BASE))
    other = digest_from_json(digest_to_json(dg))
    other["floats"]["body_mass"][1] = bad
    r = compare_digests(dg, other)
    assert not r["ok"] and r["fields"]["body_mass"] == float("inf")
    r = compare_digests(other, other)                 # identical non-finite on both sides is still a FAIL
    assert not r["ok"]
    with pytest.raises(ModelError, match="non-finite"):  # NaN/inf tokens are not JSON: never written
        digest_to_json(other)


@pytest.mark.parametrize("tok", ["Infinity", "-Infinity", "NaN"])
def test_digest_from_json_rejects_every_non_finite_token(tok):
    text = digest_to_json(model_digest(mujoco.MjModel.from_xml_string(_BASE))).replace('"data": [0.002]', f'"data": [{tok}]')
    assert tok in text
    with pytest.raises(ModelError):
        digest_from_json(text)


def test_digest_from_json_rejects_an_overflowing_literal():
    text = digest_to_json(model_digest(mujoco.MjModel.from_xml_string(_BASE))).replace('"data": [0.002]', '"data": [1e999]')
    with pytest.raises(ModelError, match="not finite"):
        digest_from_json(text)
