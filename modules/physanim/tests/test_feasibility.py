import numpy as np
import pytest

pytest.importorskip("mujoco")

import toy_model  # noqa: E402
from helpers import clip, grounded, lowest_sole, pose_table  # noqa: E402
from physanim.feasibility import CheckConfig, check, judge  # noqa: E402
from physanim.model import load_model  # noqa: E402

CFG = dict(feet=toy_model.FEET, torque_skip=["hip", "knee", "ankle"])


def cfg(**kw):
    d = dict(CFG)
    d.update(kw)
    return CheckConfig.from_dict(d)


def test_standing_still_is_feasible(model):
    Q = grounded(model, pose_table(model, 30))
    rep = check(model, clip(model, Q), cfg())
    assert rep["result"] == "PASS", rep["checks"]
    assert rep["stance_fz_min_bw"] == pytest.approx(1.0, abs=1e-3)
    assert rep["stance_fz_max_bw"] == pytest.approx(1.0, abs=1e-3)
    assert rep["air_time_s"] == 0 and rep["air_force_resid_bw"] is None
    assert rep["cop_outside_mm_max"] == 0 and rep["cop_outside_t"] is None
    assert rep["flag_floating"] == [] and rep["penetration_mm"] == {}
    assert set(rep["torque_ratio"]) == {"spine", "shoulder"}
    # the arm is held horizontally: 2 kg at 0.2 m against a 100 N m motor
    assert rep["torque_ratio"]["shoulder"][0] == pytest.approx(2 * 9.81 * 0.2 / 100, rel=0.05)


def test_weak_motor_fails_torque_ratio():
    m = load_model(toy_model.xml(shoulder_limit=1.0))
    Q = grounded(m, pose_table(m, 10))
    rep = check(m, clip(m, Q), cfg())
    assert rep["result"] == "FAIL" and rep["failed"] == ["torque_ratio_max"]
    assert rep["torque_ratio_max"] == pytest.approx(3.92, rel=0.05)


def test_torque_limit_uses_gear_and_gain():
    """Joint torque limit = |ctrlrange| x gain x |gear| for a motor; forcerange x gear when force-limited."""
    for act, limit in [('<motor joint="shoulder" gear="4" ctrlrange="-1 1" ctrllimited="true"/>', 4.0),
                       ('<general joint="shoulder" gear="2" gainprm="3" ctrlrange="-1 1" ctrllimited="true"/>', 6.0),
                       ('<motor joint="shoulder" gear="5" ctrlrange="-100 100" ctrllimited="true" '
                        'forcerange="-2 2" forcelimited="true"/>', 10.0)]:
        m = load_model(toy_model.xml(shoulder_actuator=act))
        Q = grounded(m, pose_table(m, 10))
        rep = check(m, clip(m, Q), cfg())
        assert rep["torque_ratio"]["shoulder"][0] == pytest.approx(2 * 9.81 * 0.2 / limit, rel=0.05), act
    # the joint's own actuatorfrcrange caps the actuator limit
    m = load_model(toy_model.xml(shoulder_actuator='<motor joint="shoulder" gear="4" ctrlrange="-100 100"/>',
                                 shoulder_joint_attrs='actuatorfrcrange="-2 2"'))
    rep = check(m, clip(m, grounded(m, pose_table(m, 10))), cfg())
    assert rep["torque_ratio"]["shoulder"][0] == pytest.approx(2 * 9.81 * 0.2 / 2, rel=0.05)


def test_position_servo_counts_as_unlimited():
    """A position actuator's ctrlrange is in radians, not N m: without forcerange it gives no torque limit."""
    m = load_model(toy_model.xml(shoulder_actuator='<position joint="shoulder" kp="50" ctrlrange="-1 1" ctrllimited="true"/>'))
    rep = check(m, clip(m, grounded(m, pose_table(m, 10))), cfg())
    assert "shoulder" not in rep["torque_ratio"] and rep["torque_unlimited"] == ["shoulder"]
    m = load_model(toy_model.xml(shoulder_actuator='<position joint="shoulder" kp="50" ctrlrange="-1 1" '
                                                   'forcerange="-8 8" forcelimited="true"/>'))
    rep = check(m, clip(m, grounded(m, pose_table(m, 10))), cfg())
    assert rep["torque_ratio"]["shoulder"][0] == pytest.approx(2 * 9.81 * 0.2 / 8, rel=0.05)


HOLD = 2 * 9.81 * 0.2          # N m the shoulder needs to hold the horizontal arm


def _shoulder(act, joint_attrs=""):
    m = load_model(toy_model.xml(shoulder_actuator=act, shoulder_joint_attrs=joint_attrs))
    return check(m, clip(m, grounded(m, pose_table(m, 10))), cfg())


def test_asymmetric_force_range():
    """forcerange -1..10: the ratio uses the bound in the direction the torque is needed."""
    a = _shoulder('<motor joint="shoulder" forcerange="-1 10" forcelimited="true"/>')
    b = _shoulder('<motor joint="shoulder" forcerange="-10 1" forcelimited="true"/>')
    ratios = sorted([a["torque_ratio"]["shoulder"][0], b["torque_ratio"]["shoulder"][0]])
    assert ratios == [pytest.approx(HOLD / 10, rel=0.05), pytest.approx(HOLD / 1, rel=0.05)]
    assert a["torque_limits"]["shoulder"] == [-1.0, 10.0]
    # a negative gear flips the interval
    c = _shoulder('<motor joint="shoulder" gear="-2" forcerange="-1 10" forcelimited="true"/>')
    assert c["torque_limits"]["shoulder"] == [-20.0, 2.0]


def test_one_way_motor():
    """ctrlrange 0..1: the motor can push one way only; torque the other way is impossible."""
    up = _shoulder('<motor joint="shoulder" gear="100" ctrlrange="0 1" ctrllimited="true"/>')
    down = _shoulder('<motor joint="shoulder" gear="100" ctrlrange="-1 0" ctrllimited="true"/>')
    ok, bad = (up, down) if not up["torque_impossible"] else (down, up)
    assert ok["torque_impossible"] == {} and ok["torque_ratio"]["shoulder"][0] == pytest.approx(HOLD / 100, rel=0.05)
    assert "shoulder" in bad["torque_impossible"]
    assert abs(bad["torque_impossible"]["shoulder"][0]) == pytest.approx(HOLD, rel=0.05)
    assert bad["result"] == "FAIL" and "torque_impossible_count" in bad["failed"]
    # the joint's own actuatorfrcrange intersects the interval
    capped = _shoulder('<motor joint="shoulder" gear="100" ctrlrange="-1 1" ctrllimited="true"/>',
                       'actuatorfrcrange="-3 5"')
    assert capped["torque_limits"]["shoulder"] == [-3.0, 5.0]


def test_activation_dynamics_count_as_unlimited():
    rep = _shoulder('<general joint="shoulder" dyntype="filter" dynprm="0.1" ctrlrange="-1 1" ctrllimited="true"/>')
    assert rep["torque_unlimited"] == ["shoulder"]
    rep = _shoulder('<general joint="shoulder" dyntype="filter" dynprm="0.1" ctrlrange="-1 1" ctrllimited="true" '
                    'forcerange="-8 8" forcelimited="true"/>')
    assert rep["torque_ratio"]["shoulder"][0] == pytest.approx(HOLD / 8, rel=0.05)


def test_ballistic_flight_has_no_residual(model):
    fps, n = 30.0, 16
    t = np.arange(n) / fps
    Q = pose_table(model, n)
    Q[:, 2] = 1.5 + 2.0 * t - 0.5 * 9.81 * t ** 2
    Q[:, 0] = 0.8 * t
    rep = check(model, clip(model, Q, left=False, right=False), cfg())
    assert rep["air_time_s"] == pytest.approx(0.5, abs=0.01)
    assert rep["air_force_resid_bw"] < 1e-6 and rep["air_moment_resid_nm"] < 1e-6
    assert rep["stance_fz_min_bw"] is None and rep["checks"]["stance_fz_min_bw"]["pass"] is None
    assert rep["cop_outside_mm_max"] is None and rep["cop_samples"] == 0
    # hovering in the air needs a force from nowhere: about 1 BW
    Q[:, 2] = 1.5
    rep = check(model, clip(model, Q, left=False, right=False), cfg(limits={"air_force_resid_bw": 0.05}))
    assert rep["air_force_resid_bw"] == pytest.approx(1.0, abs=1e-3)
    assert rep["result"] == "FAIL" and "air_force_resid_bw" in rep["failed"]


def test_natural_spline_end_effect(model):
    """The natural end condition forces zero acceleration at the ends: a ballistic clip looks infeasible."""
    t = np.arange(16) / 30.0
    Q = pose_table(model, 16)
    Q[:, 2] = 1.5 + 2.0 * t - 0.5 * 9.81 * t ** 2
    rep = check(model, clip(model, Q, left=False, right=False), cfg(spline_end="natural"))
    assert rep["air_force_resid_bw"] > 0.5


def test_floor_cannot_pull(model):
    """Root falling at 2 g while both feet are flagged: the floor would have to pull (negative Fz)."""
    n = 16
    t = np.arange(n) / 30.0
    Q = grounded(model, pose_table(model, n))
    Q[:, 2] -= 9.81 * t ** 2
    rep = check(model, clip(model, Q), cfg())
    assert rep["stance_fz_min_bw"] == pytest.approx(-1.0, abs=1e-3)
    assert "stance_fz_min_bw" in rep["failed"]


def test_floating_flagged_feet(model):
    Q = grounded(model, pose_table(model, 6))
    Q[3:, 2] += 0.05
    rep = check(model, clip(model, Q), cfg())
    assert rep["flag_floating_count"] == 6
    assert {(s, f) for s, f, _ in rep["flag_floating"]} == {(s, f) for s in ("right", "left") for f in (3, 4, 5)}
    assert all(h == pytest.approx(0.05, abs=1e-4) for *_, h in rep["flag_floating"])
    assert "flag_floating_count" in rep["failed"]
    assert check(model, clip(model, Q), cfg(contact_dz=0.06))["flag_floating"] == []


def test_cop_outside_support(model):
    """Static pose with both feet 0.3 m in front of the centre of mass: the CoP cannot be under the feet."""
    Q = pose_table(model, 10, hip_pitch_r=-0.4, hip_pitch_l=-0.4, ankle_r=0.4, ankle_l=0.4)
    Q = grounded(model, Q)
    rep = check(model, clip(model, Q), cfg(limits={"cop_outside_mm_max": 20}))
    assert rep["cop_outside_mm_max"] > 100
    assert rep["cop_outside_frac"] == pytest.approx(1.0)
    assert rep["cop_outside_windows"] == [[0.0, 0.3]]
    assert "cop_outside_mm_max" in rep["failed"]
    assert lowest_sole(model, Q[0]) == pytest.approx(0, abs=1e-9)


def test_penetration_between_legs(model):
    Q = grounded(model, pose_table(model, 5, hip_roll_r=0.15, hip_roll_l=-0.15))
    rep = check(model, clip(model, Q), cfg())
    assert "thigh_r_geom|thigh_l_geom" in rep["penetration_mm"], rep["penetration_mm"]
    assert rep["penetration_mm"]["thigh_r_geom|thigh_l_geom"][0] > 10
    rep2 = check(model, clip(model, Q), cfg(penetration={"skip_body_groups": [["thigh_r", "thigh_l", "shin_r", "shin_l",
                                                                                "foot_r", "foot_l"]]}))
    assert rep2["penetration_mm"] == {}
    rep3 = check(model, clip(model, Q), cfg(limits={"penetration_mm_max": 10}))
    assert "penetration_mm_max" in rep3["failed"]


def test_nothing_measurable_is_info(model):
    """Flight-only clip judged only on stance force: nothing judged could be measured."""
    t = np.arange(10) / 30.0
    Q = pose_table(model, 10)
    Q[:, 2] = 1.5 - 0.5 * 9.81 * t ** 2
    rep = check(model, clip(model, Q, left=False, right=False),
                cfg(limits={"torque_ratio_max": None, "torque_impossible_count": None, "flag_floating_count": None}))
    assert rep["result"] == "INFO" and rep["checks"]["stance_fz_min_bw"]["pass"] is None


def test_cop_fraction_ignores_flight_samples(model):
    """Feet flagged only in the first half: the CoP fraction counts only the evaluated stance samples."""
    n = 20
    Q = grounded(model, pose_table(model, n, hip_pitch_r=-0.4, hip_pitch_l=-0.4, ankle_r=0.4, ankle_l=0.4))
    flags = np.arange(n) < 10
    c = clip(model, Q)
    c["foot_contact_left"] = flags
    c["foot_contact_right"] = flags
    rep = check(model, c, cfg())
    assert 0 < rep["cop_samples"] < 0.6 * (n - 1) / 30.0 / 0.002
    assert rep["cop_outside_frac"] == pytest.approx(1.0)


def test_config_and_judge():
    with pytest.raises(ValueError):
        CheckConfig.from_dict({"limits": {"nope": 1}})
    with pytest.raises(ValueError):
        CheckConfig.from_dict({"feet_typo": {}})
    with pytest.raises(ValueError):
        CheckConfig.from_dict({"penetration": {"depth": 3}})
    c = CheckConfig.from_dict({"feet": {"left": "foot_l"}, "limits": {"torque_ratio_max": None}})
    assert c.feet["left"].body == "foot_l" and c.feet["left"].geoms is None
    assert "torque_ratio_max" not in judge({"torque_ratio_max": 5}, c.limits)
    assert judge({"stance_fz_min_bw": -0.1}, {"stance_fz_min_bw": 0.0})["stance_fz_min_bw"]["pass"] is False
