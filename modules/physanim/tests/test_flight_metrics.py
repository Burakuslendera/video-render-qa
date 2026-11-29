"""Flight metrics: a synthetic MuJoCo free-fall flight passes, injected disturbances fail, garbage is rejected."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")

import toy_model  # noqa: E402

from physanim import flight_metrics as FM  # noqa: E402
from physanim.model import load_model  # noqa: E402

RATE = 600.0
G = 9.81
PRE, AIR, POST = 12, 72, 12          # 72 samples = 0.12 s = 2 vz / g for vz = 0.5886 m/s
VZ = G * 0.06


def _xml_rk4():
    return toy_model.xml().replace('timestep="0.002"', f'timestep="{1.0 / RATE:.12g}" integrator="RK4"')


@pytest.fixture(scope="module")
def m():
    return load_model(_xml_rk4())


def simulate(m, n=PRE + AIR + POST, torque=None, force=None, k_from=PRE + 20, k_to=PRE + 30, jump_k=None, vz=VZ, sim_gravity=None):
    """600 Hz free fall of the toy biped: spin, hinge motion and CoM velocity at sample 0, no actuation, no
    contact. ``torque`` / ``force`` (world frame, on the root body) act on samples ``k_from <= k < k_to``;
    ``jump_k`` adds a step to a hinge velocity at that sample."""
    saved_g, saved_flags = m.opt.gravity.copy(), int(m.opt.disableflags)
    try:
        return _simulate(m, n, torque, force, k_from, k_to, jump_k, vz, sim_gravity)
    finally:
        m.opt.gravity[:], m.opt.disableflags = saved_g, saved_flags


def _simulate(m, n, torque, force, k_from, k_to, jump_k, vz, sim_gravity):
    d = mujoco.MjData(m)
    m.opt.gravity[:] = (0.0, 0.0, -(G if sim_gravity is None else sim_gravity))
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d.qpos[:] = m.qpos0
    d.qpos[2] = 1.5
    for j in range(1, m.njnt):                                      # hinges at mid-range: no joint limit is touched
        d.qpos[m.jnt_qposadr[j]] = 0.5 * (m.jnt_range[j, 0] + m.jnt_range[j, 1])
    d.qvel[:] = 0.0
    d.qvel[0:3] = (0.0, 0.4, vz)
    d.qvel[3:6] = (0.5, 1.2, -0.7)
    d.qvel[6:] = np.linspace(-0.8, 0.9, m.nv - 6)
    root = m.body("pelvis").id
    Q, V = np.zeros((n, m.nq)), np.zeros((n, m.nv))
    for k in range(n):
        d.xfrc_applied[:] = 0.0
        if k_from <= k < k_to:
            if torque is not None:
                d.xfrc_applied[root, 3:6] = torque
            if force is not None:
                d.xfrc_applied[root, 0:3] = force
        if jump_k is not None and k == jump_k:
            d.qvel[10] += 1.5
        Q[k], V[k] = d.qpos, d.qvel
        mujoco.mj_step(m, d)
    air = np.zeros(n, bool)
    air[PRE:PRE + AIR] = True
    return Q, V, air


def test_ballistic_flight_passes(m):
    Q, V, air = simulate(m)
    fm = FM.flight_metrics(m, Q, V, air)
    assert len(fm.phases) == 1
    p = fm.phases[0]
    assert (p.k0, p.k1) == (PRE, PRE + AIR - 1) and p.measured and not p.open_start and not p.open_end
    assert p.duration_flags_s == pytest.approx(AIR / RATE)
    assert fm.air_moment_resid_nm < 1e-3
    assert fm.air_moment_resid_bwm < 1e-5
    assert max(p.dL_max_xyz) < 1e-4
    assert fm.com_fit_resid_m < 1e-9
    assert fm.com_accel_dev_mps2 < 1e-4
    assert fm.takeoff_timing_err_s < 1e-6
    assert fm.limit_exceed_samples == 0
    assert all(r["ok"] for r in FM.check_limits(fm))
    # the fitted CoM velocity at take-off is the simulated one (root origin velocity differs: the body spins)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = Q[PRE], V[PRE]
    mujoco.mj_forward(m, d)
    mujoco.mj_subtreeVel(m, d)
    assert p.com_v_takeoff == pytest.approx(d.subtree_linvel[m.body("pelvis").id], abs=1e-5)


def test_spin_gives_a_nonzero_constant_L(m):
    Q, V, air = simulate(m)
    fm = FM.flight_metrics(m, Q, V, air)
    assert np.linalg.norm(fm.phases[0].L_takeoff) > 0.5            # the test is not trivially L = 0


def test_inverse_dynamics_residual_matches_fd_on_a_disturbed_flight(m):
    tq = np.array([0.0, 100.0, 0.0])
    Q, V, air = simulate(m, torque=tq)
    A = np.gradient(V, 1.0 / RATE, axis=0)                           # qacc only needs to be close
    fm = FM.flight_metrics(m, Q, V, air, qacc=A)
    assert fm.air_moment_resid_nm == pytest.approx(100.0, rel=0.02)
    assert fm.inverse_moment_resid_nm == pytest.approx(100.0, rel=0.05)


def test_mid_air_torque_fails(m):
    Q, V, air = simulate(m, torque=np.array([0.0, 100.0, 0.0]))
    fm = FM.flight_metrics(m, Q, V, air)
    assert fm.air_moment_resid_nm == pytest.approx(100.0, rel=0.02)   # dL/dt = applied torque
    assert max(fm.phases[0].dL_max_xyz) == pytest.approx(100.0 * 10 / RATE, rel=0.05)    # 10 samples of torque
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["air_moment_resid_bwm"]["ok"] is False


def test_L_step_fails(m):
    Q, V, air = simulate(m, jump_k=PRE + 30)
    fm = FM.flight_metrics(m, Q, V, air)
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["air_moment_resid_bwm"]["ok"] is False
    assert fm.phases[0].air_moment_resid_k in (PRE + 29, PRE + 30)


def test_mid_air_force_fails_the_ballistic_fit(m):
    Q, V, air = simulate(m, force=np.array([0.0, 0.0, 300.0]))
    fm = FM.flight_metrics(m, Q, V, air)
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["com_accel_dev_mps2"]["ok"] is False
    assert fm.com_accel_dev_mps2 > 1.0


def test_time_stretched_flight_fails(m):
    """A flight whose CoM falls at 6 m/s^2 (a slowed-down clip) with a 9.81 model: duration and velocity disagree."""
    Q, V, air = simulate(m, sim_gravity=6.0)
    fm = FM.flight_metrics(m, Q, V, air)
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert fm.com_accel_dev_mps2 == pytest.approx(9.81 - 6.0, abs=0.05)
    assert rows["com_accel_dev_mps2"]["ok"] is False
    assert rows["com_fit_resid_m"]["ok"] is False
    assert rows["takeoff_timing_err_s"]["ok"] is False
    assert fm.takeoff_timing_err_s > 0.01
    assert rows["air_moment_resid_bwm"]["ok"] is True               # angular momentum is still conserved


def test_joint_limit_exceed_counts_samples(m):
    Q, V, air = simulate(m)
    j = m.joint("knee_r")
    Q[40:45, j.qposadr[0]] = m.jnt_range[j.id, 1] + 0.05
    fm = FM.flight_metrics(m, Q, V, air)
    assert fm.limit_exceed_samples == 5
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["limit_exceed_samples"]["ok"] is False


def test_no_flight_is_not_an_error_and_has_no_rows(m):
    Q, V, _ = simulate(m)
    fm = FM.flight_metrics(m, Q, V, np.zeros(len(Q), bool))
    assert fm.phases == [] and fm.air_moment_resid_nm is None
    assert [r["name"] for r in FM.check_limits(fm)] == ["limit_exceed_samples"]


def test_open_phase_has_no_timing(m):
    Q, V, air = simulate(m)
    air[:PRE] = True                                                 # flight touches sample 0
    fm = FM.flight_metrics(m, Q, V, air)
    p = fm.phases[0]
    assert p.open_start and p.t_takeoff is None and p.duration_flags_s is None
    assert fm.takeoff_timing_err_s is None
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["takeoff_timing_err_s"]["ok"] is None               # not measured, never a pass


def test_short_runs_are_not_flights(m):
    Q, V, air = simulate(m)
    air[:] = False
    air[20:24] = True
    assert FM.phases_from_mask(air, 6) == []
    assert FM.phases_from_mask(air, 3) == [(20, 23)]


def test_phases_from_mask_and_air_mask():
    flags = np.array([[1, 1], [0, 1], [0, 0], [0, 0], [0, 0], [1, 0]], bool)
    assert FM.air_mask(flags).tolist() == [False, False, True, True, True, False]
    assert FM.phases_from_mask(FM.air_mask(flags), 3) == [(2, 4)]


@pytest.mark.parametrize("bad", [
    "nan_q", "inf_v", "short_v", "wrong_width", "one_sample", "air_len", "air_not_bool", "bad_rate", "zero_quat",
    "string_q", "object_q", "ragged", "q_1d", "bad_edge", "nan_t0", "bad_gravity", "bad_qacc",
])
def test_garbage_input_raises_flight_error(m, bad):
    Q, V, air = simulate(m)
    kw = {}
    if bad == "nan_q":
        Q[5, 8] = np.nan
    elif bad == "inf_v":
        V[5, 8] = np.inf
    elif bad == "short_v":
        V = V[:-1]
    elif bad == "wrong_width":
        Q = Q[:, :-1]
    elif bad == "one_sample":
        Q, V, air = Q[:1], V[:1], air[:1]
    elif bad == "air_len":
        air = air[:-3]
    elif bad == "air_not_bool":
        air = air.astype(float)
    elif bad == "bad_rate":
        kw["rate_hz"] = 0.0
    elif bad == "zero_quat":
        Q[:, 3:7] = 0.0
    elif bad == "string_q":
        Q = np.array([["a"] * m.nq] * len(Q))
    elif bad == "object_q":
        Q = np.array([None] * len(Q), dtype=object)
    elif bad == "ragged":
        Q = [list(r) for r in Q]
        Q[3] = Q[3][:-2]
    elif bad == "q_1d":
        Q = Q[:, 0]
    elif bad == "bad_edge":
        kw["edge"] = 0
    elif bad == "nan_t0":
        kw["t0"] = float("nan")
    elif bad == "bad_gravity":
        kw["gravity"] = [0.0, 0.0]
    elif bad == "bad_qacc":
        kw["qacc"] = np.zeros((3, 3))
    with pytest.raises(FM.FlightError):
        FM.flight_metrics(m, Q, V, air, **kw)


def test_model_without_free_root_is_rejected():
    xml = """<mujoco><worldbody><body name="a"><joint name="h" axis="0 1 0"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(FM.FlightError):
        FM.flight_metrics(mm, np.zeros((10, 1)), np.zeros((10, 1)), np.ones(10, bool))
    with pytest.raises(FM.FlightError):
        FM.flight_metrics("not a model", np.zeros((10, 1)), np.zeros((10, 1)), np.ones(10, bool))


def _reference(m, Q, V, air, **over):
    from physanim.reference import Reference600, events_from_contact
    n = len(Q)
    flags = np.ones((n, 2), bool)
    flags[air] = False
    names = ("foot_right", "foot_left")
    meta = {"source": "test", "joint_names": [m.joint(j).name for j in range(1, m.njnt)],
            "model_profile": {"legs": "toy", "ranges": "toy"}, "model_digest": None, "clip_sha256": None,
            "spline": "none", "pad_s": {"pre": 0.0, "post": 0.0}, "sim_time_of_clip_zero_s": 0.0,
            "clamp_velocity_rule": "source", "time_grid_max_dev_s": 0.0}
    kw = dict(t0=0.0, q=Q, qvel=V, contact_flags=flags, contact_names=names, events=events_from_contact(flags, names, 0.0),
              meta=meta)
    kw.update(over)
    return Reference600(**kw)


def test_reference600_path(m):
    Q, V, air = simulate(m)
    fm = FM.flight_metrics_from_reference(m, _reference(m, Q, V, air))
    assert len(fm.phases) == 1 and fm.air_moment_resid_nm < 1e-3 and fm.t0 == 0.0 and fm.rate_hz == 600.0
    Q2, V2, air2 = simulate(m, torque=np.array([0.0, 100.0, 0.0]))
    fm2 = FM.flight_metrics_from_reference(m, _reference(m, Q2, V2, air2))
    assert fm2.air_moment_resid_nm == pytest.approx(100.0, rel=0.02)


def test_reference600_rejects_bad_contract_and_type(m):
    Q, V, air = simulate(m)
    bad = _reference(m, Q, V, air)
    bad.meta = {}                                                    # contract not met
    with pytest.raises(FM.FlightError):
        FM.flight_metrics_from_reference(m, bad)
    with pytest.raises(FM.FlightError):
        FM.flight_metrics_from_reference(m, "nope")


def _two_flights(m, bad_second=None):
    """Two separate free-fall flights back to back (each its own phase); ``bad_second`` edits the second one."""
    Q1, V1, a1 = simulate(m)
    Q2, V2, a2 = simulate(m, **(bad_second or {}))
    return np.vstack([Q1, Q2]), np.vstack([V1, V2]), np.concatenate([a1, a2])


def test_unmeasurable_flight_is_not_hidden_by_a_clean_one(m):
    Q, V, air = _two_flights(m)
    ok = FM.flight_metrics(m, Q, V, air)
    assert len(ok.phases) == 2 and ok.timing_unmeasured == 0 and all(r["ok"] for r in FM.check_limits(ok))
    n1 = PRE + AIR + POST
    Q2 = Q.copy()
    Q2[n1 + PRE + AIR, 2] += 1.0                      # landing sample of flight 2 far above anything the CoM reaches
    fm = FM.flight_metrics(m, Q2, V, air)
    assert fm.timing_unmeasured == 1 and fm.phases[1].timing_err_s is None
    rows = {r["name"]: r for r in FM.check_limits(fm)}
    assert rows["takeoff_timing_err_s"]["ok"] is None            # never a pass


def test_short_interior_phase_is_counted(m):
    Q, V, air = simulate(m)
    air[:] = False
    air[20:26] = True                                             # 6 samples: a phase, but edge=3 leaves < 3 interior
    fm = FM.flight_metrics(m, Q, V, air, edge=3)
    assert fm.phases_unmeasured == 1
    assert all(r["ok"] is None for r in FM.check_limits(fm) if r["name"] != "limit_exceed_samples")


def test_second_flight_failure_is_aggregated(m):
    Q, V, air = _two_flights(m, bad_second=dict(torque=np.array([0.0, 100.0, 0.0])))
    fm = FM.flight_metrics(m, Q, V, air)
    assert fm.phases[0].air_moment_resid_nm < 1e-3 and fm.phases[1].air_moment_resid_nm > 90
    assert fm.air_moment_resid_nm == pytest.approx(fm.phases[1].air_moment_resid_nm)
    assert {r["name"]: r for r in FM.check_limits(fm)}["air_moment_resid_bwm"]["ok"] is False


def test_edge_masks_a_push_at_the_start(m):
    Q, V, air = simulate(m, torque=np.array([0.0, 150.0, 0.0]), k_from=PRE, k_to=PRE + 3)
    assert FM.flight_metrics(m, Q, V, air, edge=1).air_moment_resid_nm > 100
    assert FM.flight_metrics(m, Q, V, air, edge=6).air_moment_resid_nm < 1.0       # masked: documented limit of edge
    assert max(FM.flight_metrics(m, Q, V, air, edge=6).phases[0].dL_end_xyz, key=abs) != 0.0   # edge-independent


def test_inverse_moment_with_force_and_torque_matches_fd(m):
    """Force on the pelvis (off the whole-body CoM) plus a torque: the lever arm and the frame of the inverse variant."""
    Q, V, air = simulate(m, torque=np.array([30.0, 60.0, -20.0]), force=np.array([150.0, -200.0, 100.0]),
                         k_from=PRE + 5, k_to=PRE + 60)
    A = np.gradient(V, 1.0 / RATE, axis=0)
    fm = FM.flight_metrics(m, Q, V, air, qacc=A)
    assert fm.air_moment_resid_nm > 30
    assert fm.inverse_moment_resid_nm == pytest.approx(fm.air_moment_resid_nm, rel=0.05)
    fm6 = FM.flight_metrics(m, Q, V, air, qacc=A, edge=6)
    assert fm6.inverse_moment_resid_nm == pytest.approx(fm6.air_moment_resid_nm, rel=0.05)
