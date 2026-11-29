"""Tests for physanim.kinks: definition, calibration cases, garbage input, wrappers and the golden data."""
import json
import math
import statistics
from pathlib import Path

import numpy as np
import pytest

import kinks_synth as S
from physanim import kinks as K

GOLDEN = Path(__file__).parent / "golden" / "kinks_golden.json"
DUR = 0.8


@pytest.fixture(scope="module")
def exact_flags():
    """Stance flags at the physical take-off / landing (600 Hz exact)."""
    return S.flags_for(len(S.grid(DUR)))


@pytest.fixture(scope="module")
def flags():
    """Stance flags as the clip pipeline makes them (nearest 30 fps key): the edge is 10 samples after take-off."""
    return S.key_flags(len(S.grid(DUR)), t_to=0.2 + 1e-9, t_land=0.6 + 1e-9)


# ---------------------------------------------------------------------------------- definition

def test_second_difference_is_exact_on_a_parabola():
    t = S.grid(0.3)
    c = np.stack([np.zeros_like(t), np.zeros_like(t), -0.5 * 9.81 * t * t], axis=1)
    a = K.com_accel(c)
    assert np.isnan(a[0]).all() and np.isnan(a[-1]).all()
    assert np.abs(a[1:-1] - [0, 0, -9.81]).max() < 1e-8


def test_running_median_matches_a_python_loop():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 3))
    got = K.running_median(x, 5)
    assert np.isnan(got[:2]).all() and np.isnan(got[-2:]).all()
    for k in range(2, 38):
        for j in range(3):
            assert got[k, j] == statistics.median(x[k - 2:k + 3, j])


def test_running_median_window_touching_nan_is_nan():
    a = K.com_accel(np.cumsum(np.ones((20, 3)), axis=0))
    m = K.running_median(a, 5)
    assert np.isnan(m[:3]).all() and np.isnan(m[-3:]).all() and np.isfinite(m[3:-3]).all()


def test_flight_runs():
    f = np.ones((40, 2), bool)
    f[5:25, :] = False
    f[30:33, 0] = False                      # one foot only: not a flight
    f[30:33, 1] = False                      # both feet, but 3 samples long
    assert K.flight_runs(f, 12) == [(5, 24)]
    assert K.flight_runs(f, 3) == [(5, 24), (30, 32)]
    assert K.flight_runs(np.zeros(10, bool), 5) == [(0, 9)]          # 1-D flags


# ---------------------------------------------------------------------------------- calibration cases

def test_clean_ballistic_hop_is_zero(exact_flags):
    r = K.com_accel_kink(S.truth(S.grid(DUR)), exact_flags)
    assert r.status == K.PASS and r.value < 1e-6 and r.terms["dv"]["value"] < 1e-6 and r.terms["spike"]["value"] < 1e-6


def test_clean_hop_through_30fps_spline_passes_below_threshold(flags):
    # the spline cannot follow the 9.81 m/s^2 acceleration step at take-off: it rings at about 4 m/s^2 [measured]
    # (the flags are the clip pipeline's: nearest 30 fps key, so the flag edge is 10 samples after the take-off)
    for end in ("not-a-knot", "natural"):
        r = K.com_accel_kink(S.through_spline(DUR, end=end), flags)
        assert r.status == K.PASS and 3.5 < r.value < K.FAIL_ABOVE, (end, r.value)
        assert K.FAIL_ABOVE - r.value > 1.9          # margin to the threshold


def _phase_case(p, **kw):
    t_to, t_land = 0.2 + p / S.RATE + 1e-9, 0.6 + ((7 * p) % 20) / S.RATE + 1e-9
    com = S.through_spline(DUR, t_to=t_to, t_land=t_land, **kw)
    return com, S.key_flags(len(com), t_to=t_to, t_land=t_land)


@pytest.mark.parametrize("end", ["not-a-knot", "natural"])
def test_every_takeoff_phase_of_a_clean_hop_passes(end):
    # the physical take-off moves one 600 Hz sample at a time across one key interval; the flag edge jumps with it.
    # The PR #41 guard of 3 samples failed 4 of 19 phases; the guard of 13 passes all of them with margin.
    vals = []
    for p in range(20):
        r = K.com_accel_kink(*_phase_case(p, end=end))
        assert r.status == K.PASS, (p, r.value, r.frame)
        vals.append(r.value)
    assert max(vals) < 4.1 and K.FAIL_ABOVE - max(vals) > 1.9, max(vals)


def test_the_old_guard_of_three_fails_clean_phases():
    # documents why the guard is 13: with 3 samples a clean hop fails at the unlucky phases (needs edge_guard >= 4)
    worst = max(K.com_accel_kink(*_phase_case(p), edge_guard=4).value for p in range(20))
    assert worst > K.FAIL_ABOVE - 1.0, worst


def test_one_and_a_half_mm_key_shift_is_measured_but_below_the_threshold(flags):
    # 1.5 mm rings at 5.45: in the gap between the clean worst case (4.0) and the threshold (6.0)
    for end in ("not-a-knot", "natural"):
        r = K.com_accel_kink(S.through_spline(DUR, key_shift=(12, 0.0015), end=end), flags)
        assert r.status == K.PASS and 5.0 < r.value < K.FAIL_ABOVE, (end, r.value)


def test_two_mm_key_shift_fails_in_every_phase_and_reports_the_peak_frame():
    for p in range(20):
        r = K.com_accel_kink(*_phase_case(p, key_shift=(12, 0.002)), t0=0.0)
        assert r.status == K.FAIL and r.failed == ["accel"], (p, r.value)
        assert 7.0 < r.value < 7.5, (p, r.value)                    # 7.26 [measured]
        assert abs(r.frame - 240) <= 20                              # key 12 is sample 240
        assert r.time_s == pytest.approx(r.frame / 600)
        assert r.flights[0].peak_frame == r.frame


def test_isolated_key_response_matches_the_closed_form():
    # one key d off rings at 4.39 d / h^2 (h = 1/30 s) in an otherwise ballistic flight
    d = 0.0015
    bump = S.slip_bump(DUR, 12, d)
    a = K.com_accel(bump)
    assert np.nanmax(np.abs(a[:, 0])) == pytest.approx(4.39 * d * 900, rel=0.04)   # 3-point difference at the tent peak is 2.7 % lower


def test_one_mm_and_half_mm_key_shifts_pass(flags):
    for d in (0.0005, 0.001):
        r = K.com_accel_kink(S.through_spline(DUR, key_shift=(12, d)), flags)
        assert r.status == K.PASS, (d, r.value)


def test_clamp_edge_velocity_step_does_not_fail(exact_flags):
    # a joint clamp is a one-sample CoM velocity step; 0.12 m/s is the size measured on a real serve reference
    # (37 m/s^2 in the raw second difference)
    base = S.through_spline(DUR)
    c = base.copy()
    c[:, 0] += 0.12 * np.maximum(0, np.arange(len(c)) - 330) / S.RATE
    r0, r1 = K.com_accel_kink(base, exact_flags), K.com_accel_kink(c, exact_flags)
    assert r1.raw_value > 60 and r1.raw_frame == 330           # the raw second difference would fail
    assert r1.status == K.PASS and r1.value == pytest.approx(r0.value, abs=1e-9)   # the median removes it completely
    assert r1.terms["dv"]["value"] == pytest.approx(0.12, abs=0.01)                  # but the dv term sees it ...
    assert r1.terms["dv"]["threshold"] / r1.terms["dv"]["value"] > 2.4               # ... with room to the limit


def test_documented_clamp_edge_acceleration_step_does_not_fail(exact_flags):
    # REFERENCE600.md: a clamp edge adds a small acceleration step (serve: 22.0 vs 20.6 m/s^2, +1.4)
    t = S.grid(DUR)
    c = S.truth(t).copy()
    c[:, 0] += 0.5 * 1.4 * np.maximum(0.0, t - 0.4) ** 2        # +1.4 m/s^2 in x from mid-flight on
    r = K.com_accel_kink(c, exact_flags)
    assert r.status == K.PASS and r.value == pytest.approx(1.4, abs=0.02)
    assert K.FAIL_ABOVE - r.value > 4.5


def test_velocity_step_in_flight_fails_although_the_median_erases_it(exact_flags):
    # M1 of the audit: a 3 m/s velocity step is a one-sample acceleration spike; the median of 5 gives value 0
    c = S.truth(S.grid(DUR)).copy()
    c[:, 0] += 3.0 * np.maximum(0, np.arange(len(c)) - 240) / S.RATE
    r = K.com_accel_kink(c, exact_flags)
    assert r.value < 1e-6 and r.status == K.FAIL and r.failed == ["dv"]
    assert r.terms["dv"]["value"] == pytest.approx(3.0, abs=1e-6) and abs(r.terms["dv"]["frame"] - 240) <= 2


def test_teleport_in_flight_fails_on_the_spike_term(exact_flags):
    c = S.truth(S.grid(DUR)).copy()
    c[240, 0] += 0.1                                              # 100 mm for one sample
    r = K.com_accel_kink(c, exact_flags)
    assert r.status == K.FAIL and "spike" in r.failed
    assert r.terms["spike"]["value"] == pytest.approx(60.0, rel=1e-6) and r.terms["spike"]["frame"] in (239, 240)


def test_spike_term_alone_catches_a_short_displacement():
    # a 30 mm out-and-back displacement over 4 samples: the velocity jumps +18 m/s and -18 m/s; with the window term
    # switched off the single-sample term still fails it (it is the only one that sees a lone-sample displacement)
    c = S.truth(S.grid(DUR)).copy()
    c[200:204, 0] += 0.03
    r = K.com_accel_kink(c, S.flags_for(len(c)), dv_threshold=1e9)
    assert r.status == K.FAIL and r.failed == ["spike"] and r.terms["spike"]["value"] == pytest.approx(18.0, rel=1e-6)


def _parabola(n=200):
    tt = np.arange(n) / 600
    return np.stack([0.5 * tt, 0 * tt, 2.0 - 0.5 * 9.81 * tt * tt], axis=1)


def test_judged_window_boundaries_are_exact():
    # flight 40..159 (120 samples), guard 13: judged samples 53..146. A 3 m/s velocity step at sample p touches
    # dv[p-2 .. p+2]; it is seen iff one of those is judged: p in 51..148.
    f = np.ones((200, 2), bool)
    f[40:160, :] = False

    def verdict(p):
        c = _parabola()
        c[:, 0] += 3.0 * np.maximum(0, np.arange(200) - p) / 600
        return K.com_accel_kink(c, f).status

    assert [verdict(p) for p in (49, 50, 51, 148, 149, 150)] == ["PASS", "PASS", "FAIL", "FAIL", "PASS", "PASS"]
    # the same boundaries move with edge_guard
    c = _parabola()
    c[:, 0] += 3.0 * np.maximum(0, np.arange(200) - 51) / 600
    assert K.com_accel_kink(c, f, edge_guard=14).status == K.PASS
    assert K.com_accel_kink(c, f, edge_guard=13).status == K.FAIL


def test_a_value_equal_to_the_threshold_passes(flags):
    c = S.through_spline(DUR, key_shift=(12, 0.002))
    v = K.com_accel_kink(c, flags).value
    assert K.com_accel_kink(c, flags, threshold=v).status == K.PASS
    assert K.com_accel_kink(c, flags, threshold=np.nextafter(v, 0.0)).status == K.FAIL
    r = K.com_accel_kink(S.truth(S.grid(DUR)), S.flags_for(len(c)), dv_threshold=1e-3, spike_threshold=1e-3)
    assert r.status == K.PASS


def test_no_flight_is_skip(flags):
    r = K.com_accel_kink(S.truth(S.grid(DUR)), np.ones_like(flags))
    assert r.status == K.SKIP and r.value is None and r.frame is None and r.flights == [] and r.terms == {}


def test_a_flight_needs_every_foot_airborne():
    # M12 of the audit: a flight is a run with NO foot flagged. One foot alone in the air is not a flight.
    c = _parabola()
    one = np.ones((200, 2), bool)
    one[40:160, 0] = False
    assert K.com_accel_kink(c, one).status == K.SKIP
    both = np.ones((200, 2), bool)
    both[40:160, :] = False
    assert K.com_accel_kink(c, both).status == K.PASS
    # a kink while only one foot is up is stance for the judge; once both are up it is judged (inside the guard)
    one_then_both = np.ones((200, 2), bool)
    one_then_both[20:160, 0] = False
    one_then_both[100:160, 1] = False
    bad = c.copy()
    bad[:, 0] += 3.0 * np.maximum(0, np.arange(200) - 60) / 600       # step while one foot is up
    assert K.com_accel_kink(bad, one_then_both).status == K.PASS
    bad = c.copy()
    bad[:, 0] += 3.0 * np.maximum(0, np.arange(200) - 130) / 600      # step while both feet are up
    assert K.com_accel_kink(bad, one_then_both).status == K.FAIL


def test_unmeasurable_second_flight_is_notm_but_a_fail_stays_fail(exact_flags):
    f = exact_flags.copy()
    f[20:40, :] = False                                      # 20 samples: a flight (>= 12) but shorter than 2 x 13 + 1
    r = K.com_accel_kink(S.through_spline(DUR), f)
    assert r.status == K.NOTM and r.unmeasured_flights == 1 and r.value is not None
    assert r.flights[0].peak is None and r.flights[1].peak is not None
    r = K.com_accel_kink(S.through_spline(DUR, key_shift=(12, 0.002)), f)
    assert r.status == K.FAIL
    # M19 of the audit: the unmeasurable flight must not turn into PASS; flights of 12 .. 26 samples are all NOTM
    for length in (12, 20, 26):
        g = exact_flags.copy()
        g[20:20 + length, :] = False
        assert K.com_accel_kink(S.through_spline(DUR), g).status == K.NOTM, length
    # 27 samples is the shortest judgeable flight (one judged sample); on a ballistic track it passes
    c = _parabola()
    for length, status in ((26, K.NOTM), (27, K.PASS)):
        h = np.ones((200, 2), bool)
        h[100:160, :] = False
        h[20:20 + length, :] = False
        assert K.com_accel_kink(c, h).status == status, length


def test_only_unmeasurable_flights_raise():
    f = np.ones((200, 2), bool)
    f[100:120, :] = False
    with pytest.raises(K.KinkError, match="judged"):
        K.com_accel_kink(S.truth(np.arange(200) / 600), f)


def test_stance_side_acceleration_burst_is_not_judged(exact_flags):
    # a legitimate push-off just before take-off (stance samples 100..119) must not count
    t = S.grid(DUR)
    c = S.truth(t).copy()
    c[:, 2] += 0.5 * 40.0 * np.clip(t - 0.15, 0.0, 0.05) ** 2 * (np.arange(len(c)) < 120)
    r0 = K.com_accel_kink(S.truth(t), exact_flags)
    r = K.com_accel_kink(c, exact_flags)
    assert r.status == K.PASS and r.value < 1.0 and r0.value < 1e-6


def test_threshold_follows_the_documented_calibration_formula():
    # FAIL_ABOVE = max(p95 + 1, 1.2 max) of the clean set (20 synthetic take-off phases + 6 real clean references),
    # rounded up to 0.5 m/s^2; the dv / spike limits sit about 5 / 30 times above the clean maxima
    import calibrate_kinks as C
    clean = [C.run(p).terms["accel"]["value"] for p in C.PHASES] + [v[0] for v in C.REAL_CLEAN.values()]
    f = C.threshold_formula(clean)
    assert f <= K.FAIL_ABOVE < f + 0.5, (f, K.FAIL_ABOVE)
    assert max(v[1] for v in C.REAL_CLEAN.values()) * 4.5 < K.DV_FAIL_ABOVE      # 0.062 m/s clean -> 0.3
    assert max(v[2] for v in C.REAL_CLEAN.values()) * 25 < K.SPIKE_FAIL_ABOVE    # 0.017 m/s clean -> 0.5
    # the slip curve behind the acceptance: 2 mm fails, 1.5 mm is measured but passes
    vals = {mm: C.run(0, slip=(12, mm / 1000)).value for mm in C.SLIP_CURVE}
    assert vals[1.0] < vals[1.5] < K.FAIL_ABOVE < vals[2.0], vals


# ---------------------------------------------------------------------------------- garbage input

GOOD_COM = S.truth(S.grid(DUR))
GOOD_FLAGS = S.flags_for(len(GOOD_COM))


def _with(c, idx, val):
    c = GOOD_COM.copy()
    c[idx] = val
    return c


BAD_COMS = {
    "none": None, "empty": [], "one_sample": [[0.0, 0.0, 0.0]], "two_samples": GOOD_COM[:2], "two_columns": GOOD_COM[:, :2],
    "one_dim": GOOD_COM[:, 0], "three_dim": GOOD_COM[None], "nan": _with(GOOD_COM, (100, 1), np.nan),
    "inf": _with(GOOD_COM, (7, 0), np.inf), "strings": np.array([["a", "b", "c"]] * 10),
    "objects": np.array([[True, False, True]] * 10, dtype=object), "text": "not an array", "scalar": 5,
    "bool_dtype": np.ones((10, 3), bool),
}


@pytest.mark.parametrize("name", list(BAD_COMS))
def test_garbage_com_raises(name):
    n = len(BAD_COMS[name]) if isinstance(BAD_COMS[name], (list, np.ndarray)) and len(BAD_COMS[name]) > 0 else 10
    with pytest.raises(K.KinkError):
        K.com_accel_kink(BAD_COMS[name], np.ones((n, 2), bool))


BAD_FLAGS = {
    "none": None, "empty": [], "one_row_short": GOOD_FLAGS[:-1], "no_columns": GOOD_FLAGS[:, :0],
    "floats": GOOD_FLAGS.astype(float), "twos": np.full(GOOD_FLAGS.shape, 2), "minus_ones": np.full(GOOD_FLAGS.shape, -1),
    "three_dim": GOOD_FLAGS[None], "strings": np.full(GOOD_FLAGS.shape, "x"), "scalar": 3,
}


@pytest.mark.parametrize("name", list(BAD_FLAGS))
def test_garbage_flags_raise(name):
    with pytest.raises(K.KinkError):
        K.com_accel_kink(GOOD_COM, BAD_FLAGS[name])


@pytest.mark.parametrize("kw", [
    dict(rate_hz=0), dict(rate_hz=-600), dict(rate_hz=float("nan")), dict(rate_hz=float("inf")), dict(rate_hz=True),
    dict(rate_hz="600"), dict(gravity=0), dict(gravity=float("nan")), dict(gravity=-9.81), dict(median_win=4),
    dict(median_win=0), dict(median_win=-3), dict(median_win=5.0), dict(median_win=True), dict(min_flight=0),
    dict(min_flight=2.5), dict(threshold=0), dict(threshold=float("nan")), dict(threshold=None), dict(t0=float("nan")),
    dict(t0="0"), dict(edge_guard=3), dict(edge_guard=0), dict(edge_guard=13.0), dict(edge_guard=True),
    dict(dv_threshold=0), dict(dv_threshold=float("nan")), dict(spike_threshold=-1), dict(spike_threshold=None),
])
def test_garbage_parameters_raise(kw):
    with pytest.raises(K.KinkError):
        K.com_accel_kink(GOOD_COM, GOOD_FLAGS, **kw)


def test_error_messages_say_what_is_wrong():
    # the t0 message used to say "> 0" although a negative t0 (pre-roll) is valid
    with pytest.raises(K.KinkError) as e:
        K.com_accel_kink(GOOD_COM, GOOD_FLAGS, t0=float("nan"))
    assert "t0" in str(e.value) and "> 0" not in str(e.value)
    assert K.com_accel_kink(GOOD_COM, GOOD_FLAGS, t0=-0.25).time_s is not None
    # a CoM so large that the second difference overflows used to be reported as "flight too short"
    big = GOOD_COM.copy()
    big[:, 0] = 1e305 * np.where(np.arange(len(big)) % 2, 1.0, -1.0)
    with pytest.raises(K.KinkError, match="overflow"):
        K.com_accel_kink(big, GOOD_FLAGS)


def test_integer_flags_zero_one_are_accepted(flags):
    a = K.com_accel_kink(S.through_spline(DUR), flags.astype(np.uint8))
    b = K.com_accel_kink(S.through_spline(DUR), flags)
    assert a.value == b.value


def test_kink_error_is_a_value_error():
    assert issubclass(K.KinkError, ValueError)


def test_flight_at_the_start_of_the_record_is_judged_inside_its_window():
    c = _parabola()                                         # ballistic everywhere
    f = np.ones((200, 2), bool)
    f[:40, :] = False
    f[100:140, :] = False
    r = K.com_accel_kink(c, f)
    assert r.status == K.PASS and r.value < 1e-6 and r.unmeasured_flights == 0
    # flight 0..39, guard 13: judged 13..26 (14 samples); flight 100..139: judged 113..126 (14 samples)
    assert (r.flights[0].start, r.flights[0].measured) == (0, 14) and r.flights[1].measured == 14


# ---------------------------------------------------------------------------------- wrappers (MuJoCo, toy model)

def _toy():
    mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")
    import toy_model
    return mujoco.MjModel.from_xml_string(toy_model.xml())


def _hop_q(m, n, t0=0.0):
    t = t0 + np.arange(n) / 600
    q = np.tile(np.array(m.qpos0, float), (n, 1))
    q[:, 0] = 0.5 * t
    q[:, 2] = m.qpos0[2] + (S.truth(t - t0)[:, 2] - 0.9)
    return q


def test_com_trajectory_follows_the_root_and_uses_subtree_com():
    mujoco = pytest.importorskip("mujoco")
    m = _toy()
    q = _hop_q(m, 50)
    c = K.com_trajectory(m, q)
    d = mujoco.MjData(m)
    d.qpos[:] = q[10]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    root = int(m.jnt_bodyid[0])
    assert np.array_equal(c[10], d.subtree_com[root])
    assert not np.allclose(c[10], d.subtree_com[0])        # the world subtree also holds the static prop
    # the rigid pose never changes, so the CoM moves exactly like the root
    assert np.abs((c - c[0]) - (q[:, :3] - q[0, :3])).max() < 1e-12
    assert np.array_equal(K.com_trajectory(m, q, body=int(m.body("pelvis").id)), c)


def test_from_q_matches_the_pure_function():
    m = _toy()
    n = len(S.grid(DUR))
    q = _hop_q(m, n)
    f = S.flags_for(n)
    r = K.com_accel_kink_from_q(m, q, f)
    assert r.status == K.PASS and r.value < 1e-6
    assert r.value == K.com_accel_kink(K.com_trajectory(m, q), f).value


def test_from_q_garbage_raises():
    m = _toy()
    n = 50
    q = _hop_q(m, n)
    f = np.ones((n, 2), bool)
    q_nan = q.copy()
    q_nan[3, 0] = np.nan
    for bad in (q[:, :-1], q_nan, q[:0], None, "x"):
        with pytest.raises(K.KinkError):
            K.com_accel_kink_from_q(m, bad, f)
    with pytest.raises(K.KinkError):
        K.com_accel_kink_from_q(None, q, f)
    with pytest.raises(K.KinkError):
        K.com_trajectory(m, q, body=10 ** 6)
    with pytest.raises(K.KinkError):
        K.com_trajectory(m, q, body=-1)


def _reference(m, n, t0=-0.25):
    from physanim import reference as R
    q = _hop_q(m, n, t0)
    nq = q.shape[1]
    f = S.flags_for(n)
    meta = {"source": "test", "joint_names": [m.joint(j).name for j in range(1, m.njnt)],
            "model_profile": {"legs": "athlete", "ranges": "tennis"}, "model_digest": None, "clip_sha256": "0" * 64,
            "spline": "natural_cubic", "pad_s": {"pre": 0.0, "post": 0.0}, "sim_time_of_clip_zero_s": 0.0,
            "clamp_velocity_rule": "source", "time_grid_max_dev_s": 0.0}
    return R.Reference600(t0=t0, q=np.ascontiguousarray(q), qvel=np.zeros((n, nq - 1)), qacc=np.zeros((n, nq - 1)),
                          contact_flags=np.ascontiguousarray(f), contact_names=("foot_right", "foot_left"),
                          events=[], meta=meta).validate()


def test_from_reference_uses_t0_and_flags():
    m = _toy()
    ref = _reference(m, len(S.grid(DUR)))
    r = K.com_accel_kink_from_reference(ref, m)
    assert r.status == K.PASS and r.value < 1e-6 and r.rate_hz == 600
    assert r.time_s == pytest.approx(ref.t0 + r.frame / 600)


def test_from_reference_garbage_raises():
    m = _toy()
    ref = _reference(m, len(S.grid(DUR)))
    ref.q = ref.q.copy()
    ref.q[3, 0] = np.nan
    with pytest.raises(K.KinkError):
        K.com_accel_kink_from_reference(ref, m)
    with pytest.raises(K.KinkError):
        K.com_accel_kink_from_reference(object(), m)
    with pytest.raises(K.KinkError):
        K.com_accel_kink_from_reference(None, m)
    ref2 = _reference(m, len(S.grid(DUR)))
    ref2.contact_flags = ref2.contact_flags[:-1].copy()
    with pytest.raises(K.KinkError):
        K.com_accel_kink_from_reference(ref2, m)


# ---------------------------------------------------------------------------------- golden data

def _golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _arr(rows):
    return np.array([[np.nan if v is None else v for v in r] if isinstance(r, list) else (np.nan if r is None else r)
                     for r in rows], float)


def _norm3(v):
    return math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)


def _slow_reference(com, flags, p):
    """Independent loop implementation of the definition (no numpy vector ops): what a port is checked against."""
    n = len(com)
    rate = p["rate_hz"]
    nan = float("nan")
    bal = [0.0, 0.0, -p["gravity"]]
    a = [[nan] * 3 for _ in range(n)]
    for k in range(1, n - 1):
        a[k] = [(com[k + 1][j] - 2.0 * com[k][j] + com[k - 1][j]) * rate * rate for j in range(3)]
    v = [[nan] * 3 for _ in range(n)]
    for k in range(n - 1):
        v[k] = [(com[k + 1][j] - com[k][j]) * rate for j in range(3)]
    h = p["median_win"] // 2

    def finite(win):
        return all(math.isfinite(x) for row in win for x in row)

    r, dv, sp = [nan] * n, [nan] * n, [nan] * n
    for k in range(h, n - h):
        win = a[k - h:k + h + 1]
        if finite(win):
            r[k] = _norm3([statistics.median(row[j] for row in win) - bal[j] for j in range(3)])
            dv[k] = _norm3([sum(row[j] - bal[j] for row in win) for j in range(3)]) / rate
        wv = v[k - h:k + h + 1]
        if finite(wv):
            sp[k] = _norm3([v[k][j] - statistics.median(row[j] for row in wv) for j in range(3)])
    air = [not any(row) for row in flags]
    peaks = {"accel": (-1.0, None), "dv": (-1.0, None), "spike": (-1.0, None)}
    k = 0
    while k < n:
        if air[k]:
            j = k
            while j + 1 < n and air[j + 1]:
                j += 1
            if j - k + 1 >= p["min_flight"]:
                for i in range(k + p["edge_guard"], j - p["edge_guard"] + 1):
                    for name, arr in (("accel", r), ("dv", dv), ("spike", sp)):
                        if math.isfinite(arr[i]) and arr[i] > peaks[name][0]:
                            peaks[name] = (arr[i], i)
            k = j + 1
        else:
            k += 1
    return a, r, dv, sp, peaks


NAMES = ["clean_phase0", "clean_phase7", "clean_phase19", "slip_2mm_key12", "clamp_like_velocity_step",
         "velocity_step_3mps", "teleport_100mm", "second_flight_unjudgeable"]


def _check_close(mine, theirs, tol, path=""):
    """Recursive comparison: numbers within ``tol``, everything else equal. Keeps the golden check independent of
    the last bits of a platform's LAPACK / libm (the generator's spline solve is the only place they can differ)."""
    if isinstance(theirs, dict):
        assert isinstance(mine, dict) and set(mine) == set(theirs), path
        for key in theirs:
            _check_close(mine[key], theirs[key], tol, f"{path}/{key}")
    elif isinstance(theirs, list):
        assert isinstance(mine, list) and len(mine) == len(theirs), path
        for i, (m, t) in enumerate(zip(mine, theirs)):
            _check_close(m, t, tol, f"{path}[{i}]")
    elif isinstance(theirs, float) and not isinstance(theirs, bool):
        assert isinstance(mine, (int, float)) and abs(mine - theirs) <= tol, (path, mine, theirs)
    else:
        assert mine == theirs, (path, mine, theirs)


@pytest.mark.parametrize("name", NAMES)
def test_golden_data(name):
    g = _golden()
    tol = g["tolerance"]
    p = g["params"]
    case = g["cases"][name]
    com = np.array(case["com"], float)
    flags = np.array(case["stance_flags"], bool)
    res = K.com_accel_kink(com, flags, **p)
    rate = p["rate_hz"]
    bal = np.array([0.0, 0.0, -p["gravity"]])
    a = K.com_accel(com, rate)
    mine = {"a": a, "r": np.sqrt(((K.running_median(a, p["median_win"]) - bal) ** 2).sum(axis=1)),
            "dv": np.sqrt((K.window_sum(a - bal, p["median_win"]) ** 2).sum(axis=1)) / rate}
    v = K.velocity(com, rate)
    mine["spike"] = np.sqrt(((v - K.running_median(v, p["median_win"])) ** 2).sum(axis=1))
    for key, arr in mine.items():
        theirs = _arr(case[key])
        assert np.array_equal(np.isnan(arr), np.isnan(theirs)), key
        ok = ~np.isnan(arr)
        assert np.abs(arr[ok] - theirs[ok]).max() <= tol, key
    e = case["expect"]
    assert (res.status, res.frame, res.raw_frame, res.unmeasured_flights, res.failed) == \
        (e["status"], e["frame"], e["raw_frame"], e["unmeasured_flights"], e["failed"])
    assert abs(res.value - e["value"]) <= tol and abs(res.raw_value - e["raw_value"]) <= tol
    _check_close(json.loads(json.dumps(res.terms)), e["terms"], tol)
    _check_close(json.loads(json.dumps([f.to_dict() for f in res.flights])), e["flights"], tol)
    # the independent loop implementation agrees too
    sa, sr, sdv, ssp, peaks = _slow_reference(com.tolist(), flags.tolist(), p)
    assert np.nanmax(np.abs(np.array(sa, float) - a)) <= tol
    for key, arr in (("r", sr), ("dv", sdv), ("spike", ssp)):
        x, y = np.array(arr, float), mine[key]
        assert np.array_equal(np.isnan(x), np.isnan(y)) and np.nanmax(np.abs(x - y)) <= tol, key
    for name_, key in (("accel", "accel"), ("dv", "dv"), ("spike", "spike")):
        assert abs(peaks[name_][0] - e["terms"][key]["value"]) <= tol and peaks[name_][1] == e["terms"][key]["frame"]


def test_golden_statuses_are_the_documented_ones():
    g = _golden()["cases"]
    assert {k: (c["expect"]["status"], c["expect"]["failed"]) for k, c in g.items()} == {
        "clean_phase0": ("PASS", []), "clean_phase7": ("PASS", []), "clean_phase19": ("PASS", []),
        "slip_2mm_key12": ("FAIL", ["accel"]), "clamp_like_velocity_step": ("PASS", []),
        "velocity_step_3mps": ("FAIL", ["dv"]), "teleport_100mm": ("FAIL", ["dv", "spike"]),
        "second_flight_unjudgeable": ("NOTM", [])}


def test_golden_file_is_current():
    """The checked-in file is what the generator writes, to 1e-9 (so nobody edits one without the other). Compared with
    a tolerance, not bit for bit: the spline solve behind the synthetic tracks goes through LAPACK, whose last bits
    can differ between builds; a port is held to the same 1e-9."""
    import make_kinks_golden as G
    fresh = json.loads(json.dumps(G.build(), allow_nan=False))
    _check_close(fresh, _golden(), 1e-9)
