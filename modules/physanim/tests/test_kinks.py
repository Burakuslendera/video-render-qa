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
def flags():
    return S.flags_for(len(S.grid(DUR)))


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

def test_clean_ballistic_hop_is_zero(flags):
    r = K.com_accel_kink(S.truth(S.grid(DUR)), flags)
    assert r.status == K.PASS and r.value < 1e-6


def test_clean_hop_through_30fps_spline_passes_below_threshold(flags):
    # the spline cannot follow the 9.81 m/s^2 acceleration step at take-off: it rings at about 4 m/s^2 [measured]
    for end in ("not-a-knot", "natural"):
        r = K.com_accel_kink(S.through_spline(DUR, end=end), flags)
        assert r.status == K.PASS and 3.5 < r.value < K.FAIL_ABOVE, (end, r.value)
        assert K.FAIL_ABOVE - r.value > 0.9          # margin to the threshold


def test_one_and_a_half_mm_key_shift_fails_and_reports_the_peak_frame(flags):
    for end in ("not-a-knot", "natural"):
        r = K.com_accel_kink(S.through_spline(DUR, key_shift=(12, 0.0015), end=end), flags, t0=0.0)
        assert r.status == K.FAIL and r.value > K.FAIL_ABOVE + 0.4, (end, r.value)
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


def test_clamp_edge_velocity_step_does_not_fail(flags):
    # a joint clamp is a one-sample CoM velocity step; 0.12 m/s is the size measured on a real serve reference
    # (37 m/s^2 in the raw second difference)
    base = S.through_spline(DUR)
    c = base.copy()
    c[:, 0] += 0.12 * np.maximum(0, np.arange(len(c)) - 330) / S.RATE
    r0, r1 = K.com_accel_kink(base, flags), K.com_accel_kink(c, flags)
    assert r1.raw_value > 60 and r1.raw_frame == 330           # the raw second difference would fail
    assert r1.status == K.PASS and r1.value == pytest.approx(r0.value, abs=1e-9)   # the median removes it completely


def test_documented_clamp_edge_acceleration_step_does_not_fail(flags):
    # REFERENCE600.md: a clamp edge adds a small acceleration step (serve: 22.0 vs 20.6 m/s^2, +1.4)
    t = S.grid(DUR)
    c = S.truth(t).copy()
    c[:, 0] += 0.5 * 1.4 * np.maximum(0.0, t - 0.4) ** 2        # +1.4 m/s^2 in x from mid-flight on
    r = K.com_accel_kink(c, flags)
    assert r.status == K.PASS and r.value == pytest.approx(1.4, abs=0.02)
    assert K.FAIL_ABOVE - r.value > 3.5


def test_no_flight_is_skip(flags):
    r = K.com_accel_kink(S.truth(S.grid(DUR)), np.ones_like(flags))
    assert r.status == K.SKIP and r.value is None and r.frame is None and r.flights == []


def test_unmeasurable_second_flight_is_notm_but_a_fail_stays_fail(flags):
    f = flags.copy()
    f[20:26, :] = False                                      # 6 samples: shorter than the 7 the window needs
    r = K.com_accel_kink(S.through_spline(DUR), f, min_flight=6)
    assert r.status == K.NOTM and r.unmeasured_flights == 1 and r.value is not None
    r = K.com_accel_kink(S.through_spline(DUR, key_shift=(12, 0.0015)), f, min_flight=6)
    assert r.status == K.FAIL


def test_only_unmeasurable_flights_raise():
    f = np.ones((200, 2), bool)
    f[100:106, :] = False
    with pytest.raises(K.KinkError, match="judged"):
        K.com_accel_kink(S.truth(np.arange(200) / 600), f, min_flight=6)


def test_stance_side_acceleration_burst_is_not_judged(flags):
    # a legitimate push-off just before take-off (stance samples 100..119) must not count
    t = S.grid(DUR)
    c = S.truth(t).copy()
    c[:, 2] += 0.5 * 40.0 * np.clip(t - 0.15, 0.0, 0.05) ** 2 * (np.arange(len(c)) < 120)
    r0 = K.com_accel_kink(S.truth(t), flags)
    r = K.com_accel_kink(c, flags)
    assert r.status == K.PASS and r.value < 1.0 and r0.value < 1e-6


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
    dict(t0="0"),
])
def test_garbage_parameters_raise(kw):
    with pytest.raises(K.KinkError):
        K.com_accel_kink(GOOD_COM, GOOD_FLAGS, **kw)


def test_integer_flags_zero_one_are_accepted(flags):
    a = K.com_accel_kink(S.through_spline(DUR), flags.astype(np.uint8))
    b = K.com_accel_kink(S.through_spline(DUR), flags)
    assert a.value == b.value


def test_kink_error_is_a_value_error():
    assert issubclass(K.KinkError, ValueError)


def test_flight_at_the_start_of_the_record_is_judged_inside_its_window():
    tt = np.arange(200) / 600
    c = np.stack([0.5 * tt, 0 * tt, 2.0 - 0.5 * 9.81 * tt * tt], axis=1)          # ballistic everywhere
    f = np.ones((200, 2), bool)
    f[:30, :] = False
    f[100:112, :] = False
    r = K.com_accel_kink(c, f)
    assert r.status == K.PASS and r.value < 1e-6 and r.unmeasured_flights == 0
    # flight 0..29: samples 0 and 199 have no second difference, the median needs 2 more: judged 3..26
    assert (r.flights[0].start, r.flights[0].measured) == (0, 24) and r.flights[1].measured == 6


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


def _slow_reference(com, flags, p, min_flight):
    """Independent loop implementation of the definition (no numpy vector ops): what a port is checked against."""
    n = len(com)
    rate2 = p["rate_hz"] * p["rate_hz"]
    nan = float("nan")
    a = [[nan] * 3 for _ in range(n)]
    for k in range(1, n - 1):
        a[k] = [(com[k + 1][j] - 2.0 * com[k][j] + com[k - 1][j]) * rate2 for j in range(3)]
    h = p["median_win"] // 2
    m = [[nan] * 3 for _ in range(n)]
    for k in range(h, n - h):
        win = a[k - h:k + h + 1]
        if all(math.isfinite(v) for row in win for v in row):
            m[k] = [statistics.median(row[j] for row in win) for j in range(3)]
    r = [nan if not math.isfinite(m[k][0]) else
         math.sqrt(m[k][0] ** 2 + m[k][1] ** 2 + (m[k][2] + p["gravity"]) ** 2) for k in range(n)]
    air = [not any(row) for row in flags]
    best, frame, k = -1.0, None, 0
    while k < n:
        if air[k]:
            j = k
            while j + 1 < n and air[j + 1]:
                j += 1
            if j - k + 1 >= min_flight:
                for i in range(k + h + 1, j - h):
                    if math.isfinite(r[i]) and r[i] > best:
                        best, frame = r[i], i
            k = j + 1
        else:
            k += 1
    return a, r, best, frame


@pytest.mark.parametrize("name", ["clean_through_spline", "slip_1p5mm_key12", "clamp_like_velocity_step",
                                  "second_flight_too_short"])
def test_golden_data(name):
    g = _golden()
    tol = g["tolerance"]
    p = g["params"]
    case = g["cases"][name]
    com = np.array(case["com"], float)
    flags = np.array(case["stance_flags"], bool)
    kw = dict(p, min_flight=case["min_flight"])
    res = K.com_accel_kink(com, flags, **kw)
    a = K.com_accel(com, p["rate_hz"])
    m = K.running_median(a, p["median_win"])
    d = m - [0, 0, -p["gravity"]]
    r = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
    for mine, theirs in ((a, _arr(case["a"])), (r, _arr(case["r"]))):
        assert np.array_equal(np.isnan(mine), np.isnan(theirs))
        ok = ~np.isnan(mine)
        assert np.abs(mine[ok] - theirs[ok]).max() <= tol
    e = case["expect"]
    assert res.status == e["status"] and res.frame == e["frame"] and res.raw_frame == e["raw_frame"]
    assert res.unmeasured_flights == e["unmeasured_flights"]
    assert abs(res.value - e["value"]) <= tol and abs(res.raw_value - e["raw_value"]) <= tol
    assert len(res.flights) == len(e["flights"])
    for mine, theirs in zip(res.flights, e["flights"]):
        assert (mine.start, mine.end, mine.peak_frame, mine.raw_peak_frame, mine.measured) == \
            (theirs["start"], theirs["end"], theirs["peak_frame"], theirs["raw_peak_frame"], theirs["measured"])
        for key in ("peak", "raw_peak"):
            if theirs[key] is None:
                assert getattr(mine, key) is None
            else:
                assert abs(getattr(mine, key) - theirs[key]) <= tol
    # the independent loop implementation agrees too
    sa, sr, sbest, sframe = _slow_reference(com.tolist(), flags.tolist(), p, case["min_flight"])
    assert abs(sbest - e["value"]) <= tol and sframe == e["frame"]
    assert np.nanmax(np.abs(np.array(sa, float) - a)) <= tol


def test_golden_file_is_current():
    """The checked-in file is what the generator writes (so nobody edits one without the other)."""
    import make_kinks_golden as G
    fresh = json.loads(json.dumps(G.build(), allow_nan=False))
    assert fresh == _golden()
