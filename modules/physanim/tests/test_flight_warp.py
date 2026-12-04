"""Unit and mutant-killing tests for C2 flight time-warping, envelopes, resampling, and phase delay."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from flight_toy import A, B, N, jump, reference
from helpers import grounded, pose_table
from physanim.flight import generate as G
from physanim.flight import warp as W
from physanim.flight.phases import Flight, PhaseError, flights, shift_flags, windows


def _joint_qpos_col(model, name: str) -> int:
    return int(model.jnt_qposadr[model.joint(name).id])


def test_identity_perturbation_is_exact_noop(model):
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.0, arm_phase=0)
    rep: dict = {}
    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",), report=rep)
    assert rep["warp"] == {"kind": "identity"} and rep["clamp"] == {} and rep["crouch"] is None and rep["arm"] is None
    assert np.array_equal(q, base.q)
    assert np.array_equal(fl, base.contact_flags)
    assert qf.shape == (flags.shape[1], base.n, base.q.shape[1])
    for fi in range(flags.shape[1]):
        assert np.array_equal(qf[fi], base.q)


def test_outside_window_and_frozen_boundary_stencil_untouched(model):
    """Outside [lo + edge + inset, hi - edge - inset] (including frozen boundary stencils) is bit-for-bit base."""
    Q, flags = jump(model)
    t = np.arange(N, dtype=float) / 600.0
    kn = _joint_qpos_col(model, "knee_r")
    sh = _joint_qpos_col(model, "shoulder")
    # Non-constant smooth motion across window boundaries so dropping inset=2 -> 0 mutates edge+1 immediately.
    Q[:, 0] += 0.3 * t
    Q[:, kn] = 0.6 + 0.1 * np.sin(2.0 * np.pi * t / 0.5)
    Q[:, sh] = 0.5 * np.sin(2.0 * np.pi * t / 0.4)
    base = reference(model, Q, flags)

    edge = 3
    inset = 2
    pad = 90
    p = G.Perturbation(takeoff_shift=10, flight_scale=0.85, crouch=1.12, arm_phase=15)
    # Rely on G.perturb's default inset=2 (same call pattern as FlightGenerator.run_batch) so
    # dropping the default inset exposes the frozen boundary stencil [lo+edge-1..lo+edge+1].
    q, fl, qf = G.perturb(
        model,
        base,
        p,
        crouch_dofs=("knee_r", "knee_l"),
        arm_dofs=("shoulder",),
        pad=pad,
        edge=edge,
    )
    (f1,) = flights(fl)
    ((lo, hi),) = windows([f1], base.n, pad, edge)
    a_in = lo + edge + inset
    b_in = hi - edge - inset

    # Everything strictly outside [a_in, b_in] includes frozen boundary [lo+edge-1..lo+edge+1] and [hi-edge-1..hi-edge+1].
    assert lo + edge + 1 < a_in and b_in < hi - edge - 1
    assert np.array_equal(q[:a_in], base.q[:a_in])
    assert np.array_equal(q[b_in + 1:], base.q[b_in + 1:])
    assert np.array_equal(fl[:a_in], base.contact_flags[:a_in])
    assert np.array_equal(fl[b_in + 1:], base.contact_flags[b_in + 1:])
    for fi in range(flags.shape[1]):
        assert np.array_equal(qf[fi, :a_in], base.q[:a_in])
        assert np.array_equal(qf[fi, b_in + 1:], base.q[b_in + 1:])

    # Verify window_envelope respects inset=2 and perturbation is actually active in the interior.
    env = W.window_envelope(base.n, [(lo, hi)], 60, edge=edge, inset=inset)
    assert np.all(env[:a_in + 1] == 0.0) and np.all(env[b_in:] == 0.0)
    assert not np.array_equal(q[a_in + 1:b_in], base.q[a_in + 1:b_in])


def test_time_warp_aligns_flight_knots_monotone_and_zero_end_curvature():
    """Verify exact flight knots, strict monotonicity, zero endpoint curvature, and PCHIP monotonicity fallback."""
    n = 420
    edge = 3
    inset = 2
    f0 = Flight(180, 239)
    f1 = Flight(196, 255)
    wins = windows([f1], n, pad=60, edge=edge)
    ((lo, hi),) = wins
    a_in = lo + edge + inset
    b_in = hi - edge - inset

    tau = W.build_time_warp(n, [f0], [f1], wins, edge=edge, inset=inset)
    assert tau.shape == (n,)
    assert tau[f1.a] == pytest.approx(float(f0.a), abs=1e-12)
    assert tau[f1.b] == pytest.approx(float(f0.b), abs=1e-12)
    assert np.array_equal(tau[:a_in + 1], np.arange(a_in + 1, dtype=float))
    assert np.array_equal(tau[b_in:], np.arange(b_in, n, dtype=float))
    assert float(np.diff(tau).min()) > 0.0

    # Unit first derivative and zero second derivative at a_in and b_in (kills dropping the 2 interior knots).
    # Measured on this toy: |d1 - 1| < 1e-4 and |d2| < 1e-4; the tolerances are a small multiple of that
    # (the old 5e-3 let a +-0.002 end-curvature mutant through).
    d1_a = float(tau[a_in + 1] - tau[a_in])
    d1_b = float(tau[b_in] - tau[b_in - 1])
    d2_a = float(tau[a_in + 1] - 2.0 * tau[a_in] + tau[a_in - 1])
    d2_b = float(tau[b_in + 1] - 2.0 * tau[b_in] + tau[b_in - 1])
    assert abs(d1_a - 1.0) < 4e-4
    assert abs(d1_b - 1.0) < 4e-4
    assert abs(d2_a) < 4e-4
    assert abs(d2_b) < 4e-4

    # The report records what was built.
    rep: dict = {}
    W.build_time_warp(n, [f0], [f1], wins, edge=edge, inset=inset, report=rep)
    assert rep["kind"] == "c2_bspline" and rep["windows"] == 1
    assert 0.0 < rep["d1_join_err"] < 4e-4 and 0.0 < rep["d2_join_max"] < 4e-4 and rep["min_dtau"] > 0.0
    assert rep["max_dtau"] > rep["min_dtau"]

    # Extreme shift where no strictly increasing C2 warp exists: it raises, it never returns a C1 / backwards curve.
    f1_ext = Flight(215, 274)
    wins_ext = windows([f1_ext], n, pad=50, edge=edge)
    with pytest.raises(PhaseError, match="no strictly increasing C2 time warp|backwards"):
        W.build_time_warp(n, [f0], [f1_ext], wins_ext, edge=edge, inset=inset)
    # A shift that pushes the base-time knots backwards (take-off before the window interior starts) raises too.
    f1_back = Flight(f0.a - 70, f0.a - 11)
    wins_back = windows([f1_back], n, pad=60, edge=edge)
    with pytest.raises(PhaseError, match="run backwards"):
        W.build_time_warp(n, [f0], [f1_back], wins_back, edge=edge, inset=inset)


def test_time_warp_refuses_a_window_that_leaves_the_clip():
    """A solve window with no warpable interior inside the clip raises instead of silently skipping the warp."""
    n = 420
    f0, f1 = Flight(40, 99), Flight(52, 111)
    for wins in ([(-10, 200)], [(100, 500)], [(100, 105)]):
        with pytest.raises(PhaseError, match="no warpable interior"):
            W.build_time_warp(n, [f0], [f1], wins, edge=3, inset=2)


def test_time_warp_applies_when_only_the_landing_moves():
    """A flight whose take-off stays put but whose landing moves (duration change) still needs the warp
    (kills ``all`` -> ``any`` in the identity skip)."""
    n, edge, inset = 420, 3, 2
    f0, f1 = Flight(180, 239), Flight(180, 233)
    wins = windows([f1], n, pad=60, edge=edge)
    tau = W.build_time_warp(n, [f0], [f1], wins, edge=edge, inset=inset)
    assert tau[f1.a] == pytest.approx(180.0, abs=1e-12)
    assert tau[f1.b] == pytest.approx(239.0, abs=1e-12)
    assert float(np.diff(tau).min()) > 0.0


def test_perturb_shifts_stance_motion_with_flags(model):
    """Shifted takeoff/landing moves pre-takeoff stance motion into newly-stance ticks instead of airborne dip."""
    Q, flags = jump(model, hump=0.0)
    z0 = float(Q[0, 2])
    kn = _joint_qpos_col(model, "knee_r")
    dt = 1.0 / 600.0
    g_air = 2.0 * 9.81
    t_air = (B - A) * dt
    v0 = 0.5 * g_air * t_air
    # C1-smooth push-off in pre-takeoff stance (z'' >= 0), exact ballistic dip in flight (z'' = -2g),
    # and symmetric landing cushion after B so CubicSpline has no velocity-kink ringing.
    n_ramp = 24
    v = np.zeros(N, dtype=float)
    u_push = np.linspace(0.0, 1.0, n_ramp)
    v[A - n_ramp:A] = v0 * W.smootherstep(u_push)
    k_air = np.arange(A, B + 1)
    t_rel = (k_air - A) * dt
    v[k_air] = v0 - g_air * t_rel
    u_land = np.linspace(0.0, 1.0, n_ramp)
    v[B + 1:B + 1 + n_ramp] = -v0 * (1.0 - W.smootherstep(u_land))
    z = z0 + np.cumsum(v) * dt
    z[B + 1 + n_ramp:] = z[B + n_ramp]
    Q[:, 2] = z
    # C1-smooth airborne knee tuck strictly inside [A, B]; stance stays at 0.6.
    u_air = (k_air - A) / float(B - A)
    Q[k_air, kn] = 0.6 + 0.5 * (np.sin(np.pi * u_air) ** 2)
    base = reference(model, Q, flags)

    p = G.Perturbation(takeoff_shift=12, flight_scale=0.9, crouch=1.0, arm_phase=0)
    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",))
    (f0,), (f1,) = flights(flags), flights(fl)
    assert f1.a > f0.a
    assert fl[f0.a:f1.a].all()

    # Newly-stance ticks [f0.a .. f1.a - 1] carry shifted pre-takeoff stance (positive push-off, knee ~ 0.6),
    # NOT the old airborne ballistic dip (z'' = -2g ~ -19.6 m/s^2, knee rising to ~0.83).
    assert float(np.max(np.abs(q[f0.a:f1.a, kn] - 0.6))) < 1e-2
    zdd_old = np.diff(Q[f0.a:f1.a, 2], 2) * (600.0 ** 2)
    zdd_new = np.diff(q[f0.a:f1.a, 2], 2) * (600.0 ** 2)
    assert float(zdd_old.mean()) < -15.0
    assert float(zdd_new.mean()) > 0.0
    assert float(zdd_new.min()) > -5.0

    # q_feet tracks q_warped across every foot.
    wins = windows([f1], base.n, 90, 3)
    tau = W.build_time_warp(base.n, [f0], [f1], wins, edge=3, inset=2)
    q_warped = W.resample_q(model, base.q, tau)
    assert np.allclose(q, q_warped, atol=1e-12)
    for fi in range(flags.shape[1]):
        assert np.allclose(qf[fi], q_warped, atol=1e-12)


def test_warp_stance_flags_aligns_mid_stance_foot_switches(model):
    """Mid-stance single-foot contact switch between two flights shifts along tau while flights stay False."""
    n = 600
    Q = pose_table(model, n, hip_pitch_r=-0.3, hip_pitch_l=-0.3, knee_r=0.6, knee_l=0.6, ankle_r=-0.3, ankle_l=-0.3)
    Q = grounded(model, Q)
    fl_base = np.ones((n, 2), dtype=bool)
    fl_base[150:200] = False
    fl_base[320:370] = False
    k_sw0 = 260
    fl_base[200:k_sw0, 0] = True
    fl_base[200:k_sw0, 1] = False
    fl_base[k_sw0:320, 0] = False
    fl_base[k_sw0:320, 1] = True

    shift = 16
    fl0 = flights(fl_base, 6)
    flags_shifted = shift_flags(fl_base, [(shift, shift), (shift, shift)], 6)
    fl1 = flights(flags_shifted, 6)
    wins = windows(fl1, n, pad=90, edge=3)
    tau = W.build_time_warp(n, fl0, fl1, wins, edge=3, inset=2)
    fl_warped = W.warp_stance_flags(fl_base, flags_shifted, fl0, fl1, wins, tau, edge=3, inset=2)

    expected_sw = int(np.argmin(np.abs(tau - float(k_sw0))))
    for fl_out in (
        fl_warped,
        G.perturb(
            model,
            reference(model, Q, fl_base),
            G.Perturbation(takeoff_shift=shift, flight_scale=1.0, crouch=1.0, arm_phase=0),
            crouch_dofs=("knee_r",),
            arm_dofs=("shoulder",),
        )[1],
    ):
        assert flights(fl_out, 6) == fl1
        for f in fl1:
            assert not fl_out[f.a:f.b + 1].any()
        mid_a, mid_b = fl1[0].b + 1, fl1[1].a
        assert fl_out[mid_a:mid_b].any(axis=1).all()
        left_on = np.nonzero(fl_out[mid_a:mid_b, 1])[0] + mid_a
        assert left_on.size > 0
        k_sw1 = int(left_on[0])
        assert abs(k_sw1 - expected_sw) <= 1
        assert abs(k_sw1 - k_sw0) >= 12
        assert fl_out[k_sw0, 0] and not fl_out[k_sw0, 1]


def test_smootherstep_crouch_ramp_is_c2_at_endpoints(model):
    """Smootherstep second difference vanishes at u=0 and u=1, unlike C1 raised cosine (kills cosine revert)."""
    u = np.linspace(0.0, 1.0, 401)
    s = W.smootherstep(u)
    assert s[0] == 0.0 and s[-1] == 1.0 and s[200] == pytest.approx(0.5)
    d2 = np.diff(s, 2)
    d2_peak = float(np.max(np.abs(d2)))
    assert abs(float(d2[0])) < 0.05 * d2_peak
    assert abs(float(d2[-1])) < 0.05 * d2_peak

    # Reference contrast: raised cosine has |d2| at edges equal to |d2_peak|.
    cos_d2 = np.diff(0.5 - 0.5 * np.cos(np.pi * u), 2)
    assert abs(float(cos_d2[0])) > 0.99 * float(np.max(np.abs(cos_d2)))

    # Also verify crouch ramp inside generate.perturb uses C2 smootherstep at the window edge.
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.1, arm_phase=0)
    q, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), crouch_blend=60)
    (f1,) = flights(fl)
    ((lo, hi),) = windows([f1], base.n, 90, 3)
    a_in = lo + 3 + 2
    kn = _joint_qpos_col(model, "knee_r")
    d2_q = np.diff(q[:, kn], 2)
    d2_q_peak = float(np.max(np.abs(d2_q[a_in - 1:a_in + 60])))
    assert d2_q_peak > 0.0
    assert abs(float(d2_q[a_in - 1])) < 0.05 * d2_q_peak


def test_arm_phase_uses_smooth_time_delay_without_boundary_kink(model):
    """arm_phase applies smooth continuous time delay rather than np.roll + cosine blend and avoids boundary kinks."""
    Q, flags = jump(model)
    sh = _joint_qpos_col(model, "shoulder")
    period = 60.0
    t_idx = np.arange(N, dtype=float)
    Q[:, sh] = 0.8 * np.sin(2.0 * np.pi * t_idx / period)
    base = reference(model, Q, flags)

    arm_phase = 15
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.0, arm_phase=arm_phase)
    q, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",))
    (f1,) = flights(fl)
    wins = windows([f1], base.n, 90, 3)
    ((lo, hi),) = wins
    a_in = lo + 3 + 2
    b_in = hi - 3 - 2

    ww_a = W.window_envelope(base.n, wins, 80, edge=3, inset=2)
    tau_arm = np.clip(t_idx - float(arm_phase) * ww_a, 0.0, float(N - 1))
    expected = 0.8 * np.sin(2.0 * np.pi * tau_arm / period)
    # Kills np.roll + cosine blend (which attenuates amplitude by cos(pi/4) ~ 0.707 at mid-ramp, error > 0.15 rad).
    assert float(np.max(np.abs(q[:, sh] - expected))) < 5e-3

    # Boundary acceleration stays continuous with base across lo+edge..a_in and b_in..hi-edge.
    d2_base = np.diff(Q[:, sh], 2)
    d2_pert = np.diff(q[:, sh], 2)
    max_d2_base = float(np.max(np.abs(d2_base)))
    for k in (lo + 3, a_in - 1, a_in, b_in, b_in + 1, hi - 3):
        assert abs(float(d2_pert[k - 1] - d2_base[k - 1])) < 0.05 * max_d2_base

    # Direct call to delay_arm_dofs matches perturb output on identity tau.
    q_direct = W.delay_arm_dofs(model, base.q, base.q.copy(), t_idx, ww_a, ("shoulder",), arm_phase)
    assert np.allclose(q_direct[:, sh], q[:, sh], atol=1e-12)


def test_resample_q_preserves_quat_unit_norm_across_hemisphere_flip_and_clamps_joint_limits(model):
    """Resampling across a root quaternion sign flip preserves unit norm/orientation and clamps limited hinges."""
    n = 200
    Q = pose_table(model, n, hip_pitch_r=-0.3, hip_pitch_l=-0.3, knee_r=0.6, knee_l=0.6, ankle_r=-0.3, ankle_l=-0.3)
    t_idx = np.arange(n, dtype=float)
    theta = 0.4 * np.sin(2.0 * np.pi * t_idx / float(n))
    Q[:, 3] = np.cos(0.5 * theta)
    Q[:, 4] = 0.0
    Q[:, 5] = 0.0
    Q[:, 6] = np.sin(0.5 * theta)

    # Introduce a sharp V-bounce at the lower limit of knee_r (range [0, 2.5]) so unconstrained cubic undershoots < 0.
    kn = _joint_qpos_col(model, "knee_r")
    Q[79:81, kn] = 0.0

    # Flip root quaternion hemisphere mid-clip (k >= 100).
    Q_flip = Q.copy()
    Q_flip[100:, 3:7] *= -1.0

    # Strictly monotone non-integer warp hitting tau[79] ~ 79.47 and tau[99] = 99.50 across the flip.
    tau = np.clip(t_idx + 0.5 * np.sin(np.pi * t_idx / float(n - 1)), 0.0, float(n - 1))

    q_unclamped = W.resample_q(model, Q_flip, tau, clamp_limits=False)
    assert float(q_unclamped[:, kn].min()) < -1e-3

    q_res = W.resample_q(model, Q_flip, tau)
    norms = np.linalg.norm(q_res[:, 3:7], axis=1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-12

    # Smooth orientation matching analytic rotation at tau (no 180-deg flip artifact across k=100).
    theta_tau = 0.4 * np.sin(2.0 * np.pi * tau / float(n))
    q_true = np.column_stack([np.cos(0.5 * theta_tau), np.zeros(n), np.zeros(n), np.sin(0.5 * theta_tau)])
    dots = np.clip(np.abs(np.sum(q_res[:, 3:7] * q_true, axis=1)), 0.0, 1.0)
    ang_err = 2.0 * np.arccos(dots)
    assert float(ang_err.max()) < 1e-3
    step_dots = np.clip(np.abs(np.sum(q_res[:-1, 3:7] * q_res[1:, 3:7], axis=1)), 0.0, 1.0)
    assert float((2.0 * np.arccos(step_dots)).max()) < 0.02

    # Limited hinges must never exceed m.jnt_range (kills skipping clamp_joint_limits in resample_q).
    for j in range(1, model.njnt):
        if bool(model.jnt_limited[j]):
            qa = int(model.jnt_qposadr[j])
            lo_r, hi_r = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            below = float(np.maximum(lo_r - q_res[:, qa], 0.0).max())
            above = float(np.maximum(q_res[:, qa] - hi_r, 0.0).max())
            assert max(below, above) == 0.0

    # Direct clamp_joint_limits check on out-of-range values.
    q_bad = Q.copy()
    q_bad[10, kn] = -0.25
    q_bad[20, kn] = 3.25
    W.clamp_joint_limits(model, q_bad)
    assert q_bad[10, kn] == 0.0 and q_bad[20, kn] == 2.5


# ------------------------------------------------------------------ combined perturbations and recorded effects
def _rich_base(model, period: float = 80.0):
    """Toy jump whose knee and shoulder move smoothly, so a wrong time map shows up in the value."""
    Q, flags = jump(model)
    k = np.arange(N, dtype=float)
    for nm in ("knee_r", "knee_l"):
        Q[:, _joint_qpos_col(model, nm)] = 0.6 + 0.1 * np.sin(2.0 * np.pi * k / 50.0)
    Q[:, _joint_qpos_col(model, "shoulder")] = 0.5 * np.sin(2.0 * np.pi * k / period)
    return Q, flags, reference(model, Q, flags)


def test_takeoff_shift_with_arm_phase_and_crouch_follow_the_time_warp(model):
    """With a shifted take-off the arm delay and the crouch are applied to the *warped* motion (kills arm
    ignoring tau and crouch scaling the unwarped base)."""
    Q, flags, base = _rich_base(model)
    p = G.Perturbation(takeoff_shift=10, flight_scale=0.9, crouch=1.12, arm_phase=15)
    rep: dict = {}
    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",), report=rep)
    (f0,), (f1,) = flights(flags), flights(fl)
    assert f1.a != f0.a
    wins = windows([f1], base.n, 90, 3)
    tau = W.build_time_warp(base.n, [f0], [f1], wins, edge=3, inset=2)
    assert float(np.abs(tau - np.arange(N)).max()) > 3.0          # the warp really moves time here
    q_warped = W.resample_q(model, base.q, tau)

    ww_a = W.window_envelope(base.n, wins, 80, edge=3, inset=2)
    # the delay shifts the input time of the warp: tau_arm(t) = tau(t - a * ww(t))
    tau_arm = np.clip(CubicSpline(np.arange(N, dtype=float), tau)(np.clip(np.arange(N) - 15.0 * ww_a, 0.0, N - 1.0)),
                      0.0, N - 1.0)
    sh = _joint_qpos_col(model, "shoulder")
    assert float(np.max(np.abs(q[:, sh] - 0.5 * np.sin(2.0 * np.pi * tau_arm / 80.0)))) < 3e-3

    w = _crouch_w(base.n, fl, wins)
    for nm in ("knee_r", "knee_l"):
        c = _joint_qpos_col(model, nm)
        assert np.allclose(q[:, c], q_warped[:, c] * (1.0 + 0.12 * w), atol=1e-12, rtol=0.0)
        # and it is not the crouch of the unwarped base
        assert float(np.max(np.abs(q[:, c] - base.q[:, c] * (1.0 + 0.12 * w)))) > 1e-2
    # feet targets follow the warped (not the crouched) motion
    for fi in range(flags.shape[1]):
        assert np.allclose(qf[fi], q_warped, atol=1e-12)
    # what was applied is recorded
    assert rep["warp"]["kind"] == "c2_bspline" and rep["warp"]["min_dtau"] > 0.0
    assert rep["crouch"]["blend"] == 60 and 0.0 < rep["crouch"]["mean_stance_weight"] <= 1.0
    assert rep["arm"]["max_delay_samples"] == pytest.approx(15.0)


def _crouch_w(n, flags, wins):
    """The crouch weight ``perturb`` applies: stance ramps x window ramps (60 samples each)."""
    return W.stance_envelope(n, flags, 60) * W.window_envelope(n, wins, 60, edge=3, inset=2)


def test_default_crouch_envelope_strength_is_pinned():
    """The effective crouch strength is a documented property, not an accident: with the default 60-sample ramps in
    the 86-sample pad the mean stance weight inside a window is 0.30 here and 0.43 on keys46 (the old 30-sample raised cosine had
    0.71); 30 / 45 / 40-sample variants and a x1.65 gain were measured to cost the solver (FLIGHT_SOLVER.md), so
    the default is pinned and any change must come with new measurements (kills ``crouch_blend`` drift)."""
    import inspect
    assert inspect.signature(G.perturb).parameters["crouch_blend"].default == 60
    assert inspect.signature(G.perturb).parameters["arm_blend"].default == 80
    n, edge, inset = 700, 3, 2
    flags = np.ones((n, 2), bool)
    flags[300:360] = False
    wins = windows(flights(flags, 6), n, 90, edge)
    inner = W.window_envelope(n, wins, 1, edge=edge, inset=inset) > 0
    w = W.stance_envelope(n, flags, 60) * W.window_envelope(n, wins, 60, edge=edge, inset=inset)
    sel = flags.any(1) & inner
    assert 0.25 < float(w[sel].mean()) < 0.35        # this geometry; keys46 (several flights per window) 0.43
    assert 0.6 < float(w.max()) < 0.8 and float(w[~inner].max()) == 0.0   # the ramps overlap: no plateau at all
    assert int((w >= 0.99).sum()) == 0


def test_crouch_is_clipped_to_joint_range_and_clip_is_recorded(model):
    """A crouch that would push a limited joint past its range is clipped (only the crouch dofs, only where the
    envelope is non-zero) and the clip is recorded with its largest excess (kills the clip being dropped)."""
    Q, flags = jump(model)
    kn = _joint_qpos_col(model, "knee_r")
    Q[:, kn] = 2.2                                              # range [0, 2.5]; x1.5 -> 3.3
    sp = _joint_qpos_col(model, "spine")
    base = reference(model, Q, flags)
    rep: dict = {}
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.5, arm_phase=0)
    q, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep, crouch_margin=None)
    assert float(q[:, kn].max()) <= 2.5 and float(q[:, kn].max()) == pytest.approx(2.5)
    rec = rep["clamp"]["crouch"]["knee_r"]
    assert rec["cells"] > 0
    assert rec["max_excess"] == pytest.approx(2.2 * (1.0 + 0.5 * rep["crouch"]["max_weight"]) - 2.5)
    assert list(rep["clamp"]["crouch"]) == ["knee_r"]         # nothing else was touched
    assert np.array_equal(q[:, sp], base.q[:, sp])


def test_clamp_joint_limits_touches_only_requested_joints_and_rows(model):
    n = 20
    q = np.zeros((n, model.nq))
    kn, kl = _joint_qpos_col(model, "knee_r"), _joint_qpos_col(model, "knee_l")
    q[:, kn] = -1.0
    q[:, kl] = -1.0
    rows = np.zeros(n, bool)
    rows[5:10] = True
    stats: dict = {}
    W.clamp_joint_limits(model, q, cols=[kn], rows=rows, stats=stats)
    assert np.all(q[5:10, kn] == 0.0) and np.all(q[:5, kn] == -1.0) and np.all(q[10:, kn] == -1.0)
    assert np.all(q[:, kl] == -1.0)
    assert stats == {"knee_r": {"cells": 5, "max_excess": 1.0}}


def test_resample_clip_inside_perturb_is_applied_and_recorded(model):
    """A cubic resample that undershoots a joint limit inside a warped window is clipped by ``perturb`` and the
    clip is recorded (kills ``clamp_limits=False`` in the perturb call)."""
    Q, flags = jump(model, hump=0.0)
    kn = _joint_qpos_col(model, "knee_r")
    Q[:, kn] = 0.6
    Q[A - 45:A - 43, kn] = 0.0                                  # sharp V at the lower limit, inside the warped stance
    base = reference(model, Q, flags)
    rep: dict = {}
    p = G.Perturbation(takeoff_shift=9, flight_scale=1.0, crouch=1.0, arm_phase=0)
    q, fl, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep)
    assert float(q[:, kn].min()) >= 0.0
    assert rep["clamp"]["resample"].get("knee_r", {}).get("cells", 0) > 0


def test_arm_delay_is_clipped_to_joint_range_and_recorded(model):
    Q, flags = jump(model)
    sh = _joint_qpos_col(model, "shoulder")                    # range [-3, 3]
    Q[:, sh] = 0.0
    Q[A - 75:A - 60, sh] = 3.0                                  # plateau at the limit: the cubic overshoots at its edges
    base = reference(model, Q, flags)
    rep: dict = {}
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.0, arm_phase=7)
    q, _, _ = G.perturb(model, base, p, crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep)
    assert float(q[:, sh].max()) <= 3.0 and float(q[:, sh].min()) >= -3.0
    assert rep["clamp"]["arm"].get("shoulder", {}).get("cells", 0) > 0


# ------------------------------------------------------------------ the accepted range never degrades silently
def test_validate_documents_and_enforces_the_accepted_range():
    assert (G.MAX_TAKEOFF_SHIFT, G.MAX_ARM_PHASE) == (40, 40)          # documented in FLIGHT_SOLVER.md
    ok = dict(flight_scale=1.0, crouch=1.0, arm_phase=0)
    with pytest.raises(ValueError):
        G.Perturbation.of({"takeoff_shift": 41})
    with pytest.raises(ValueError):
        G.Perturbation.of({"arm_phase": -41})
    G.Perturbation.of({"takeoff_shift": 40, "arm_phase": -40})
    G.Perturbation(takeoff_shift=G.MAX_TAKEOFF_SHIFT, **ok).validate()
    G.Perturbation(takeoff_shift=-G.MAX_TAKEOFF_SHIFT, **ok).validate()
    with pytest.raises(ValueError):
        G.Perturbation(takeoff_shift=G.MAX_TAKEOFF_SHIFT + 1, **ok).validate()
    G.Perturbation(arm_phase=G.MAX_ARM_PHASE).validate()
    with pytest.raises(ValueError):
        G.Perturbation(arm_phase=G.MAX_ARM_PHASE + 1).validate()


def test_accepted_range_is_monotone_or_refused_never_silently_degraded(model):
    """Sweep the whole accepted range: every candidate either carries a strictly increasing C2 warp (and a
    record saying so) or raises ``PhaseError``; nothing returns a backwards or C1 warp."""
    Q, flags, base = _rich_base(model)
    n_ok = n_refused = 0
    m_ = G.MAX_TAKEOFF_SHIFT
    for sh in range(-m_, m_ + 1, 8):
        for sc in (0.5, 0.75, 1.0, 1.2, 2.0):
            for ap in (-G.MAX_ARM_PHASE, 0, 15):
                p = G.Perturbation(takeoff_shift=sh, flight_scale=sc, crouch=1.1, arm_phase=ap)
                p.validate()
                rep: dict = {}
                try:
                    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",),
                                          report=rep)
                except PhaseError:
                    n_refused += 1
                    continue
                n_ok += 1
                assert np.isfinite(q).all() and np.isfinite(qf).all()
                w = rep["warp"]
                assert w["kind"] in ("identity", "c2_bspline")
                if w["kind"] == "c2_bspline":
                    assert w["min_dtau"] > 0.0
                    assert w["d1_join_err"] < 4e-4 and w["d2_join_max"] < 4e-4
                (f0,) = flights(flags)
                fl1 = flights(fl)
                if fl1:
                    tau = W.build_time_warp(N, [f0], fl1, windows(fl1, N, 90, 3), edge=3, inset=2)
                    assert float(np.diff(tau).min()) > 0.0
    assert n_ok > 60 and n_refused > 0


def test_time_warp_raises_where_the_c2_warp_does_not_exist():
    n, f0 = 420, Flight(180, 239)
    for a1 in (150, 270):                                         # shift -30 and +90 against a 90-sample pad
        f1 = Flight(a1, a1 + 59)
        wins = windows([f1], n, pad=60, edge=3)
        try:
            tau = W.build_time_warp(n, [f0], [f1], wins, edge=3, inset=2)
        except PhaseError:
            continue
        assert float(np.diff(tau).min()) > 0.0                     # if it exists it is strictly increasing


def test_arm_delay_that_runs_time_backwards_raises(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    wins = windows(flights(flags), n, 90, 3)
    ww = W.window_envelope(n, wins, 8, edge=3, inset=2)          # a very short arm ramp
    tau = np.arange(n, dtype=float)
    with pytest.raises(PhaseError, match="backwards"):
        W.delay_arm_dofs(model, base.q, base.q.copy(), tau, ww, ("shoulder",), 60)
    W.delay_arm_dofs(model, base.q, base.q.copy(), tau, ww, ("shoulder",), 2)     # a gentle delay is fine
    t = np.arange(n, dtype=float)
    edge_ww = np.clip(1.0 - t / 60.0, 0.0, 1.0)                    # a window that starts at the clip start: x < 0
    with pytest.raises(PhaseError, match="backwards"):
        W.delay_arm_dofs(model, base.q, base.q.copy(), t, edge_ww, ("shoulder",), 10)
    flat = np.full(n, 100.0)                                       # a stalled time map (zero steps) is refused too
    with pytest.raises(PhaseError, match="backwards"):
        W.delay_arm_dofs(model, base.q, base.q.copy(), flat, W.window_envelope(n, wins, 80, edge=3, inset=2), ("shoulder",), 5)


def test_flag_sync_rounds_to_nearest_and_leaves_frozen_band_alone(model):
    n = 600
    fl_base = np.ones((n, 2), dtype=bool)
    fl_base[150:200] = False
    fl_base[320:370] = False
    k_sw0 = 260
    fl_base[200:k_sw0, 0] = True
    fl_base[200:k_sw0, 1] = False
    fl_base[k_sw0:320, 0] = False
    fl_base[k_sw0:320, 1] = True
    fl0 = flights(fl_base, 6)
    fl_sh = shift_flags(fl_base, [(13, 13), (13, 13)], 6)
    fl1 = flights(fl_sh, 6)
    wins = windows(fl1, n, pad=90, edge=3)
    tau = W.build_time_warp(n, fl0, fl1, wins, edge=3, inset=2)
    out = W.warp_stance_flags(fl_base, fl_sh, fl0, fl1, wins, tau, edge=3, inset=2)
    mid = np.arange(fl1[0].b + 1, fl1[1].a)
    first_rint = int(mid[np.nonzero(np.rint(tau[mid]) >= k_sw0)[0][0]])
    first_floor = int(mid[np.nonzero(np.floor(tau[mid]) >= k_sw0)[0][0]])
    assert first_rint != first_floor                              # this case separates rint from floor
    on_left = np.nonzero(out[mid, 1])[0]
    assert int(mid[on_left[0]]) == first_rint
    # Sentinel: flags_shifted differing from the base inside the frozen band must come back untouched there.
    ((lo, hi),) = windows(fl1[:1], n, pad=90, edge=3)[:1]
    sentinel = fl_sh.copy()
    a_in, b_in = lo + 5, hi - 5
    sentinel[lo + 2:a_in] = ~fl_base[lo + 2:a_in]
    out2 = W.warp_stance_flags(fl_base, sentinel, fl0, fl1, [(lo, hi)], tau, edge=3, inset=2)
    assert np.array_equal(out2[:a_in], sentinel[:a_in])


# ------------------------------------------------------------------ arm delay as a composition of the time map
def test_arm_delay_is_tau_of_shifted_time_and_accepts_what_the_offset_form_refused(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    wins = windows(flights(flags), n, 90, 3)
    ww = W.window_envelope(n, wins, 80, edge=3, inset=2)
    t = np.arange(n, dtype=float)
    sh = _joint_qpos_col(model, "shoulder")
    # a smooth non-trivial warp: composition and offset differ by a * (tau' - 1) * ww samples (about 3.7 here)
    tau = t + 6.0 * np.sin(2.0 * np.pi * t / 150.0)
    out = W.delay_arm_dofs(model, base.q, base.q.copy(), tau, ww, ("shoulder",), 15)
    x = np.clip(t - 15.0 * ww, 0.0, n - 1.0)
    spec = CubicSpline(t, base.q[:, sh])(np.clip(CubicSpline(t, tau)(x), 0.0, n - 1.0))      # tau(t - a*ww), cubic
    sel = ww > 0
    assert float(np.max(np.abs(out[sel, sh] - spec[sel]))) < 1e-12
    want = 0.5 * np.sin(2.0 * np.pi * np.clip(np.interp(x, t, tau), 0.0, n - 1.0) / 80.0)
    assert float(np.max(np.abs(out[sel, sh] - want[sel]))) < 3e-3
    offset = 0.5 * np.sin(2.0 * np.pi * np.clip(tau - 15.0 * ww, 0.0, n - 1.0) / 80.0)
    assert float(np.max(np.abs(out[sel, sh] - offset[sel]))) > 5e-2        # not the offset form
    # a slow warp (tau' = 0.5) with a 30-sample delay: tau - a*ww runs backwards, tau(t - a*ww) does not
    slow = 0.5 * t + 50.0
    assert float(np.min(np.diff(slow - 30.0 * ww))) < 0.0
    out2 = W.delay_arm_dofs(model, base.q, base.q.copy(), slow, ww, ("shoulder",), 30)
    want2 = 0.5 * np.sin(2.0 * np.pi * (0.5 * np.clip(t - 30.0 * ww, 0.0, n - 1.0) + 50.0) / 80.0)
    assert float(np.max(np.abs(out2[sel, sh] - want2[sel]))) < 3e-3
    assert np.array_equal(out2[~sel], base.q[~sel])


# ------------------------------------------------------------------ recorded values are pinned
def test_time_warp_report_records_the_worst_case_over_all_windows_and_joins():
    n, edge, inset = 1100, 3, 2
    f0 = [Flight(200, 259), Flight(700, 759)]
    f1 = [Flight(230, 274), Flight(692, 751)]            # window 1: large shift (worst joins, tau' range), window 2 mild
    wins = windows(f1, n, pad=90, edge=edge)
    assert len(wins) == 2
    rep: dict = {}
    tau = W.build_time_warp(n, f0, f1, wins, edge=edge, inset=inset, report=rep)
    d1, d2, dmin, dmax = [], [], [], []
    for lo, hi in wins:
        a, b = lo + edge + inset, hi - edge - inset
        d1 += [abs(tau[a + 1] - tau[a] - 1.0), abs(tau[b] - tau[b - 1] - 1.0)]
        d2 += [abs(tau[a + 1] - 2.0 * tau[a] + tau[a - 1]), abs(tau[b + 1] - 2.0 * tau[b] + tau[b - 1])]
        dd = np.diff(tau[a:b + 1])
        dmin.append(dd.min())
        dmax.append(dd.max())
    assert rep["kind"] == "c2_bspline" and rep["windows"] == 2
    assert rep["d1_join_err"] == pytest.approx(max(d1), abs=1e-15)
    assert min(d1) < max(d1) * 0.9                                   # the four joins really differ
    assert rep["d2_join_max"] == pytest.approx(max(d2), abs=1e-15)
    assert rep["min_dtau"] == pytest.approx(min(dmin), abs=1e-15) and rep["max_dtau"] == pytest.approx(max(dmax), abs=1e-15)
    assert min(dmin) < 0.9 and max(dmax) > 1.1
    assert int(np.argmax(d1)) < 2 and int(np.argmin(dmin)) == 0 and int(np.argmax(dmax)) == 0   # worst case is in window 1


def test_time_warp_refuses_an_outer_pad_of_one_sample_at_either_end():
    n, edge, inset = 600, 3, 2
    f0 = Flight(205, 264)
    for f1, wins in ((Flight(201, 260), [(195, 330)]), (Flight(208, 267), [(195, 273)])):
        # lo + 5 = 200 -> pad 1 in front; hi - 5 = 268 -> pad 1 behind (first / second case)
        with pytest.raises(PhaseError, match="shorter than 2"):
            W.build_time_warp(n, [f0], [f1], wins, edge=edge, inset=inset)


def test_flag_sync_first_segment_ends_before_the_base_take_off():
    """A shifted take-off with a squeezed pad maps the last pre-flight sample to a base time that rounds onto the base
    take-off itself; its flag must stay the stance flag, not the flight flag."""
    n = 600
    fb = np.ones((n, 2), dtype=bool)
    fb[150:200] = False
    fb[320:370] = False
    fl0 = flights(fb, 6)
    fs = shift_flags(fb, [(32, 40), (32, 40)], 6)
    fl1 = flights(fs, 6)
    wins = windows(fl1, n, pad=90, edge=3)
    tau = W.build_time_warp(n, fl0, fl1, wins, edge=3, inset=2)
    k = fl1[0].a - 1
    assert int(np.rint(tau[k])) == fl0[0].a                       # this case maps onto the base take-off sample
    out = W.warp_stance_flags(fb, fs, fl0, fl1, wins, tau, edge=3, inset=2)
    assert out[k].all() and not out[fl1[0].a].any()


# ------------------------------------------------------------------ limits are clamped only where perturb acted
def test_clamp_uses_a_zero_tolerance_and_counts_each_cell(model):
    n = 6
    q = np.zeros((n, model.nq))
    kn = _joint_qpos_col(model, "knee_r")                         # range [0, 2.5]
    q[:, kn] = 1.0
    q[1, kn] = 2.5 + 5e-4
    q[3, kn] = -2e-4
    stats: dict = {}
    W.clamp_joint_limits(model, q, cols=[kn], stats=stats)
    assert q[1, kn] == 2.5 and q[3, kn] == 0.0
    assert stats["knee_r"]["cells"] == 2 and stats["knee_r"]["max_excess"] == pytest.approx(5e-4)


def test_limits_are_clamped_only_in_the_rows_and_joints_perturb_acted_on(model):
    """A base that already leaves a joint's range outside what ``perturb`` modifies stays bit-for-bit as it was
    (kills clamping all rows after the resample / crouch, and all joints after the arm delay)."""
    Q, flags, base0 = _rich_base(model)
    kr, kl = _joint_qpos_col(model, "knee_r"), _joint_qpos_col(model, "knee_l")
    Q[:, kr] = -0.4                                            # below the range [0, 2.5] everywhere
    Q[:, kl] = -0.3
    base = reference(model, Q, flags)
    # arm delay only: shoulder is clamped, the knees (not an arm dof) are not
    q, _, _ = G.perturb(model, base, G.Perturbation(0, 1.0, 1.0, 12), crouch_dofs=("knee_l",), arm_dofs=("shoulder",))
    assert np.array_equal(q[:, kr], base.q[:, kr]) and np.array_equal(q[:, kl], base.q[:, kl])
    # warp only: rows the warp did not move stay as they were (outside the windows)
    q, fl, _ = G.perturb(model, base, G.Perturbation(14, 1.0, 1.0, 0), crouch_dofs=("knee_l",), arm_dofs=("shoulder",))
    wins = windows(flights(fl), base.n, 90, 3)
    outside = np.ones(base.n, bool)
    for lo, hi in wins:
        outside[lo:hi + 1] = False
    assert outside.any() and np.array_equal(q[outside][:, kr], base.q[outside][:, kr])
    assert np.array_equal(q[outside][:, kl], base.q[outside][:, kl])
    # crouch: the crouch dof is clamped where the envelope acts (rows with weight), untouched elsewhere; others never
    rep: dict = {}
    q, fl, _ = G.perturb(model, base, G.Perturbation(0, 1.0, 1.3, 0), crouch_dofs=("knee_l",), arm_dofs=("shoulder",),
                         report=rep)
    wins = windows(flights(fl), base.n, 90, 3)
    w = _crouch_w(base.n, fl, wins)
    assert (w > 0).any() and (w == 0).any()
    assert np.all(q[w > 0, kl] == 0.0)                           # clamped to the lower limit where it acted
    assert np.array_equal(q[w == 0][:, kl], base.q[w == 0][:, kl])
    assert np.array_equal(q[:, kr], base.q[:, kr])


def test_report_pins_crouch_and_arm_records_and_the_identity_warp_label(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    rep: dict = {}
    q, fl, _ = G.perturb(model, base, G.Perturbation(0, 1.0, 1.15, 12), crouch_dofs=("knee_r", "knee_l"),
                         arm_dofs=("shoulder",), report=rep)
    assert rep["warp"]["kind"] == "identity" and rep["warp"]["windows"] == 0           # crouch + arm only
    wins = windows(flights(fl), n, 90, 3)
    w = _crouch_w(n, fl, wins)
    inner = np.zeros(n, bool)
    for lo, hi in wins:
        inner[lo + 5: hi - 5 + 1] = True
    st = fl.any(1) & inner
    assert rep["crouch"]["mean_stance_weight"] == pytest.approx(float(w[st].mean()), abs=1e-15)
    assert float(w[st].mean()) < float(w[w > 0].mean()) - 1e-3           # the zero-weight ends are part of the mean
    assert rep["crouch"]["samples_ge_0.99"] == int((w >= 0.99).sum()) and int((w > 0).sum()) > 0
    ww = W.window_envelope(n, wins, 80, edge=3, inset=2)
    assert rep["arm"]["samples_full_delay"] == int((ww >= 0.99).sum()) and int((ww >= 0.99).sum()) < int((ww > 0).sum())
    assert rep["arm"]["max_delay_samples"] == pytest.approx(12.0 * float(ww.max()))
    # a base without any flight has no window: nothing is delayed and the record says so
    q2, fl2, _ = G.perturb(model, reference(model, Q, np.ones_like(flags)), G.Perturbation(0, 1.0, 1.0, 12),
                           crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=(rep2 := {}))
    assert rep2["arm"]["max_delay_samples"] == 0.0 and rep2["arm"]["samples_full_delay"] == 0
    rep3: dict = {}
    G.perturb(model, base, G.Perturbation(10, 0.9, 1.0, 0), crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep3)
    assert rep3["warp"]["kind"] == "c2_bspline" and rep3["warp"]["windows"] == 1


def test_arm_delay_with_a_negative_phase_is_the_mirror_composition_and_is_not_skipped(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    wins = windows(flights(flags), n, 90, 3)
    ww = W.window_envelope(n, wins, 80, edge=3, inset=2)
    t = np.arange(n, dtype=float)
    sh = _joint_qpos_col(model, "shoulder")
    tau = t + 6.0 * np.sin(2.0 * np.pi * t / 150.0)
    sel = ww > 0
    out = W.delay_arm_dofs(model, base.q, base.q.copy(), tau, ww, ("shoulder",), -15)
    x = np.clip(t + 15.0 * ww, 0.0, n - 1.0)                      # arm_phase < 0 advances the arm
    spec = CubicSpline(t, base.q[:, sh])(np.clip(CubicSpline(t, tau)(x), 0.0, n - 1.0))
    assert float(np.max(np.abs(out[sel, sh] - spec[sel]))) < 1e-12
    assert float(np.max(np.abs(out[sel, sh] - base.q[sel, sh]))) > 1e-2      # the delay is really applied
    pos = W.delay_arm_dofs(model, base.q, base.q.copy(), tau, ww, ("shoulder",), 15)
    assert float(np.max(np.abs(out[sel, sh] - pos[sel, sh]))) > 1e-2         # and it is not the positive one
    assert np.array_equal(out[~sel], base.q[~sel])


def test_mean_stance_weight_uses_the_warped_flags_under_a_non_identity_warp(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    rep: dict = {}
    q, fl, _ = G.perturb(model, base, G.Perturbation(10, 0.9, 1.15, 0), crouch_dofs=("knee_r", "knee_l"),
                         arm_dofs=("shoulder",), report=rep)
    assert rep["warp"]["kind"] == "c2_bspline"
    assert not np.array_equal(fl, flags)                                 # the warp moved the flags
    wins = windows(flights(fl), n, 90, 3)
    w = _crouch_w(n, fl, wins)
    inner = np.zeros(n, bool)
    for lo, hi in wins:
        inner[lo + 5: hi - 5 + 1] = True
    want = float(w[fl.any(1) & inner].mean())
    from_base = float(w[flags.any(1) & inner].mean())
    assert abs(want - from_base) > 1e-4                                        # the two readings differ here
    assert rep["crouch"]["mean_stance_weight"] == pytest.approx(want, abs=1e-15)


def test_max_delay_samples_is_unsigned_for_either_sign_of_arm_phase(model):
    Q, flags, base = _rich_base(model)
    n = base.n
    out = {}
    for a in (12, -12):
        rep: dict = {}
        G.perturb(model, base, G.Perturbation(0, 1.0, 1.15, a), crouch_dofs=("knee_r",), arm_dofs=("shoulder",),
                  report=rep)
        out[a] = rep["arm"]["max_delay_samples"]
    assert out[12] > 0.0 and out[-12] == out[12]


def test_min_arm_dtau_is_recorded_next_to_min_dtau_and_matches_an_independent_computation(model):
    """``rep["warp"]["min_arm_dtau"]`` is the smallest step of the arm time map ``tau(t - a ww(t))`` (issue 74 item 6):
    recomputed here from ``tau`` and the envelope, and ``None`` without an arm delay. (A delay that raises writes no
    run.json record; the error message carries the number.)"""
    Q, flags, base = _rich_base(model)
    n = base.n
    for arm in (12, -12, 30):
        rep: dict = {}
        q, fl, _ = G.perturb(model, base, G.Perturbation(10, 0.9, 1.0, arm), crouch_dofs=("knee_r",),
                             arm_dofs=("shoulder",), report=rep)
        fl0, fl1 = flights(base.contact_flags), flights(fl)
        wins = windows(fl1, n, 90, 3)
        tau = W.build_time_warp(n, fl0, fl1, wins, edge=3, inset=2)
        ww = W.window_envelope(n, wins, 80, edge=3, inset=2)
        t = np.arange(n, dtype=float)
        raw = CubicSpline(t, tau)(np.clip(t - arm * ww, 0.0, n - 1.0))
        assert rep["warp"]["min_arm_dtau"] == pytest.approx(float(np.diff(raw).min()), abs=1e-12)
        assert 0.0 < rep["warp"]["min_arm_dtau"] < 1.0 and rep["warp"]["min_dtau"] > 0.0
    larger = {}
    for arm in (6, 30):
        rep = {}
        G.perturb(model, base, G.Perturbation(10, 0.9, 1.0, arm), crouch_dofs=("knee_r",), arm_dofs=("shoulder",),
                  report=rep)
        larger[arm] = rep["warp"]["min_arm_dtau"]
    assert larger[30] < larger[6] < 1.0            # a longer delay leaves a smaller step
    rep0: dict = {}
    G.perturb(model, base, G.Perturbation(10, 0.9, 1.0, 0), crouch_dofs=("knee_r",), arm_dofs=("shoulder",), report=rep0)
    assert rep0["warp"]["min_arm_dtau"] is None and rep0["arm"] is None
    rep1: dict = {}
    G.perturb(model, base, G.Perturbation(10, 0.9, 1.0, 12), crouch_dofs=("knee_r",), arm_dofs=(), report=rep1)
    assert rep1["warp"]["min_arm_dtau"] is None          # no arm hinge: no delay applied
