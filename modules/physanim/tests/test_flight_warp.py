"""Unit and mutant-killing tests for C2 flight time-warping, envelopes, resampling, and phase delay."""
from __future__ import annotations

import numpy as np
import pytest

from flight_toy import A, B, N, jump, reference
from helpers import grounded, pose_table
from physanim.flight import generate as G
from physanim.flight import warp as W
from physanim.flight.phases import Flight, flights, shift_flags, windows


def _joint_qpos_col(model, name: str) -> int:
    return int(model.jnt_qposadr[model.joint(name).id])


def test_identity_perturbation_is_exact_noop(model):
    Q, flags = jump(model)
    base = reference(model, Q, flags)
    p = G.Perturbation(takeoff_shift=0, flight_scale=1.0, crouch=1.0, arm_phase=0)
    q, fl, qf = G.perturb(model, base, p, crouch_dofs=("knee_r", "knee_l"), arm_dofs=("shoulder",))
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
    d1_a = float(tau[a_in + 1] - tau[a_in])
    d1_b = float(tau[b_in] - tau[b_in - 1])
    d2_a = float(tau[a_in + 1] - 2.0 * tau[a_in] + tau[a_in - 1])
    d2_b = float(tau[b_in + 1] - 2.0 * tau[b_in] + tau[b_in - 1])
    assert abs(d1_a - 1.0) < 5e-3
    assert abs(d1_b - 1.0) < 5e-3
    assert abs(d2_a) < 5e-3
    assert abs(d2_b) < 5e-3

    # Extreme shift where average slope on [a_in, f1.a] is 11/46 < 1/3, forcing cubic overshoot -> PCHIP fallback.
    f1_ext = Flight(215, 274)
    wins_ext = windows([f1_ext], n, pad=50, edge=edge)
    ((lo_e, hi_e),) = wins_ext
    a_e = lo_e + edge + inset
    b_e = hi_e - edge - inset
    tau_ext = W.build_time_warp(n, [f0], [f1_ext], wins_ext, edge=edge, inset=inset)
    assert tau_ext[f1_ext.a] == pytest.approx(float(f0.a), abs=1e-12)
    assert tau_ext[f1_ext.b] == pytest.approx(float(f0.b), abs=1e-12)
    assert float(np.diff(tau_ext).min()) > 0.0
    assert np.array_equal(tau_ext[:a_e + 1], np.arange(a_e + 1, dtype=float))
    assert np.array_equal(tau_ext[b_e:], np.arange(b_e, n, dtype=float))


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
