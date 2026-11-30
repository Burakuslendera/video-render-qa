"""Flight solver building blocks: banded Cholesky, qpos arithmetic, phases, the centroidal planner."""
import mujoco
import numpy as np
import pytest

from physanim.flight import band, centroidal, kin
from physanim.flight.phases import PhaseError, flights, shift_flags, windows


# ------------------------------------------------------------------ band

def _random_band(rng, B, n, p, m):
    A = np.zeros((B, n, p + 1, m, m))
    for j in range(1, p + 1):
        A[:, j:, j] = rng.normal(size=(B, n - j, m, m)) * 0.3
    for i in range(n):
        X = rng.normal(size=(B, m, m))
        A[:, i, 0] = X @ np.swapaxes(X, -1, -2) + (4 * p + 2) * np.eye(m)
    return A


def test_band_matches_dense():
    rng = np.random.default_rng(1)
    A = _random_band(rng, 3, 9, 4, 3)
    b = rng.normal(size=(3, 9, 3))
    x = band.solve(A, b)
    for j in range(3):
        D = band.to_dense(A)[j]
        assert np.allclose(D, D.T)
        assert np.allclose(D @ x[j].ravel(), b[j].ravel(), atol=1e-9)


def test_band_rejects_indefinite():
    A = np.zeros((1, 3, 2, 1, 1))
    A[0, :, 0, 0, 0] = [1.0, -1.0, 1.0]
    with pytest.raises(band.BandError):
        band.cholesky(A)


# ------------------------------------------------------------------ kin

def test_diff_integrate_match_mujoco(model):
    rng = np.random.default_rng(2)
    m = model
    q1 = np.tile(m.qpos0, (4, 1)) + 0.0
    q1[:, 3:7] = rng.normal(size=(4, 4))
    q1[:, 3:7] /= np.linalg.norm(q1[:, 3:7], axis=1, keepdims=True)
    q1[:, 7:] = rng.uniform(-0.3, 0.3, size=(4, m.nq - 7))
    v = rng.normal(size=(4, m.nv)) * 0.2
    q2 = kin.integrate_pos(q1, v, 0.5)
    for k in range(4):
        ref = q1[k].copy()
        mujoco.mj_integratePos(m, ref, v[k], 0.5)
        assert np.allclose(q2[k], ref, atol=1e-12)
        back = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, back, 0.5, q1[k], q2[k])
        assert np.allclose(kin.diff_pos(q1[k:k + 1], q2[k:k + 1], 0.5)[0], back, atol=1e-10)


def test_fd_vel_acc_of_constant_rate(model):
    m = model
    v = np.zeros(m.nv)
    v[0], v[7] = 0.3, 1.0
    Q = [m.qpos0.copy()]
    for _ in range(6):
        Q.append(kin.integrate_pos(Q[-1][None], v[None], 1 / 600)[0])
    V, A = kin.fd_vel_acc(np.array(Q), 1 / 600)
    assert np.allclose(V, v, atol=1e-9)
    assert np.allclose(A, 0, atol=1e-6)


# ------------------------------------------------------------------ phases

def _flags(n, runs):
    f = np.ones((n, 2), bool)
    for a, b in runs:
        f[a:b + 1] = False
    return f


def test_flights_and_open_flight():
    assert [(x.a, x.b) for x in flights(_flags(100, [(30, 45)]))] == [(30, 45)]
    with pytest.raises(PhaseError):
        flights(_flags(100, [(0, 10)]))
    with pytest.raises(PhaseError):
        flights(np.ones((10, 2)))                     # not bool


def test_windows_merge_and_edges():
    w = windows(flights(_flags(400, [(100, 140), (170, 200)])), 400, 20, 3)
    assert w == [(79, 221)]
    with pytest.raises(PhaseError):
        windows(flights(_flags(60, [(5, 20)])), 60, 20, 3)


def test_shift_flags():
    f = _flags(200, [(80, 120)])
    g = shift_flags(f, [(5, -3)])
    assert [(x.a, x.b) for x in flights(g)] == [(85, 117)]
    with pytest.raises(PhaseError):
        shift_flags(f, [(30, -30)])                   # vanishes


# ------------------------------------------------------------------ centroidal planner

def _square(n, half=0.05):
    h = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    return [[h] * n]


def test_plan_moves_cop_inside_and_keeps_flight_ballistic():
    n, h, M, g = 201, 1 / 600, 50.0, 9.81
    t = np.arange(n) * h
    c0 = np.stack([0.02 * (1 - np.cos(2 * np.pi * 3 * t)), np.zeros(n)], -1)[None]   # starts at rest; CoP swings out
    z = np.full((1, n), 0.8)
    Fz = np.full((1, n), M * g)
    L0 = np.zeros((1, n, 2))
    N, b, has = centroidal.half_planes(_square(n))
    ball = np.zeros((1, n), bool)
    ball[0, 120:140] = True
    cop_ok = has.copy()
    cop_ok[0, 118:142] = False
    fixed = np.zeros((1, n), bool)
    fixed[0, :3] = fixed[0, -3:] = True
    c, L, info = centroidal.plan(c0, L0, z, Fz, cop_ok, N, b, ball, ball, fixed, h=h, mass=M)
    p0 = centroidal._cop(np.concatenate([c0, L0], -1), z * M / Fz / h ** 2, Fz, h)
    assert np.abs(p0[0, :, 0]).max() > 0.08                 # the input really violates
    assert info["converged"].all()
    assert info["max_violation_m"][0] <= 1e-3
    acc = (c[0, 121:140] - 2 * c[0, 120:139] + c[0, 119:138]) / h ** 2
    assert np.abs(acc).max() < 0.05


def test_plan_rejects_nonfinite():
    n = 10
    z = np.ones((1, n))
    with pytest.raises(ValueError):
        centroidal.plan(np.full((1, n, 2), np.nan), np.zeros((1, n, 2)), z, z, np.zeros((1, n), bool),
                        np.zeros((1, n, 1, 2)), np.ones((1, n, 1)), np.zeros((1, n), bool), np.zeros((1, n), bool),
                        np.zeros((1, n), bool), h=1 / 600, mass=1.0)


# ------------------------------------------------------------------ whole-output plausibility

def test_plausibility_identity_step_pull_and_nonfinite(model):
    from flight_toy import jump
    from physanim.flight.plaus import plausibility
    Q, flags = jump(model)
    assert plausibility(model, Q, Q, flags)["ok"]
    # a 12 mm root step and a 25 mrad hinge step between two stance samples (the audit's window-boundary defect)
    S = Q.copy()
    S[100:, 0] += 0.012
    S[100:, 11] += 0.025
    p = plausibility(model, S, Q, flags)
    assert not p["ok"] and not p["checks"]["com_force"]["ok"] and not p["checks"]["dof_accel"]["ok"]
    assert p["checks"]["com_force"]["at"] in (99, 100) and p["reasons"]
    # a support that pulls: the root sinks faster than free fall over a few stance samples
    D = Q.copy()
    t = np.arange(10) / 600.0
    D[60:70, 2] -= 0.5 * 30.0 * t ** 2              # 30 m/s^2 downward over ten stance samples
    D[70:, 2] = D[69, 2]
    p = plausibility(model, D, Q, flags)
    assert not p["checks"]["stance_fz"]["ok"]
    bad = Q.copy()
    bad[5, 3] = np.nan
    assert not plausibility(model, bad, Q, flags)["ok"]
    assert not plausibility(model, Q[:-1], Q, flags)["ok"]
