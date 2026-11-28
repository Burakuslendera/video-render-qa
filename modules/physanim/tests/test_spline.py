"""Spline resampling: pure NumPy."""
import numpy as np
import pytest

from physanim.spline import resample_free_root, spline_eval, spline_second_derivatives


def cubic(t):
    return 0.3 - 1.2 * t + 0.7 * t ** 2 + 2.0 * t ** 3, -1.2 + 1.4 * t + 6.0 * t ** 2, 1.4 + 12.0 * t


def test_not_a_knot_reproduces_a_cubic():
    tk = np.linspace(0, 1, 9)
    tq = np.linspace(0, 1, 101)
    y, dy, ddy = spline_eval(tk, cubic(tk)[0], spline_second_derivatives(tk, cubic(tk)[0]), tq)
    ref = cubic(tq)
    np.testing.assert_allclose(y[:, 0], ref[0], atol=1e-10)
    np.testing.assert_allclose(dy[:, 0], ref[1], atol=1e-8)
    np.testing.assert_allclose(ddy[:, 0], ref[2], atol=1e-6)


def test_natural_has_zero_end_curvature():
    tk = np.linspace(0, 1, 9)
    M = spline_second_derivatives(tk, cubic(tk)[0], end="natural")
    assert M[0, 0] == pytest.approx(0) and M[-1, 0] == pytest.approx(0)


def test_three_keys_give_a_parabola_and_two_keys_warn():
    tk = np.array([0.0, 0.1, 0.25])
    y = 1.0 + 2.0 * tk - 4.905 * tk ** 2
    tq = np.linspace(0, 0.25, 11)
    _, dy, ddy = spline_eval(tk, y, spline_second_derivatives(tk, y), tq)
    np.testing.assert_allclose(ddy[:, 0], -9.81, atol=1e-9)
    np.testing.assert_allclose(dy[:, 0], 2.0 - 9.81 * tq, atol=1e-9)
    with pytest.warns(UserWarning, match="2 keys"):
        M = spline_second_derivatives([0.0, 1.0], np.array([0.0, 1.0]))
    assert np.allclose(M, 0)


def test_bad_input():
    with pytest.raises(ValueError):
        spline_second_derivatives([0, 1, 1, 2], np.zeros(4))
    with pytest.raises(ValueError):
        spline_second_derivatives([0, 1, 2, 3], np.zeros(4), end="clamped")
    with pytest.raises(ValueError):
        spline_second_derivatives([0, 1], np.zeros(2), end="clamped")     # also before the 2-key fallback


def test_free_root_angular_velocity():
    """Constant yaw rate 2 rad/s plus a parabolic root height and one hinge."""
    fps, n, wz = 30.0, 31, 2.0
    tk = np.arange(n) / fps
    Q = np.zeros((n, 8))
    Q[:, 2] = 1.0 + 3.0 * tk - 4.905 * tk ** 2
    Q[:, 3] = np.cos(wz * tk / 2)
    Q[:, 6] = np.sin(wz * tk / 2)
    Q[:, 7] = 0.5 * tk
    Q[5:, 3:7] *= -1          # a sign flip must not matter
    dense = resample_free_root(tk, Q, 1 / 600, [7], [6], nv=7)
    inner = slice(30, -30)
    np.testing.assert_allclose(dense.v[inner, 5], wz, atol=2e-3)
    np.testing.assert_allclose(dense.v[inner, 3:5], 0, atol=1e-6)
    np.testing.assert_allclose(dense.a[:, 2], -9.81, atol=1e-6)          # exact for a parabola, also at the ends
    np.testing.assert_allclose(dense.v[:, 6], 0.5, atol=1e-9)
    assert dense.ts[0] == 0 and dense.ts[-1] == pytest.approx(1.0)
    assert np.allclose(np.linalg.norm(dense.q[:, 3:7], axis=1), 1)
